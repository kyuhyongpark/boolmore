#!/usr/bin/env python3
"""Per-cell-line LDOI → CW top-N on ids 1201–1236, then Alpelisib trajs.

For each cell line in ``SCORE_CELL_LINES`` independently:

1. Discover **all** models in the batch (base, starts, every seed model).
2. Score each on that cell line's experiments in ``EXP_ID_MIN``–``EXP_ID_MAX``
   with **LDOI** NAV (cross-line comparatives dropped).
3. Re-score the top ``TOP_N_CW`` LDOI models with CubeWalkers delayed-drug NAV:
   drug-column nodes are unclamped until ``PHASE_STEPS``, then clamped to their
   intervention values for another ``PHASE_STEPS``; NAV from the final
   ``T_WINDOW``. Scores use ``traj_cache/`` when present.
4. Cache / plot the Alpelisib trajectory **only for that cell line** (a BT474
   top model does not get an SKBR3 traj, and vice versa).

Writes under ``analysis/models/logs/score_ids_cw_nav_alpelisib_traj/<batch>/``
(time-tagged): console log; per-cell-line LDOI + CW CSVs; stable
``traj_cache/``; stamp-tagged plot PNGs.

Edit the knobs below, then::

    python boolmore/analysis/models/score_ids_cw_nav_alpelisib_traj.py

Force re-simulation of trajectories (ignore cache)::

    OVERWRITE_TRAJ=1 python boolmore/analysis/models/score_ids_cw_nav_alpelisib_traj.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib
import numpy as np

try:
    get_ipython()  # type: ignore[name-defined]
except NameError:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

from boolmore.backends.cubewalkers import (
    bnet_rules_for_cubewalkers,
    make_model_namer,
    remap_clamps,
    remap_nav_names,
    require_cubewalkers,
    rewrite_bnet_rules_for_cubewalkers,
)
from boolmore.evaluation.score import format_score, get_model_score
from boolmore.inference.asp_backend import ensure_asp_backend
from boolmore.inference.prediction import NAVPrediction
from boolmore.io.load import load_model
from boolmore.io.nav import (
    _merge_fixes,
    cross_group_comparative_ids,
    experiment_group_by_id,
    experiment_ids_by_column,
    experiment_provenance_by_id,
    ids_with_partners_in_subset,
    reweight_by_provenance_triples,
)
from boolmore.io.paths import project_root
from boolmore.run_setup import build_evaluator
from boolmore.types import Assignment

# --- edit these to analyze a different batch ---
RUN_DIR = "case_study/breast_cancer/runs/20261209T213513Z"
EXP_ID_MIN = 1201
EXP_ID_MAX = 1236
MAX_MODELS: int | None = None  # None = all discovered models
SEED_FILTER: set[int] | None = None  # e.g. {0, 4, 6}; None = all seeds
INCLUDE_BASE = True
INCLUDE_STARTS = True
INCLUDE_SEEDS = True
TOP_N_CW = 5  # re-score this many LDOI leaders with CubeWalkers
PLOT = True
# True / OVERWRITE_TRAJ=1: ignore traj_cache and re-simulate full trajectories.
OVERWRITE_TRAJ = os.environ.get("OVERWRITE_TRAJ") == "1"
DRUG_COLUMN = "Drug treatment/intervention"

# Delayed-drug horizon: PHASE_STEPS before + PHASE_STEPS after drug onset.
PHASE_STEPS = 100
T_WINDOW = 100  # NAV from the full post-drug phase
N_WALKERS = 2048
# MX150-safe; raise to (32, 32) on larger GPUs.
THREADS_PER_BLOCK: tuple[int, int] = (16, 16)
UPDATE_SCHEME = "asynchronous_set"
SET_UPDATE_PROB = 0.5

# Score / rank / plot each of these cell lines separately (id window ∩ line).
SCORE_CELL_LINES: list[str] = ["BT474", "SKBR3"]
GROUP_COLUMN = "Cell line"
PLOT_DRUG = "Alpelisib=1"
# Phenotype bases → mean of ``base`` / ``base_<int>`` (RAF → RAF1 in the model).
PLOT_NODES: list[tuple[str, str]] = [
    ("Proliferation", "Proliferation"),
    ("Apoptosis", "Apoptosis"),
    ("FOXO3", "FOXO3"),
    ("PI3K", "PI3K"),
    ("HER2HER3c", "HER2HER3c"),
    ("RAF", "RAF1"),
]

SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    MAX_MODELS = 8 if MAX_MODELS is None else min(MAX_MODELS, 8)
    TOP_N_CW = min(TOP_N_CW, 2)
    N_WALKERS = 64
    PHASE_STEPS = 20
    T_WINDOW = 20
# ------------------------------------------------

_SCRIPT_NAME = "score_ids_cw_nav_alpelisib_traj"
_SEED_DIR_RE = re.compile(r"^seed_(\d+)$")


class Tee:
    """Write to stdout and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _resolve_run_dir(raw: Path | str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        path = p.resolve()
    else:
        under_root = (project_root() / p).resolve()
        under_cwd = (Path.cwd() / p).resolve()
        if under_root.is_dir():
            path = under_root
        elif under_cwd.is_dir():
            path = under_cwd
        else:
            path = under_root
    if not path.is_dir():
        raise SystemExit(f"run directory not found: {path}")
    return path


def _pct(score: float, max_score: float) -> float:
    if max_score == 0:
        return float("nan")
    return 100.0 * score / max_score


def _prefer_pkl(paths: Sequence[Path]) -> list[Path]:
    """Prefer ``.pkl`` when both ``.pkl`` and ``.bnet`` exist for the same stem."""
    by_stem: dict[str, Path] = {}
    for path in paths:
        stem = path.stem
        prev = by_stem.get(stem)
        if prev is None:
            by_stem[stem] = path
        elif path.suffix == ".pkl" and prev.suffix != ".pkl":
            by_stem[stem] = path
    return [by_stem[k] for k in sorted(by_stem)]


def _discover_models(
    run_dir: Path,
    *,
    include_base: bool,
    include_starts: bool,
    include_seeds: bool,
    seed_filter: set[int] | None,
) -> list[dict]:
    """Return model refs: source (base|start|seed), seed (int|None), path."""
    refs: list[dict] = []

    if include_base:
        bases = _prefer_pkl(
            [p for p in (run_dir / "base.pkl", run_dir / "base.bnet") if p.is_file()]
        )
        for path in bases:
            refs.append(
                {
                    "source": "base",
                    "seed": None,
                    "model": path.stem,
                    "path": path,
                }
            )

    if include_starts:
        starts_dir = run_dir / "starts"
        if starts_dir.is_dir():
            paths = _prefer_pkl(
                [p for p in starts_dir.iterdir() if p.suffix in {".pkl", ".bnet"}]
            )
            for path in paths:
                refs.append(
                    {
                        "source": "start",
                        "seed": None,
                        "model": path.stem,
                        "path": path,
                    }
                )
        else:
            singles = _prefer_pkl(
                [
                    p
                    for p in (run_dir / "start.pkl", run_dir / "start.bnet")
                    if p.is_file()
                ]
            )
            for path in singles:
                refs.append(
                    {
                        "source": "start",
                        "seed": None,
                        "model": path.stem,
                        "path": path,
                    }
                )

    if include_seeds:
        seed_dirs = sorted(
            (p for p in run_dir.iterdir() if p.is_dir() and _SEED_DIR_RE.match(p.name)),
            key=lambda p: int(_SEED_DIR_RE.match(p.name).group(1)),  # type: ignore[union-attr]
        )
        for seed_dir in seed_dirs:
            seed = int(_SEED_DIR_RE.match(seed_dir.name).group(1))  # type: ignore[union-attr]
            if seed_filter is not None and seed not in seed_filter:
                continue
            paths = _prefer_pkl(
                [
                    p
                    for p in seed_dir.iterdir()
                    if p.suffix in {".pkl", ".bnet"} and not p.name.endswith("_score")
                ]
            )
            for path in paths:
                refs.append(
                    {
                        "source": "seed",
                        "seed": seed,
                        "model": path.stem,
                        "path": path,
                    }
                )

    return refs


def _companion_bnet(model_path: Path) -> Path | None:
    bnet = model_path.with_suffix(".bnet")
    return bnet if bnet.is_file() else None


def _rules_text_for_cubewalkers(bnet_text: str) -> str:
    lines: list[str] = []
    for line in bnet_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().replace("\t", " ").replace(" ", "") in {
            "targets,factors",
            "targets,factors,",
        }:
            continue
        left = stripped.split(",", 1)[0].strip().lower()
        if left == "targets":
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def _load_drug_assignments(data_path: Path, drug_column: str) -> dict[int, Assignment]:
    out: dict[int, Assignment] = {}
    with data_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or drug_column not in reader.fieldnames:
            raise SystemExit(f"drug column {drug_column!r} missing from {data_path}")
        if "id" not in reader.fieldnames:
            raise SystemExit(f"id column missing from {data_path}")
        for row in reader:
            exp_id = int(row["id"].strip())
            cell = row.get(drug_column, "") or ""
            out[exp_id] = _merge_fixes([cell], row_id=str(exp_id), allow_override=True)
    return out


def _timed_clamp_intervals(
    permanent: Sequence[tuple[str, int]] | None,
    delayed: Sequence[tuple[str, int]] | None,
    *,
    phase_steps: int,
) -> list[tuple[str, float, float, int]]:
    """Permanent clamps from t=0; delayed nodes free until ``phase_steps``, then on.

    Drug-column nodes are **not** forced to 0 (or any value) before onset — they
    evolve under the rules until ``phase_steps``, then are clamped to the
    intervention values for the rest of the run.
    """
    intervals: list[tuple[str, float, float, int]] = []
    if permanent:
        for node, value in permanent:
            intervals.append((node, 0.0, math.inf, int(value)))
    if delayed:
        phase = int(phase_steps)
        for node, value in delayed:
            intervals.append((node, float(phase), math.inf, int(value)))
    return intervals


def _nav_from_model_trajectories(model: Any) -> dict[str, float]:
    import cupy as cp

    traj = model.trajectories  # (T_window, N)
    means = cp.asnumpy(traj.mean(axis=0)).astype(np.float64, copy=False)
    return {name: float(means[i]) for i, name in enumerate(model.varnames)}


def _make_shared_model(
    rules_safe: str,
    *,
    n_time_steps: int,
    n_walkers: int,
    model_name: str,
) -> Any:
    """Build one CW Model (no baked Experiment) for runtime clamp reuse."""
    import cubewalkers as cw

    return cw.Model(
        rules_safe,
        n_time_steps=n_time_steps,
        n_walkers=n_walkers,
        model_name=model_name,
    )


def _simulate_on_model(
    model: Any,
    *,
    n_time_steps: int,
    t_window: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    clamps: Sequence[tuple[str, int]] | None = None,
    clamp_intervals: Sequence[tuple[str, float, float, int]] | None = None,
) -> dict[str, float]:
    """Run one ensemble on a shared Model with runtime clamps."""
    import cupy as cp

    model.n_time_steps = int(n_time_steps)
    model.simulate_ensemble(
        T_window=t_window,
        averages_only=True,
        maskfunction=maskfunction,
        threads_per_block=threads_per_block,
        set_update_prob=set_update_prob,
        clamps=list(clamps) if clamps else None,
        clamp_intervals=list(clamp_intervals) if clamp_intervals else None,
    )
    cp.cuda.Device().synchronize()
    return _nav_from_model_trajectories(model)


def _simulate_traj_on_model(
    model: Any,
    *,
    n_time_steps: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    clamps: Sequence[tuple[str, int]] | None = None,
    clamp_intervals: Sequence[tuple[str, float, float, int]] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Full ensemble-mean trajectory ``(T, N)`` with ``T_window == n_time_steps``."""
    import cupy as cp

    model.n_time_steps = int(n_time_steps)
    model.simulate_ensemble(
        T_window=int(n_time_steps),
        averages_only=True,
        maskfunction=maskfunction,
        threads_per_block=threads_per_block,
        set_update_prob=set_update_prob,
        clamps=list(clamps) if clamps else None,
        clamp_intervals=list(clamp_intervals) if clamp_intervals else None,
    )
    cp.cuda.Device().synchronize()
    traj = cp.asnumpy(model.trajectories).astype(np.float64, copy=False)
    return traj, list(model.varnames)


def _related_node_names(base: str, node_names: Sequence[str]) -> list[str]:
    """Names matching ``base`` or ``base_<int>`` (same rule as agreement scoring)."""
    pattern = re.compile(rf"^(?:{re.escape(base)}|{re.escape(base)}_\d+)$")
    return [name for name in node_names if pattern.fullmatch(name)]


def _fill_nav(node_list: Sequence[str], values: Mapping[str, float]) -> dict[str, float | None]:
    return {node: float(values[node]) if node in values else 0.5 for node in node_list}


def _drugs_for_fixes(
    fixes: Assignment,
    exp_ids: Sequence[int],
    drug_by_id: Mapping[int, Assignment],
    primes: Mapping[str, Any],
) -> Assignment:
    fix_vals = dict(fixes)
    drug_nodes: set[str] = set()
    for exp_id in exp_ids:
        for node, _value in drug_by_id.get(exp_id, ()):
            if node in fix_vals and node in primes:
                drug_nodes.add(node)
    return tuple(sorted((n, int(fix_vals[n])) for n in drug_nodes))


def _nav_from_traj(
    traj: np.ndarray,
    varnames: Sequence[str],
    t_window: int,
) -> dict[str, float]:
    """Mean activity over the final ``t_window`` steps (original node names)."""
    tw = int(t_window)
    if tw < 1 or tw > traj.shape[0]:
        raise ValueError(f"t_window={tw} must be in [1, T={traj.shape[0]}]")
    means = traj[-tw:].mean(axis=0)
    return {name: float(means[i]) for i, name in enumerate(varnames)}


_DATA_ROWS_CACHE: dict[str, dict[int, dict[str, str]]] = {}


def _data_rows_by_id(data_path: Path) -> dict[int, dict[str, str]]:
    key = str(data_path.resolve())
    cached = _DATA_ROWS_CACHE.get(key)
    if cached is not None:
        return cached
    with data_path.open(newline="", encoding="utf-8") as f:
        rows = {int(r["id"]): r for r in csv.DictReader(f)}
    _DATA_ROWS_CACHE[key] = rows
    return rows


def _context_from_ids(
    exp_ids: Sequence[int], data_path: Path
) -> tuple[str, str]:
    """Shared ``(Cell line, drug column)`` if all ids agree; else empty strings."""
    rows = _data_rows_by_id(data_path)
    cells: set[str] = set()
    drugs: set[str] = set()
    for exp_id in exp_ids:
        row = rows.get(int(exp_id))
        if row is None:
            continue
        cells.add(str(row.get("Cell line", "") or ""))
        drugs.add(str(row.get(DRUG_COLUMN, "") or ""))
    if len(cells) == 1 and len(drugs) == 1:
        return next(iter(cells)), next(iter(drugs))
    return "", ""


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text)


def _clamps_fingerprint(
    permanent: Sequence[tuple[str, int]],
    delayed: Sequence[tuple[str, int]],
) -> str:
    payload = {
        "permanent": [(n, int(v)) for n, v in permanent],
        "delayed": [(n, int(v)) for n, v in delayed],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def _cache_tag_for_clamps(
    permanent: Sequence[tuple[str, int]],
    delayed: Sequence[tuple[str, int]],
    *,
    cell_line: str = "",
    drug: str = "",
    exp_ids: Sequence[int] | None = None,
    data_path: Path | None = None,
) -> str:
    """Readable Alpelisib tags; other contexts include a clamp fingerprint."""
    cell, drug_str = cell_line, drug
    if (not cell or not drug_str) and exp_ids is not None and data_path is not None:
        cell, drug_str = _context_from_ids(exp_ids, data_path)
    fp = _clamps_fingerprint(permanent, delayed)
    if cell and drug_str == PLOT_DRUG:
        # Match existing ``alpelisib_{cell}_{drug}_…`` cache filenames.
        return f"alpelisib_{_slug(cell)}_{_slug(drug_str)}"
    if cell and drug_str:
        return f"{_slug(cell)}_{_slug(drug_str)}_{fp}"
    if not delayed:
        return f"nodrug_{fp}"
    return f"ctx_{fp}"


def predict_cw_delayed(
    primes: dict,
    experiments: Sequence[Any],
    *,
    log_dir: Path,
    model_stem: str,
    rules_safe: str,
    name_map: Mapping[str, str],
    drug_by_id: Mapping[int, Assignment],
    data_path: Path,
    n_walkers: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    phase_steps: int,
    t_window: int,
    next_name,
    shared_model: Any | None = None,
) -> dict[Assignment, NAVPrediction]:
    """CubeWalkers delayed-drug NAV from cached full trajectories when possible."""
    import cupy as cp

    node_list = list(primes)
    phase_t = int(phase_steps)
    tw = int(t_window)
    if tw < 1 or tw > phase_t:
        raise ValueError(f"T_WINDOW={tw} must be in [1, PHASE_STEPS={phase_t}]")

    model = shared_model
    if model is None:
        model = _make_shared_model(
            rules_safe,
            n_time_steps=2 * phase_t,
            n_walkers=n_walkers,
            model_name=next_name("cw_shared"),
        )

    ids_by_fixes: dict[Assignment, list[int]] = {}
    for exp in experiments:
        ids_by_fixes.setdefault(exp.fixes, []).append(exp.id)

    out: dict[Assignment, NAVPrediction] = {}
    n_cache = 0
    n_sim = 0
    for fixes, exp_ids in ids_by_fixes.items():
        drugs = _drugs_for_fixes(fixes, exp_ids, drug_by_id, primes)
        drug_nodes = {n for n, _ in drugs}
        permanent = [
            (n, int(v)) for n, v in fixes if n not in drug_nodes and n in primes
        ]
        delayed = [(n, int(v)) for n, v in drugs]
        cell_line, drug = _context_from_ids(exp_ids, data_path)
        tag = _cache_tag_for_clamps(
            permanent, delayed, cell_line=cell_line, drug=drug
        )
        traj, varnames, npz_path, from_cache = _ensure_delayed_traj(
            log_dir=log_dir,
            model_stem=model_stem,
            permanent=permanent,
            delayed=delayed,
            tag=tag,
            cell_line=cell_line or "mixed",
            drug=drug or "none",
            rules_safe=rules_safe,
            name_map=name_map,
            shared_model=model,
            maskfunction=maskfunction,
            next_name=next_name,
            n_walkers=n_walkers,
            threads_per_block=threads_per_block,
            set_update_prob=set_update_prob,
            phase_steps=phase_t,
        )
        if from_cache:
            n_cache += 1
            print(f"  score from traj cache ({npz_path.name})")
        else:
            n_sim += 1
            print(f"  score from new traj ({npz_path.name})")
        nav = _nav_from_traj(traj, varnames, min(tw, traj.shape[0]))
        out[fixes] = NAVPrediction(
            fixes=fixes, average_values=_fill_nav(node_list, nav)
        )
    print(f"  traj sources: cache={n_cache}  simulated={n_sim}")
    cp.get_default_memory_pool().free_all_blocks()
    return out


def _score_predictions(evaluator, predictions: dict[Assignment, NAVPrediction]):
    item_scores = evaluator.score_fn(evaluator.experiments, predictions)
    return get_model_score(item_scores)


def _build_cell_line_id_range_evaluator(
    evaluator,
    data_path: Path,
    *,
    cell_line: str,
    id_min: int,
    id_max: int,
    group_column: str = GROUP_COLUMN,
):
    """Id-window ∩ cell-line subset, dropping cross-line comparatives."""
    id_to_group = experiment_group_by_id(data_path, group_column, id_col="id")
    by_group = experiment_ids_by_column(data_path, group_column, id_col="id")
    if cell_line not in by_group:
        available = sorted(by_group)
        raise SystemExit(
            f"cell line {cell_line!r} not found in {group_column!r}; "
            f"available: {available}"
        )
    cross = cross_group_comparative_ids(evaluator.experiments, id_to_group)
    candidate = [
        exp_id
        for exp_id in by_group[cell_line]
        if id_min <= exp_id <= id_max
    ]
    keep = ids_with_partners_in_subset(evaluator.experiments, candidate)
    keep = [exp_id for exp_id in keep if exp_id not in cross]
    if not keep:
        raise SystemExit(
            f"no experiments kept for {cell_line!r} in id range "
            f"[{id_min}, {id_max}]"
        )
    keep_set = set(keep)
    exps = [exp for exp in evaluator.experiments if exp.id in keep_set]
    provenance_by_id = experiment_provenance_by_id(data_path, id_col="id")
    provenances = [provenance_by_id[exp.id] for exp in exps]
    reweighted = reweight_by_provenance_triples(exps, provenances)
    return evaluator.with_experiments(reweighted), keep


def _find_alpelisib_fixes(
    experiments: Sequence[Any],
    drug_by_id: Mapping[int, Assignment],
    *,
    cell_line: str,
    drug_str: str,
    data_path: Path,
) -> Assignment:
    """Return fixes for ``drug_str`` in ``cell_line`` from the scored id window."""
    with data_path.open(newline="", encoding="utf-8") as f:
        rows = {int(r["id"]): r for r in csv.DictReader(f)}
    drug_target = _merge_fixes([drug_str], row_id="plot", allow_override=True)
    drug_set = set(drug_target)

    for exp in experiments:
        row = rows.get(exp.id)
        if row is None:
            continue
        if row.get("Cell line", "") != cell_line:
            continue
        drugs = set(drug_by_id.get(exp.id, ()))
        if drugs != drug_set:
            continue
        return exp.fixes
    raise SystemExit(
        f"no experiment in scored set with Cell line={cell_line!r} "
        f"and drug={drug_str!r}"
    )


def _remap_traj_to_original(
    traj: np.ndarray,
    varnames_safe: Sequence[str],
    name_map: Mapping[str, str],
) -> tuple[np.ndarray, list[str]]:
    """Return ``(traj, original_varnames)`` with CW-safe names remapped."""
    inv = {safe: orig for orig, safe in name_map.items()}
    return traj, [inv.get(name, name) for name in varnames_safe]


def _phenotype_series(
    traj: np.ndarray,
    varnames: Sequence[str],
    node_names: Sequence[str],
    plot_nodes: Sequence[tuple[str, str]],
) -> dict[str, np.ndarray]:
    """Walker-mean related-node average vs time for each phenotype label.

    ``varnames`` must already be original (non-CW-safe) node names.
    """
    idx_by_name = {name: i for i, name in enumerate(varnames)}
    out: dict[str, np.ndarray] = {}
    for label, base in plot_nodes:
        related = _related_node_names(base, node_names)
        if not related:
            raise SystemExit(f"no model nodes for phenotype {label!r} (base={base!r})")
        cols = []
        for name in related:
            if name not in idx_by_name:
                raise SystemExit(f"node {name!r} missing from CubeWalkers trajectories")
            cols.append(traj[:, idx_by_name[name]])
        out[label] = np.mean(np.column_stack(cols), axis=1)
    return out


def _sim_params_suffix(*, phase_steps: int | None = None, n_walkers: int | None = None) -> str:
    prob = str(SET_UPDATE_PROB).replace(".", "p")
    p = int(PHASE_STEPS if phase_steps is None else phase_steps)
    w = int(N_WALKERS if n_walkers is None else n_walkers)
    return f"p{p}_w{w}_{UPDATE_SCHEME}_u{prob}"


def _traj_cache_stem(
    model_stem: str,
    tag: str,
    *,
    phase_steps: int | None = None,
    n_walkers: int | None = None,
) -> str:
    """Stable cache key: ``{tag}_{model}_{sim_params}``."""
    return f"{tag}_{model_stem}_{_sim_params_suffix(phase_steps=phase_steps, n_walkers=n_walkers)}"


def _traj_cache_paths(
    log_dir: Path,
    model_stem: str,
    tag: str,
    *,
    phase_steps: int | None = None,
    n_walkers: int | None = None,
) -> tuple[Path, Path]:
    cache_dir = log_dir / "traj_cache"
    stem = _traj_cache_stem(
        model_stem, tag, phase_steps=phase_steps, n_walkers=n_walkers
    )
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}_all_nodes.csv"


def _alpelisib_tag(cell_line: str) -> str:
    return f"alpelisib_{_slug(cell_line)}_{_slug(PLOT_DRUG)}"


def _traj_meta_matches(
    meta: Mapping[str, Any],
    *,
    tag: str,
    cell_line: str,
    drug: str,
    phase_steps: int,
    n_walkers: int,
    fingerprint: str,
) -> bool:
    if (
        int(meta.get("phase_steps", -1)) != int(phase_steps)
        or int(meta.get("n_walkers", -1)) != int(n_walkers)
        or str(meta.get("update_scheme", "")) != UPDATE_SCHEME
        or float(meta.get("set_update_prob", -1.0)) != float(SET_UPDATE_PROB)
    ):
        return False
    meta_tag = str(meta.get("tag", "") or "")
    if meta_tag:
        return meta_tag == tag and str(meta.get("fingerprint", "")) == fingerprint
    # Legacy Alpelisib caches: cell_line + drug only.
    return (
        str(meta.get("cell_line", "")) == cell_line
        and str(meta.get("drug", "")) == drug
        and tag == _alpelisib_tag(cell_line)
        and drug == PLOT_DRUG
    )


def _npz_scalar(value: Any) -> Any:
    """Convert 0-d numpy scalars / 1-element arrays to Python scalars."""
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.size == 1:
            return value.reshape(()).item()
    return value


def _load_traj_cache(
    npz_path: Path,
    *,
    tag: str,
    cell_line: str,
    drug: str,
    phase_steps: int,
    n_walkers: int,
    fingerprint: str,
) -> tuple[np.ndarray, list[str], dict[str, Any]] | None:
    """Load full-node trajectory cache, or ``None`` if missing/incompatible."""
    if not npz_path.is_file():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            traj = np.asarray(data["traj"], dtype=np.float64)
            varnames = [str(_npz_scalar(x)) for x in np.asarray(data["varnames"]).tolist()]
            keys = set(data.files)
            meta = {
                "phase_steps": int(_npz_scalar(data["phase_steps"])),
                "n_walkers": int(_npz_scalar(data["n_walkers"])),
                "update_scheme": str(_npz_scalar(data["update_scheme"])),
                "set_update_prob": float(_npz_scalar(data["set_update_prob"])),
                "cell_line": str(_npz_scalar(data["cell_line"])),
                "drug": str(_npz_scalar(data["drug"])),
                "model": str(_npz_scalar(data["model"])),
                "tag": str(_npz_scalar(data["tag"])) if "tag" in keys else "",
                "fingerprint": (
                    str(_npz_scalar(data["fingerprint"]))
                    if "fingerprint" in keys
                    else ""
                ),
            }
    except Exception as exc:  # noqa: BLE001
        print(f"  traj cache unreadable ({npz_path.name}): {exc}")
        return None
    if not _traj_meta_matches(
        meta,
        tag=tag,
        cell_line=cell_line,
        drug=drug,
        phase_steps=phase_steps,
        n_walkers=n_walkers,
        fingerprint=fingerprint,
    ):
        print(
            f"  traj cache meta mismatch, ignoring {npz_path.name}  "
            f"(got {meta})"
        )
        return None
    if traj.ndim != 2 or traj.shape[1] != len(varnames):
        print(f"  traj cache shape mismatch, ignoring {npz_path.name}")
        return None
    return traj, varnames, meta


def _plot_cw_models(
    *,
    cw_rows: Sequence[dict],
    cell_line: str,
    log_dir: Path,
    stamp: str,
    full_evaluator,
    experiments: Sequence[Any],
    drug_by_id: Mapping[int, Assignment],
    data_path: Path,
    maskfunction,
    next_name,
) -> None:
    """Plot each CW row's Alpelisib traj for ``cell_line`` only."""
    if not PLOT:
        return
    print(
        f"\nplotting {len(cw_rows)} CW models for {cell_line} "
        f"from traj_cache …"
    )
    for rank, cw_row in enumerate(cw_rows, start=1):
        model_path = Path(str(cw_row["model_path"]))
        model = load_model(model_path, base=full_evaluator.base)
        primes = model.primes
        rules_safe, name_map = _rules_for_model(model_path, primes)
        print(f"\n--- plot #{rank}/{len(cw_rows)}  {model_path.stem}  [{cell_line}] ---")
        traj, varnames, traj_path = _ensure_alpelisib_traj(
            log_dir=log_dir,
            model_stem=model_path.stem,
            cell_line=cell_line,
            primes=primes,
            rules_safe=rules_safe,
            name_map=name_map,
            experiments=experiments,
            drug_by_id=drug_by_id,
            data_path=data_path,
            maskfunction=maskfunction,
            next_name=next_name,
        )
        print(f"  source [{cell_line}]: {traj_path.name}")
        fig_path = _write_traj_plot(
            log_dir
            / (
                f"alpelisib_traj_{cell_line}_cw{rank}_"
                f"{cw_row['model']}_{stamp}.png"
            ),
            [
                (
                    cell_line,
                    _phenotype_series(traj, varnames, list(primes), PLOT_NODES),
                )
            ],
            phase_steps=PHASE_STEPS,
            title=(
                f"Alpelisib — {cw_row['model']}  [{cell_line}]  "
                f"(CW rank #{rank}/{len(cw_rows)}, "
                f"{float(cw_row['pct_cw']):.1f}% CW; "
                f"LDOI #{cw_row.get('rank_ldoi', '?')})  "
                f"ids {EXP_ID_MIN}–{EXP_ID_MAX}"
            ),
        )
        print(f"  wrote plot: {fig_path}")


def _save_traj_cache(
    npz_path: Path,
    csv_path: Path,
    *,
    traj: np.ndarray,
    varnames: Sequence[str],
    model_stem: str,
    tag: str,
    cell_line: str,
    drug: str,
    fingerprint: str,
    phase_steps: int,
    n_walkers: int,
    drug_onset: int,
) -> None:
    """Persist full walker-mean activity for every node vs time."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        traj=np.asarray(traj, dtype=np.float64),
        varnames=np.asarray(list(varnames), dtype=str),
        phase_steps=np.int64(phase_steps),
        n_walkers=np.int64(n_walkers),
        update_scheme=np.asarray(UPDATE_SCHEME),
        set_update_prob=np.float64(SET_UPDATE_PROB),
        cell_line=np.asarray(cell_line),
        drug=np.asarray(drug),
        model=np.asarray(model_stem),
        tag=np.asarray(tag),
        fingerprint=np.asarray(fingerprint),
        drug_onset=np.int64(drug_onset),
    )
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "drug_on", *varnames])
        for t in range(traj.shape[0]):
            writer.writerow(
                [
                    t,
                    int(t >= drug_onset),
                    *[float(traj[t, i]) for i in range(traj.shape[1])],
                ]
            )


def _ensure_delayed_traj(
    *,
    log_dir: Path,
    model_stem: str,
    permanent: Sequence[tuple[str, int]],
    delayed: Sequence[tuple[str, int]],
    tag: str,
    cell_line: str,
    drug: str,
    rules_safe: str,
    name_map: Mapping[str, str],
    shared_model: Any | None,
    maskfunction,
    next_name,
    n_walkers: int,
    threads_per_block: tuple[int, int],
    set_update_prob: float,
    phase_steps: int,
) -> tuple[np.ndarray, list[str], Path, bool]:
    """Load or simulate a delayed-drug traj; return ``(traj, names, path, from_cache)``."""
    fingerprint = _clamps_fingerprint(permanent, delayed)
    npz_path, csv_path = _traj_cache_paths(
        log_dir,
        model_stem,
        tag,
        phase_steps=phase_steps,
        n_walkers=n_walkers,
    )
    if not OVERWRITE_TRAJ:
        cached = _load_traj_cache(
            npz_path,
            tag=tag,
            cell_line=cell_line,
            drug=drug,
            phase_steps=phase_steps,
            n_walkers=n_walkers,
            fingerprint=fingerprint,
        )
        if cached is not None:
            traj, varnames, _meta = cached
            return traj, varnames, npz_path, True
    elif npz_path.is_file():
        print(f"  OVERWRITE_TRAJ: re-simulating {npz_path.name}")

    permanent_safe = remap_clamps(list(permanent), name_map) or []
    delayed_safe = remap_clamps(list(delayed), name_map) or []
    if delayed:
        n_time_steps = 2 * int(phase_steps)
        drug_onset = int(phase_steps)
        intervals = _timed_clamp_intervals(
            permanent_safe, delayed_safe, phase_steps=phase_steps
        )
        clamps = None
    else:
        n_time_steps = int(phase_steps)
        drug_onset = n_time_steps  # never "on" in CSV
        intervals = None
        clamps = permanent_safe or None

    model = shared_model
    if model is None:
        model = _make_shared_model(
            rules_safe,
            n_time_steps=n_time_steps,
            n_walkers=n_walkers,
            model_name=next_name(f"traj_{tag}"),
        )

    t0 = perf_counter()
    traj_safe, varnames_safe = _simulate_traj_on_model(
        model,
        n_time_steps=n_time_steps,
        threads_per_block=threads_per_block,
        maskfunction=maskfunction,
        set_update_prob=set_update_prob,
        clamps=clamps,
        clamp_intervals=intervals,
    )
    print(
        f"  traj simulate [{tag}]: {perf_counter() - t0:.2f}s  "
        f"shape={traj_safe.shape}  delayed={list(delayed)}"
    )
    traj, varnames = _remap_traj_to_original(traj_safe, varnames_safe, name_map)
    _save_traj_cache(
        npz_path,
        csv_path,
        traj=traj,
        varnames=varnames,
        model_stem=model_stem,
        tag=tag,
        cell_line=cell_line,
        drug=drug,
        fingerprint=fingerprint,
        phase_steps=phase_steps,
        n_walkers=n_walkers,
        drug_onset=drug_onset,
    )
    print(f"  wrote traj cache: {npz_path.name}")
    return traj, varnames, npz_path, False


def _ensure_alpelisib_traj(
    *,
    log_dir: Path,
    model_stem: str,
    cell_line: str,
    primes: Mapping[str, Any],
    rules_safe: str,
    name_map: Mapping[str, str],
    experiments: Sequence[Any],
    drug_by_id: Mapping[int, Assignment],
    data_path: Path,
    maskfunction,
    next_name,
) -> tuple[np.ndarray, list[str], Path]:
    """Load or simulate Alpelisib traj; cache all node values; return traj path."""
    fixes = _find_alpelisib_fixes(
        experiments,
        drug_by_id,
        cell_line=cell_line,
        drug_str=PLOT_DRUG,
        data_path=data_path,
    )
    drug_nodes = {
        n for n, _ in _merge_fixes([PLOT_DRUG], row_id="plot", allow_override=True)
    }
    permanent = [
        (n, int(v)) for n, v in fixes if n not in drug_nodes and n in primes
    ]
    delayed = [(n, int(v)) for n, v in fixes if n in drug_nodes and n in primes]
    if not delayed:
        raise SystemExit(
            f"drug nodes from {PLOT_DRUG!r} not present in model fixes "
            f"(cell_line={cell_line!r})"
        )
    tag = _alpelisib_tag(cell_line)
    traj, varnames, npz_path, from_cache = _ensure_delayed_traj(
        log_dir=log_dir,
        model_stem=model_stem,
        permanent=permanent,
        delayed=delayed,
        tag=tag,
        cell_line=cell_line,
        drug=PLOT_DRUG,
        rules_safe=rules_safe,
        name_map=name_map,
        shared_model=None,
        maskfunction=maskfunction,
        next_name=next_name,
        n_walkers=N_WALKERS,
        threads_per_block=THREADS_PER_BLOCK,
        set_update_prob=SET_UPDATE_PROB,
        phase_steps=PHASE_STEPS,
    )
    if from_cache:
        print(f"  traj cache hit [{cell_line}]: {npz_path.name}  shape={traj.shape}")
    return traj, varnames, npz_path


_PLOT_COLORS = {
    "Proliferation": "#1f4e79",
    "Apoptosis": "#b22222",
    "FOXO3": "#2e8b57",
    "PI3K": "#8b008b",
    "HER2HER3c": "#d2691e",
    "RAF": "#4682b4",
}


def _write_traj_plot(
    path: Path,
    panels: Sequence[tuple[str, Mapping[str, np.ndarray]]],
    *,
    phase_steps: int,
    title: str,
) -> Path:
    """Stacked panels (top → bottom), one phenotype series per cell line."""
    n = len(panels)
    if n < 1:
        raise ValueError("panels must be non-empty")
    fig, axes = plt.subplots(
        n, 1, figsize=(9.6, 4.2 * n), sharex=True, squeeze=False
    )
    for ax, (cell_line, series) in zip(axes[:, 0], panels):
        t = np.arange(next(iter(series.values())).shape[0])
        for label, y in series.items():
            ax.plot(t, y, lw=1.8, label=label, color=_PLOT_COLORS.get(label))
        ax.axvline(phase_steps, color="0.35", ls="--", lw=1.2, label="Alpelisib on")
        ax.set_xlim(0, int(t[-1]))
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("mean related-node activity")
        ax.set_title(cell_line)
        ax.legend(loc="best", frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("time step")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _rules_for_model(model_path: Path, primes: dict) -> tuple[str, Mapping[str, str]]:
    companion = _companion_bnet(model_path)
    if companion is not None:
        raw_rules = bnet_rules_for_cubewalkers(companion)
    else:
        from pyboolnet.file_exchange import primes2bnet

        complete = primes2bnet(primes, fname_bnet=None, minimize=False, header=True)
        raw_rules = _rules_text_for_cubewalkers(complete)
    return rewrite_bnet_rules_for_cubewalkers(raw_rules)


def main() -> None:
    run_dir = _resolve_run_dir(RUN_DIR)
    config_path = run_dir / "config.json"
    data_path = run_dir / "data.csv"
    for path, label in ((config_path, "config"), (data_path, "data")):
        if not path.is_file():
            raise SystemExit(f"missing {label}: {path}")

    log_dir = (
        Path(__file__).resolve().parent / "logs" / _SCRIPT_NAME / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"{_SCRIPT_NAME}_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"log:     {log_path}")
    print(f"SMOKE:   {SMOKE}")
    print(f"OVERWRITE_TRAJ: {OVERWRITE_TRAJ}")
    print(
        f"ids {EXP_ID_MIN}–{EXP_ID_MAX}  cell_lines={SCORE_CELL_LINES}  "
        f"TOP_N_CW={TOP_N_CW}  PHASE_STEPS={PHASE_STEPS}  "
        f"T_WINDOW={T_WINDOW}  N_WALKERS={N_WALKERS}"
    )
    print(
        f"UPDATE_SCHEME={UPDATE_SCHEME}  SET_UPDATE_PROB={SET_UPDATE_PROB}  "
        f"THREADS_PER_BLOCK={THREADS_PER_BLOCK}"
    )

    ensure_asp_backend()
    print("building full evaluator …")
    full_evaluator = build_evaluator(config_path, verbose=True)
    if full_evaluator.run_type != "NAV":
        raise SystemExit(f"expected NAV run_type, got {full_evaluator.run_type!r}")

    drug_by_id = _load_drug_assignments(data_path, DRUG_COLUMN)

    refs = _discover_models(
        run_dir,
        include_base=INCLUDE_BASE,
        include_starts=INCLUDE_STARTS,
        include_seeds=INCLUDE_SEEDS,
        seed_filter=SEED_FILTER,
    )
    if MAX_MODELS is not None:
        refs = refs[:MAX_MODELS]
    if not refs:
        raise SystemExit("no models discovered")
    print(
        f"models to score: {len(refs)}  "
        f"(base={INCLUDE_BASE} starts={INCLUDE_STARTS} seeds={INCLUDE_SEEDS})"
    )

    print("\nchecking CubeWalkers / CUDA …")
    cw, _cp = require_cubewalkers()
    try:
        maskfunction = getattr(cw.update_schemes, UPDATE_SCHEME)
    except AttributeError as exc:
        raise SystemExit(f"unknown UPDATE_SCHEME={UPDATE_SCHEME!r}") from exc
    next_name = make_model_namer()
    print("CubeWalkers OK")

    ldoi_fields = [
        "cell_line",
        "rank_ldoi",
        "source",
        "seed",
        "model",
        "model_path",
        "n_nodes",
        "n_exps",
        "max_score",
        "score_ldoi",
        "pct_ldoi",
        "elapsed_ldoi_s",
    ]
    cw_fields = ldoi_fields + ["score_cw", "pct_cw", "elapsed_cw_s", "traj_cache"]

    for cell_line in SCORE_CELL_LINES:
        print(f"\n{'=' * 72}")
        print(f"CELL LINE: {cell_line}")
        print(f"{'=' * 72}")
        subset_ev, kept_ids = _build_cell_line_id_range_evaluator(
            full_evaluator,
            data_path,
            cell_line=cell_line,
            id_min=EXP_ID_MIN,
            id_max=EXP_ID_MAX,
        )
        experiments = subset_ev.experiments
        print(
            f"kept experiments [{cell_line}]: {len(experiments)}  "
            f"ids: {sorted(kept_ids)}"
        )

        # --- Phase 1: LDOI on all models for this cell line ---
        ldoi_rows: list[dict] = []
        for i, ref in enumerate(refs, start=1):
            model_path = Path(ref["path"])
            seed = ref["seed"]
            seed_label = f"seed {seed:03d}" if seed is not None else ref["source"]
            print(
                f"\n=== LDOI [{cell_line}] [{i}/{len(refs)}]  "
                f"{seed_label}  {model_path.name} ==="
            )
            model = load_model(model_path, base=full_evaluator.base)
            t0 = perf_counter()
            result = subset_ev.evaluate(model)
            elapsed = perf_counter() - t0
            pct = _pct(result.score, result.max_score)
            print(f"  {format_score(result)}  ({elapsed:.2f}s)")
            ldoi_rows.append(
                {
                    "cell_line": cell_line,
                    "rank_ldoi": 0,
                    "source": ref["source"],
                    "seed": "" if seed is None else seed,
                    "model": model_path.stem,
                    "model_path": str(model_path),
                    "n_nodes": len(model.primes),
                    "n_exps": len(experiments),
                    "max_score": result.max_score,
                    "score_ldoi": result.score,
                    "pct_ldoi": pct,
                    "elapsed_ldoi_s": elapsed,
                }
            )

        ldoi_rows.sort(key=lambda r: (-float(r["score_ldoi"]), str(r["model"])))
        for rank, row in enumerate(ldoi_rows, start=1):
            row["rank_ldoi"] = rank

        ldoi_csv = log_dir / f"{cell_line}_ldoi_scores_{stamp}.csv"
        with ldoi_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ldoi_fields)
            writer.writeheader()
            writer.writerows(ldoi_rows)
        print(f"\nwrote LDOI CSV [{cell_line}]: {ldoi_csv}")
        print(f"top LDOI [{cell_line}]:")
        for row in ldoi_rows[:TOP_N_CW]:
            print(
                f"  #{row['rank_ldoi']}  {row['model']}  "
                f"{float(row['score_ldoi']):.4g}/{row['max_score']} "
                f"({float(row['pct_ldoi']):.1f}%)"
            )

        top_refs = ldoi_rows[:TOP_N_CW]
        if not top_refs:
            raise SystemExit(f"no LDOI scores for {cell_line!r}")

        # --- Phase 2: CW NAV on this cell line's top-N ---
        cw_rows: list[dict] = []
        for row in top_refs:
            model_path = Path(str(row["model_path"]))
            print(
                f"\n=== CW [{cell_line}]  #{row['rank_ldoi']}  "
                f"{model_path.name} ==="
            )
            model = load_model(model_path, base=full_evaluator.base)
            primes = model.primes
            n_nodes = len(primes)
            print(
                f"  N={n_nodes}  phase={PHASE_STEPS}  "
                f"T_total={2 * PHASE_STEPS}  T_window={T_WINDOW}  "
                f"walkers={N_WALKERS}"
            )
            rules_safe, name_map = _rules_for_model(model_path, primes)
            shared_cw = _make_shared_model(
                rules_safe,
                n_time_steps=2 * PHASE_STEPS,
                n_walkers=N_WALKERS,
                model_name=next_name(f"cw_shared_{cell_line}"),
            )
            t0 = perf_counter()
            preds = predict_cw_delayed(
                primes,
                experiments,
                log_dir=log_dir,
                model_stem=model_path.stem,
                rules_safe=rules_safe,
                name_map=name_map,
                drug_by_id=drug_by_id,
                data_path=data_path,
                n_walkers=N_WALKERS,
                threads_per_block=THREADS_PER_BLOCK,
                maskfunction=maskfunction,
                set_update_prob=SET_UPDATE_PROB,
                phase_steps=PHASE_STEPS,
                t_window=T_WINDOW,
                next_name=next_name,
                shared_model=shared_cw,
            )
            max_score, score = _score_predictions(subset_ev, preds)
            elapsed = perf_counter() - t0
            pct = _pct(score, max_score)
            print(
                f"  cw delayed-drug NAV: {round(score, 2)} / {max_score} "
                f"({pct:.1f}%)  ({elapsed:.2f}s)  "
                f"[ldoi {float(row['pct_ldoi']):.1f}%]"
            )
            traj_path = _traj_cache_paths(
                log_dir, model_path.stem, _alpelisib_tag(cell_line)
            )[0]
            cw_rows.append(
                {
                    **{k: row[k] for k in ldoi_fields},
                    "score_cw": score,
                    "pct_cw": pct,
                    "elapsed_cw_s": elapsed,
                    "traj_cache": str(traj_path),
                }
            )

        cw_rows.sort(key=lambda r: (-float(r["score_cw"]), str(r["model"])))
        cw_csv = log_dir / f"{cell_line}_cw_top{TOP_N_CW}_{stamp}.csv"
        with cw_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cw_fields)
            writer.writeheader()
            writer.writerows(cw_rows)
        print(f"\nwrote CW CSV [{cell_line}]: {cw_csv}")
        print(
            f"best CW [{cell_line}]: {cw_rows[0]['model']}  "
            f"cw={float(cw_rows[0]['score_cw']):.4g}/{cw_rows[0]['max_score']} "
            f"({float(cw_rows[0]['pct_cw']):.1f}%)"
        )

        # --- Phase 3: Alpelisib traj only for this cell line ---
        _plot_cw_models(
            cw_rows=cw_rows,
            cell_line=cell_line,
            log_dir=log_dir,
            stamp=stamp,
            full_evaluator=full_evaluator,
            experiments=experiments,
            drug_by_id=drug_by_id,
            data_path=data_path,
            maskfunction=maskfunction,
            next_name=next_name,
        )

    print("done.")
    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
