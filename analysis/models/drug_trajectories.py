#!/usr/bin/env python3
"""Per-cell-line LDOI top-N, then delayed-drug trajectories.

For each cell line in the data independently:

1. Discover **all** models in the batch (base, starts, every seed model).
2. Score each on that cell line's partial experiment set with **LDOI** NAV
   (cross-line comparatives dropped, provenance weights rebuilt).
3. Take the top ``TOP_N`` LDOI models.
4. Simulate / plot the chosen drug for those models on that cell line:
   context nodes stay clamped from t=0; ``PLOT_DRUG`` stays free until
   ``PHASE_STEPS``, then is clamped to 1 for another ``PHASE_STEPS``.

Writes under
``analysis/models/logs/drug_trajectories/<batch>/<drug>/``:
drug-level console log; per-cell-line LDOI CSVs and stamp-tagged plot PNGs
under ``<cell_line>/``. Partial LDOI scores are stored in
``analysis/models/logs/score_cache/<batch>/``. Trajectories are stored in
``analysis/models/logs/traj_cache/<batch>/`` for reuse by other analysis
scripts.

Edit the knobs below, then::

    python boolmore/analysis/models/drug_trajectories.py

Force re-simulation of trajectories (ignore cache)::

    OVERWRITE_TRAJ=1 python boolmore/analysis/models/drug_trajectories.py

Ignore cached NAV scores::

    OVERWRITE_SCORES=1 python boolmore/analysis/models/drug_trajectories.py
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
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
    require_cubewalkers,
    rewrite_bnet_rules_for_cubewalkers,
)
from boolmore.evaluation.score import format_score
from boolmore.inference.asp_backend import ensure_asp_backend
from boolmore.io.load import load_model
from boolmore.io.nav import experiment_ids_by_column
from boolmore.io.paths import project_root
from boolmore.run_setup import build_evaluator, build_partial_evaluator

# --- edit these to analyze a different batch ---
RUN_DIR = "case_study/breast_cancer/runs/20261217T172552Z"
MAX_MODELS: int | None = None  # None = all discovered models
SEED_FILTER: set[int] | None = None  # e.g. {0, 4, 6}; None = all seeds
INCLUDE_BASE = True
INCLUDE_STARTS = True
INCLUDE_SEEDS = True
TOP_N = 5  # plot this many LDOI leaders per cell line
PLOT = True
# True / OVERWRITE_TRAJ=1: ignore traj_cache and re-simulate full trajectories.
OVERWRITE_TRAJ = os.environ.get("OVERWRITE_TRAJ") == "1"
# True / OVERWRITE_SCORES=1: ignore shared score_cache and re-score.
OVERWRITE_SCORES = os.environ.get("OVERWRITE_SCORES") == "1"
DRUG_COLUMN = "Drug treatment/intervention"

# Delayed-drug horizon: PHASE_STEPS before + PHASE_STEPS after drug onset.
PHASE_STEPS = 100
N_WALKERS = 2048
# MX150-safe; raise to (32, 32) on larger GPUs.
THREADS_PER_BLOCK: tuple[int, int] = (16, 16)
UPDATE_SCHEME = "asynchronous_set"
SET_UPDATE_PROB = 0.5

GROUP_COLUMN = "Cell line"
PLOT_DRUG = "Alpelisib"  # node name; always clamped to 1 at PHASE_STEPS
# Each name plots the mean of ``name`` / ``name_<int>`` (PI3K → PI3K_1, PI3K_2).
PLOT_NODES: list[str] = [
    "Proliferation",
    "Apoptosis",
    "FOXO3",
    "PI3K",
    "HER2HER3c",
    "RAF1",
]

SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    MAX_MODELS = 8 if MAX_MODELS is None else min(MAX_MODELS, 8)
    TOP_N = min(TOP_N, 2)
    N_WALKERS = 64
    PHASE_STEPS = 20
# ------------------------------------------------

_SCRIPT_NAME = "drug_trajectories"
_SEED_DIR_RE = re.compile(r"^seed_(\d+)$")


def _load_score_cache_module():
    """Import sibling ``score_cache.py`` without requiring a package."""
    path = Path(__file__).resolve().with_name("score_cache.py")
    name = "analysis_models_score_cache"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load score cache module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


score_cache = _load_score_cache_module()


def _load_traj_cache_module():
    """Import sibling ``traj_cache.py`` without requiring a package."""
    path = Path(__file__).resolve().with_name("traj_cache.py")
    name = "analysis_models_traj_cache"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load traj cache module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


traj_cache = _load_traj_cache_module()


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


def _timed_clamp_intervals(
    permanent: Sequence[tuple[str, int]],
    delayed: Sequence[tuple[str, int]],
    *,
    phase_steps: int,
) -> list[tuple[str, float, float, int]]:
    """Permanent clamps from t=0; delayed nodes free until ``phase_steps``, then on."""
    intervals: list[tuple[str, float, float, int]] = []
    for node, value in permanent:
        intervals.append((node, 0.0, math.inf, int(value)))
    phase = int(phase_steps)
    for node, value in delayed:
        intervals.append((node, float(phase), math.inf, int(value)))
    return intervals


def _make_cw_model(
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


def _simulate_traj_on_model(
    model: Any,
    *,
    n_time_steps: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    clamp_intervals: Sequence[tuple[str, float, float, int]],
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
        clamps=None,
        clamp_intervals=list(clamp_intervals),
    )
    cp.cuda.Device().synchronize()
    traj = cp.asnumpy(model.trajectories).astype(np.float64, copy=False)
    return traj, list(model.varnames)


def _related_node_names(base: str, node_names: Sequence[str]) -> list[str]:
    """Names matching ``base`` or ``base_<int>`` (same rule as agreement scoring)."""
    pattern = re.compile(rf"^(?:{re.escape(base)}|{re.escape(base)}_\d+)$")
    return [name for name in node_names if pattern.fullmatch(name)]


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


def _slug(text: str) -> str:
    """Filesystem-safe token; keep ``+`` / ``-`` so cell lines stay distinct."""
    return re.sub(r"[^A-Za-z0-9_+\-]+", "_", text)


def _legacy_slug(text: str) -> str:
    """Older slug that collapsed ``+`` / ``-`` to ``_``."""
    return re.sub(r"[^A-Za-z0-9_]+", "_", text)


def _drug_cell() -> str:
    name = PLOT_DRUG.strip()
    if not name or "=" in name or "," in name:
        raise SystemExit(
            f"PLOT_DRUG must be a node name without '=1', got {PLOT_DRUG!r}"
        )
    return f"{name}=1"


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


def _discover_cell_lines(data_path: Path, group_column: str = GROUP_COLUMN) -> list[str]:
    """Return every distinct ``group_column`` value, sorted."""
    by_group = experiment_ids_by_column(data_path, group_column, id_col="id")
    cell_lines = [name for name in sorted(by_group) if str(name).strip()]
    if not cell_lines:
        raise SystemExit(f"no {group_column!r} values in {data_path}")
    return cell_lines


def _build_cell_line_evaluator(
    evaluator,
    data_path: Path,
    *,
    cell_line: str,
    group_column: str = GROUP_COLUMN,
):
    """Cell-line partial evaluator: drop cross-line comparatives and reweight."""
    try:
        return build_partial_evaluator(
            evaluator,
            data_path,
            column=group_column,
            value=cell_line,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _find_drug_fixes(
    experiments: Sequence[Any],
    *,
    cell_line: str,
    data_path: Path,
) -> tuple[Any, int]:
    """Return ``(fixes, exp_id)`` for ``PLOT_DRUG=1`` on ``cell_line``."""
    target = _drug_cell()
    rows = _data_rows_by_id(data_path)
    exp_by_id = {int(exp.id): exp for exp in experiments}
    chosen = None
    for exp_id, row in sorted(rows.items()):
        if str(row.get(GROUP_COLUMN, "") or "") != cell_line:
            continue
        if str(row.get(DRUG_COLUMN, "") or "").strip() != target:
            continue
        exp = exp_by_id.get(exp_id)
        if exp is None:
            continue
        chosen = exp
        break
    if chosen is None:
        raise SystemExit(
            f"no experiment with {GROUP_COLUMN}={cell_line!r} "
            f"and {DRUG_COLUMN}={target!r}"
        )
    return chosen.fixes, int(chosen.id)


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
    plot_nodes: Sequence[str],
) -> dict[str, np.ndarray]:
    """Walker-mean related-node average vs time for each plot node.

    ``varnames`` must already be original (non-CW-safe) node names.
    """
    idx_by_name = {name: i for i, name in enumerate(varnames)}
    out: dict[str, np.ndarray] = {}
    for node in plot_nodes:
        related = _related_node_names(node, node_names)
        if not related:
            raise SystemExit(f"no model nodes for {node!r}")
        cols = []
        for name in related:
            if name not in idx_by_name:
                raise SystemExit(f"node {name!r} missing from CubeWalkers trajectories")
            cols.append(traj[:, idx_by_name[name]])
        out[node] = np.mean(np.column_stack(cols), axis=1)
    return out


def _kernel_slug(text: str) -> str:
    """CUDA / CuPy kernel identifier token; map ``+`` / ``-`` to words."""
    slug = text.replace("+", "_plus").replace("-", "_minus")
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", slug)
    if not slug or not (slug[0].isalpha() or slug[0] == "_"):
        slug = f"k_{slug}"
    return slug


def _traj_tag(cell_line: str) -> str:
    return f"{_slug(cell_line)}_{_slug(PLOT_DRUG)}"


def _kernel_tag(cell_line: str) -> str:
    return f"{_kernel_slug(cell_line)}_{_kernel_slug(PLOT_DRUG)}"


def _legacy_traj_tag(cell_line: str) -> str:
    return f"alpelisib_{_legacy_slug(cell_line)}_{_legacy_slug(PLOT_DRUG)}_1"


def _collapsed_traj_tag(cell_line: str) -> str:
    return f"{_legacy_slug(cell_line)}_{_legacy_slug(PLOT_DRUG)}"


def _cell_log_dir(drug_dir: Path, cell_line: str) -> Path:
    """``<batch>/<drug>/<cell_line>/`` output directory."""
    return drug_dir / cell_line


def _traj_cache_paths(
    cache_dir: Path,
    model_stem: str,
    tag: str,
    *,
    phase_steps: int | None = None,
    n_walkers: int | None = None,
) -> tuple[Path, Path]:
    return traj_cache.cache_paths(
        cache_dir,
        model_stem,
        tag,
        phase_steps=PHASE_STEPS if phase_steps is None else phase_steps,
        n_walkers=N_WALKERS if n_walkers is None else n_walkers,
        update_scheme=UPDATE_SCHEME,
        set_update_prob=SET_UPDATE_PROB,
    )


def _accepted_traj_tags(cell_line: str) -> tuple[str, ...]:
    return (
        _traj_tag(cell_line),
        _collapsed_traj_tag(cell_line),
        _legacy_traj_tag(cell_line),
    )


def _load_traj_cache(
    npz_path: Path,
    *,
    tag: str,
    cell_line: str,
    phase_steps: int,
    n_walkers: int,
    fingerprint: str,
    model_digest: str = "",
) -> tuple[np.ndarray, list[str], dict[str, Any]] | None:
    """Load full-node trajectory cache, or ``None`` if missing/incompatible."""
    loaded = traj_cache.load_traj_cache(npz_path)
    if loaded is None:
        return None
    traj, varnames, meta = loaded
    if not traj_cache.meta_matches(
        meta,
        tag=tag,
        cell_line=cell_line,
        drug=PLOT_DRUG,
        phase_steps=phase_steps,
        n_walkers=n_walkers,
        update_scheme=UPDATE_SCHEME,
        set_update_prob=SET_UPDATE_PROB,
        fingerprint=fingerprint,
        accepted_tags=_accepted_traj_tags(cell_line),
        model_digest=model_digest,
    ):
        print(
            f"  traj cache meta mismatch, ignoring {npz_path.name}  "
            f"(got {meta})"
        )
        return None
    return traj, varnames, meta


def _save_traj_cache(
    npz_path: Path,
    csv_path: Path,
    *,
    traj: np.ndarray,
    varnames: Sequence[str],
    model_stem: str,
    tag: str,
    cell_line: str,
    fingerprint: str,
    phase_steps: int,
    n_walkers: int,
    drug_onset: int,
    model_digest: str = "",
) -> None:
    traj_cache.save_traj_cache(
        npz_path,
        csv_path,
        traj=traj,
        varnames=varnames,
        model_stem=model_stem,
        tag=tag,
        cell_line=cell_line,
        drug=PLOT_DRUG,
        fingerprint=fingerprint,
        phase_steps=phase_steps,
        n_walkers=n_walkers,
        update_scheme=UPDATE_SCHEME,
        set_update_prob=SET_UPDATE_PROB,
        drug_onset=drug_onset,
        model_digest=model_digest,
    )


def _traj_lookup_candidates(
    cache_dirs: Sequence[Path],
    model_stem: str,
    cell_line: str,
) -> list[tuple[Path, str]]:
    tags = (
        _traj_tag(cell_line),
        _collapsed_traj_tag(cell_line),
        _legacy_traj_tag(cell_line),
    )
    candidates: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    for cache_dir in cache_dirs:
        for tag in tags:
            npz_path, _csv_path = _traj_cache_paths(
                cache_dir,
                model_stem,
                tag,
                phase_steps=PHASE_STEPS,
                n_walkers=N_WALKERS,
            )
            if npz_path in seen:
                continue
            seen.add(npz_path)
            candidates.append((npz_path, tag))
    return candidates


def _promote_traj_cache(
    source_npz: Path,
    dest_npz: Path,
    dest_csv: Path,
) -> None:
    """Copy a legacy cache file into the shared traj cache."""
    if source_npz.resolve() == dest_npz.resolve():
        return
    dest_npz.parent.mkdir(parents=True, exist_ok=True)
    dest_npz.write_bytes(source_npz.read_bytes())
    source_csv = source_npz.with_name(source_npz.stem + "_all_nodes.csv")
    if source_csv.is_file() and not dest_csv.is_file():
        dest_csv.write_bytes(source_csv.read_bytes())


def _ensure_drug_traj(
    *,
    cache_dir: Path,
    legacy_cache_dirs: Sequence[Path],
    model_path: Path,
    model_stem: str,
    cell_line: str,
    primes: Mapping[str, Any],
    rules_safe: str,
    name_map: Mapping[str, str],
    experiments: Sequence[Any],
    data_path: Path,
    maskfunction,
    next_name,
) -> tuple[np.ndarray, list[str], Path]:
    """Load or simulate the delayed ``PLOT_DRUG=1`` trajectory."""
    fixes, exp_id = _find_drug_fixes(
        experiments, cell_line=cell_line, data_path=data_path
    )
    if PLOT_DRUG not in primes:
        raise SystemExit(
            f"drug node {PLOT_DRUG!r} not present in model "
            f"(cell_line={cell_line!r})"
        )
    delayed = [(PLOT_DRUG, 1)]
    permanent = [
        (n, int(v)) for n, v in fixes if n != PLOT_DRUG and n in primes
    ]
    tag = _traj_tag(cell_line)
    fingerprint = _clamps_fingerprint(permanent, delayed)
    model_digest = traj_cache.file_sha256(model_path)
    npz_path, csv_path = _traj_cache_paths(
        cache_dir,
        model_stem,
        tag,
        phase_steps=PHASE_STEPS,
        n_walkers=N_WALKERS,
    )
    lookup_dirs = [cache_dir, *legacy_cache_dirs]
    candidates = _traj_lookup_candidates(lookup_dirs, model_stem, cell_line)
    if not OVERWRITE_TRAJ:
        for candidate, candidate_tag in candidates:
            cached = _load_traj_cache(
                candidate,
                tag=candidate_tag,
                cell_line=cell_line,
                phase_steps=PHASE_STEPS,
                n_walkers=N_WALKERS,
                fingerprint=fingerprint,
                model_digest=model_digest,
            )
            if cached is not None:
                traj, varnames, _meta = cached
                if candidate.resolve() != npz_path.resolve():
                    _promote_traj_cache(candidate, npz_path, csv_path)
                    candidate = npz_path
                print(
                    f"  traj cache hit [{cell_line} exp {exp_id}]: "
                    f"{candidate.name}  shape={traj.shape}"
                )
                return traj, varnames, candidate
    elif any(path.is_file() for path, _tag in candidates):
        print(f"  OVERWRITE_TRAJ: re-simulating [{cell_line}] {model_stem}")

    permanent_safe = remap_clamps(list(permanent), name_map) or []
    delayed_safe = remap_clamps(list(delayed), name_map) or []
    n_time_steps = 2 * int(PHASE_STEPS)
    intervals = _timed_clamp_intervals(
        permanent_safe, delayed_safe, phase_steps=PHASE_STEPS
    )
    model = _make_cw_model(
        rules_safe,
        n_time_steps=n_time_steps,
        n_walkers=N_WALKERS,
        model_name=next_name(f"traj_{_kernel_tag(cell_line)}"),
    )
    t0 = perf_counter()
    traj_safe, varnames_safe = _simulate_traj_on_model(
        model,
        n_time_steps=n_time_steps,
        threads_per_block=THREADS_PER_BLOCK,
        maskfunction=maskfunction,
        set_update_prob=SET_UPDATE_PROB,
        clamp_intervals=intervals,
    )
    print(
        f"  traj simulate [{tag} exp {exp_id}]: {perf_counter() - t0:.2f}s  "
        f"shape={traj_safe.shape}  delayed={delayed}"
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
        fingerprint=fingerprint,
        phase_steps=PHASE_STEPS,
        n_walkers=N_WALKERS,
        drug_onset=PHASE_STEPS,
        model_digest=model_digest,
    )
    print(f"  wrote traj cache: {npz_path}")
    return traj, varnames, npz_path


def _plot_node_colors(plot_nodes: Sequence[str]) -> dict[str, tuple]:
    """Assign a stable color to each plot node from its ``PLOT_NODES`` index."""
    cmap_name = "tab10" if len(plot_nodes) <= 10 else "tab20"
    cmap = plt.get_cmap(cmap_name)
    n = int(getattr(cmap, "N", 10))
    return {name: cmap(i % n) for i, name in enumerate(plot_nodes)}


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
    colors = _plot_node_colors(PLOT_NODES)
    fig, axes = plt.subplots(
        n, 1, figsize=(9.6, 4.2 * n), sharex=True, squeeze=False
    )
    for ax, (cell_line, series) in zip(axes[:, 0], panels):
        t = np.arange(next(iter(series.values())).shape[0])
        for label in PLOT_NODES:
            ax.plot(t, series[label], lw=1.8, label=label, color=colors[label])
        ax.axvline(phase_steps, color="0.35", ls="--", lw=1.2, label=f"{PLOT_DRUG} on")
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


def _plot_ldoi_models(
    *,
    ldoi_rows: Sequence[dict],
    cell_line: str,
    log_dir: Path,
    cache_dir: Path,
    legacy_cache_dirs: Sequence[Path],
    stamp: str,
    full_evaluator,
    data_path: Path,
    maskfunction,
    next_name,
) -> None:
    """Plot each LDOI leader's delayed-drug trajectory for ``cell_line``."""
    if not PLOT:
        return
    print(
        f"\nplotting {len(ldoi_rows)} LDOI models for {cell_line} "
        f"with {PLOT_DRUG}=1 …"
    )
    for row in ldoi_rows:
        rank = int(row["rank_ldoi"])
        model_path = Path(str(row["model_path"]))
        model = load_model(model_path, base=full_evaluator.base)
        primes = model.primes
        rules_safe, name_map = _rules_for_model(model_path, primes)
        print(
            f"\n--- plot #{rank}/{len(ldoi_rows)}  {model_path.stem}  [{cell_line}] ---"
        )
        traj, varnames, traj_path = _ensure_drug_traj(
            cache_dir=cache_dir,
            legacy_cache_dirs=legacy_cache_dirs,
            model_path=model_path,
            model_stem=model_path.stem,
            cell_line=cell_line,
            primes=primes,
            rules_safe=rules_safe,
            name_map=name_map,
            experiments=full_evaluator.experiments,
            data_path=data_path,
            maskfunction=maskfunction,
            next_name=next_name,
        )
        print(f"  source [{cell_line}]: {traj_path.name}")
        fig_path = _write_traj_plot(
            log_dir / f"traj_ldoi{rank}_{row['model']}_{stamp}.png",
            [
                (
                    cell_line,
                    _phenotype_series(traj, varnames, list(primes), PLOT_NODES),
                )
            ],
            phase_steps=PHASE_STEPS,
            title=(
                f"{PLOT_DRUG} — {row['model']}  [{cell_line}]  "
                f"(LDOI #{rank}/{len(ldoi_rows)}, "
                f"{float(row['pct_ldoi']):.1f}%)"
            ),
        )
        print(f"  wrote plot: {fig_path}")


def main() -> None:
    run_dir = _resolve_run_dir(RUN_DIR)
    config_path = run_dir / "config.json"
    data_path = run_dir / "data.csv"
    for path, label in ((config_path, "config"), (data_path, "data")):
        if not path.is_file():
            raise SystemExit(f"missing {label}: {path}")
    _drug_cell()

    logs_root = Path(__file__).resolve().parent / "logs"
    batch_dir = logs_root / _SCRIPT_NAME / run_dir.name
    log_dir = batch_dir / _slug(PLOT_DRUG)
    log_dir.mkdir(parents=True, exist_ok=True)
    traj_cache_dir = traj_cache.cache_dir_for_batch(run_dir.name)
    traj_cache_dir.mkdir(parents=True, exist_ok=True)
    legacy_traj_cache_dirs = [
        log_dir / "traj_cache",
        *[
            cell_dir / "traj_cache"
            for cell_dir in sorted(p for p in log_dir.iterdir() if p.is_dir())
        ],
    ]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"{_SCRIPT_NAME}_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"log:     {log_path}")
    print(f"traj cache: {traj_cache_dir}")
    print(f"SMOKE:   {SMOKE}")
    print(f"OVERWRITE_TRAJ: {OVERWRITE_TRAJ}")
    print(f"OVERWRITE_SCORES: {OVERWRITE_SCORES}")
    print(
        f"TOP_N={TOP_N}  drug={PLOT_DRUG}=1  PHASE_STEPS={PHASE_STEPS}  "
        f"N_WALKERS={N_WALKERS}"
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

    scores = score_cache.ScoreCache.open(
        run_dir=run_dir,
        data_path=data_path,
        config_path=config_path,
        nav_method=full_evaluator.nav_method,
        group_column=GROUP_COLUMN,
        overwrite=OVERWRITE_SCORES,
    )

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

    maskfunction = None
    next_name = None
    if PLOT:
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

    cell_lines = _discover_cell_lines(data_path)
    print(f"cell lines: {cell_lines}")

    for cell_line in cell_lines:
        cell_dir = _cell_log_dir(log_dir, cell_line)
        cell_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'=' * 72}")
        print(f"CELL LINE: {cell_line}")
        print(f"{'=' * 72}")
        subset_ev = _build_cell_line_evaluator(
            full_evaluator,
            data_path,
            cell_line=cell_line,
        )
        experiments = subset_ev.experiments
        print(
            f"kept experiments [{cell_line}]: {len(experiments)}  "
            f"max_score={sum(exp.weight for exp in experiments):.6g}"
        )

        ldoi_rows: list[dict] = []
        for i, ref in enumerate(refs, start=1):
            model_path = Path(ref["path"])
            seed = ref["seed"]
            seed_label = f"seed {seed:03d}" if seed is not None else ref["source"]
            print(
                f"\n=== LDOI [{cell_line}] [{i}/{len(refs)}]  "
                f"{seed_label}  {model_path.name} ==="
            )
            cached = scores.lookup_partial(model_path, cell_line)
            n_nodes: int | None = None
            if cached is not None:
                score = float(cached["score"])
                max_score = float(cached["max_score"])
                n_exps = int(cached["n_exps"])
                n_nodes = cached.get("n_nodes")
                elapsed = 0.0
                print(
                    f"  cache hit: score: {score:.4g} / {max_score:.6g} "
                    f"({_pct(score, max_score):.1f}%)"
                )
            else:
                model = load_model(model_path, base=full_evaluator.base)
                t0 = perf_counter()
                result = subset_ev.evaluate(model)
                elapsed = perf_counter() - t0
                score = float(result.score)
                max_score = float(result.max_score)
                n_exps = len(experiments)
                n_nodes = len(model.primes)
                print(f"  {format_score(result)}  ({elapsed:.2f}s)")
                scores.store_partial(
                    model_path,
                    cell_line,
                    score=score,
                    max_score=max_score,
                    n_exps=n_exps,
                    source=str(ref["source"]),
                    seed=seed,
                    n_nodes=n_nodes,
                )
            pct = _pct(score, max_score)
            ldoi_rows.append(
                {
                    "cell_line": cell_line,
                    "rank_ldoi": 0,
                    "source": ref["source"],
                    "seed": "" if seed is None else seed,
                    "model": model_path.stem,
                    "model_path": str(model_path),
                    "n_nodes": "" if n_nodes is None else n_nodes,
                    "n_exps": n_exps,
                    "max_score": max_score,
                    "score_ldoi": score,
                    "pct_ldoi": pct,
                    "elapsed_ldoi_s": elapsed,
                }
            )

        ldoi_rows.sort(key=lambda r: (-float(r["score_ldoi"]), str(r["model"])))
        for rank, row in enumerate(ldoi_rows, start=1):
            row["rank_ldoi"] = rank

        ldoi_csv = cell_dir / f"ldoi_scores_{stamp}.csv"
        with ldoi_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=ldoi_fields)
            writer.writeheader()
            writer.writerows(ldoi_rows)
        print(f"\nwrote LDOI CSV [{cell_line}]: {ldoi_csv}")
        print(f"top LDOI [{cell_line}]:")
        top_rows = ldoi_rows[:TOP_N]
        for row in top_rows:
            print(
                f"  #{row['rank_ldoi']}  {row['model']}  "
                f"{float(row['score_ldoi']):.4g}/{row['max_score']} "
                f"({float(row['pct_ldoi']):.1f}%)"
            )
        if not top_rows:
            raise SystemExit(f"no LDOI scores for {cell_line!r}")

        if PLOT:
            _plot_ldoi_models(
                ldoi_rows=top_rows,
                cell_line=cell_line,
                log_dir=cell_dir,
                cache_dir=traj_cache_dir,
                legacy_cache_dirs=legacy_traj_cache_dirs,
                stamp=stamp,
                full_evaluator=full_evaluator,
                data_path=data_path,
                maskfunction=maskfunction,
                next_name=next_name,
            )

    print(
        f"score cache: hits={scores.hits}  misses={scores.misses}  "
        f"path={scores.path}"
    )
    print("done.")
    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
