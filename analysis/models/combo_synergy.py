#!/usr/bin/env python3
"""Best cell-line models, delayed full-media combo trajectories, synergy.

For a batch:

1. Read cached partial NAV scores and keep the best model for each cell line.
2. Simulate that model in full media: untreated, each of 18 drugs, and every
   drug pair. Drugs are delayed until ``PHASE_STEPS``, as in the other
   trajectory scripts. Trajectories are loaded from / written to the shared
   ``traj_cache``.
3. For every pair, form the quadruple untreated / A / B / A+B. Average the
   last ``NAV_STEPS`` of Apoptosis and Proliferation, then compare to the
   training experiments. Coverage is out of 10 slots (4 absolute + 6
   pairwise); a slot counts if either phenotype has a matching entry.
4. Plot pairs where the model is synergistic: A+B proliferation at least
   ``SYNERGY_THRESHOLD`` below both singles, or A+B apoptosis at least
   ``SYNERGY_THRESHOLD`` above both singles.

Writes under
``analysis/models/logs/combo_synergy/<batch_run_id>/``:
console log, best-model CSV, per-quadruple CSV, and synergy PNGs under
each ``<cell_line>/``. Partial scores use
``analysis/models/logs/score_cache/<batch_run_id>/``. Trajectories use
``analysis/models/logs/traj_cache/<batch_run_id>/``.

Edit the knobs below, then::

    python boolmore/analysis/models/combo_synergy.py

Smoke two MCF7 pairs with full walker / step counts::

    CELL_LINE_FILTER=MCF7 \\
    PAIR_FILTER=Everolimus+Fulvestrant,Everolimus+Trametinib \\
    python boolmore/analysis/models/combo_synergy.py

Force re-simulation::

    OVERWRITE_TRAJ=1 python boolmore/analysis/models/combo_synergy.py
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
from itertools import combinations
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
from boolmore.evaluation.agreement import (
    _agreement_score,
    _comparative_predict_value,
    entity_max_level,
)
from boolmore.evaluation.score import format_score
from boolmore.inference.asp_backend import ensure_asp_backend
from boolmore.io.load import load_model
from boolmore.io.nav import experiment_ids_by_column
from boolmore.io.paths import project_root
from boolmore.outcome import ComparativeOutcome, parse_outcome
from boolmore.run_setup import build_evaluator, build_partial_evaluator

# --- edit these to analyze a different batch ---
RUN_DIR = "case_study/breast_cancer/runs/20261217T172552Z"
MAX_MODELS: int | None = None  # None = all discovered models
SEED_FILTER: set[int] | None = None  # e.g. {0, 4, 6}; None = all seeds
INCLUDE_BASE = True
INCLUDE_STARTS = True
INCLUDE_SEEDS = True
PLOT = True
# True / OVERWRITE_TRAJ=1: ignore traj_cache and re-simulate full trajectories.
OVERWRITE_TRAJ = os.environ.get("OVERWRITE_TRAJ") == "1"
# True / OVERWRITE_SCORES=1: ignore shared score_cache and re-score.
OVERWRITE_SCORES = os.environ.get("OVERWRITE_SCORES") == "1"

GROUP_COLUMN = "Cell line"
CULTURE_NOTES_COLUMN = "Culture notes"
CULTURE_SIGNALS_COLUMN = "Culture Signals"
PROFILE_COLUMN = "Cell line characteristic profile"
DRUG_COLUMN = "Drug treatment/intervention"
FULL_MEDIA_NOTES = "full"
FULL_MEDIA_SIGNALS = "ES=1,INS=0,NRG1=0"

DRUGS: tuple[str, ...] = (
    "AKTinh",
    "Alpelisib",
    "Dasatinib",
    "Erlotinib",
    "Everolimus",
    "Fulvestrant",
    "Gefitinib",
    "Ipatasertib",
    "Lapatinib",
    "Navitoclax",
    "Neratinib",
    "Palbociclib",
    "Pertuzumab",
    "S63845",
    "Tamoxifen",
    "Trametinib",
    "Trastuzumab",
    "Venetoclax",
)
PHENOTYPES: tuple[str, ...] = ("Apoptosis", "Proliferation")

# Optional smoke filters. Empty / None = all cell lines and all pairs.
CELL_LINE_FILTER: set[str] | None = None
PAIR_FILTER: set[tuple[str, str]] | None = None

# Delayed-drug horizon: PHASE_STEPS before + PHASE_STEPS after drug onset.
PHASE_STEPS = 100
NAV_STEPS = 50
# A+B must differ from both A and B by at least this NAV amount to plot.
SYNERGY_THRESHOLD = 0.1
N_WALKERS = 2048
THREADS_PER_BLOCK: tuple[int, int] = (16, 16)
UPDATE_SCHEME = "asynchronous_set"
SET_UPDATE_PROB = 0.5
# ------------------------------------------------

_SCRIPT_NAME = "combo_synergy"
_SEED_DIR_RE = re.compile(r"^seed_(\d+)$")
_DRUG_SET = frozenset(DRUGS)


def _parse_csv_filter(raw: str | None) -> set[str] | None:
    if raw is None or not raw.strip():
        return None
    return {part.strip() for part in raw.split(",") if part.strip()}


def _parse_pair_filter(raw: str | None) -> set[tuple[str, str]] | None:
    if raw is None or not raw.strip():
        return None
    pairs: set[tuple[str, str]] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        names = [name.strip() for name in token.split("+") if name.strip()]
        if len(names) != 2:
            raise SystemExit(
                f"PAIR_FILTER entries must look like DrugA+DrugB, got {token!r}"
            )
        a, b = sorted(names)
        pairs.add((a, b))
    return pairs


_env_lines = _parse_csv_filter(os.environ.get("CELL_LINE_FILTER"))
if _env_lines is not None:
    CELL_LINE_FILTER = _env_lines
_env_pairs = _parse_pair_filter(os.environ.get("PAIR_FILTER"))
if _env_pairs is not None:
    PAIR_FILTER = _env_pairs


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


def _slug(text: str) -> str:
    """Filesystem-safe token; keep ``+`` / ``-`` so cell lines stay distinct."""
    return re.sub(r"[^A-Za-z0-9_+\-]+", "_", text)


def _kernel_slug(text: str) -> str:
    """CUDA / CuPy kernel identifier token; map ``+`` / ``-`` to words."""
    slug = text.replace("+", "_plus").replace("-", "_minus")
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", slug)
    if not slug or not (slug[0].isalpha() or slug[0] == "_"):
        slug = f"k_{slug}"
    return slug


def _parse_assignment(cell: str) -> list[tuple[str, int]]:
    text = (cell or "").strip()
    if not text or text == "-":
        return []
    items: list[tuple[str, int]] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, raw = part.partition("=")
        if not sep:
            raise SystemExit(f"expected name=value, got {part!r}")
        items.append((name.strip(), int(raw.strip())))
    return items


def _merge_clamps(
    *groups: Sequence[tuple[str, int]],
) -> list[tuple[str, int]]:
    seen: dict[str, int] = {}
    for group in groups:
        for node, value in group:
            prev = seen.get(node)
            if prev is None:
                seen[node] = int(value)
            elif prev != int(value):
                raise SystemExit(
                    f"conflicting clamp for {node!r}: {prev} vs {value}"
                )
    return sorted(seen.items())


def _clamps_fingerprint(
    permanent: Sequence[tuple[str, int]],
    delayed: Sequence[tuple[str, int]],
) -> str:
    payload = {
        "permanent": [(n, int(v)) for n, v in permanent],
        "delayed": [(n, int(v)) for n, v in delayed],
        "media": "full",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def _condition_key(drugs: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(drugs))


def _condition_label(drugs: Sequence[str]) -> str:
    key = _condition_key(drugs)
    return "none" if not key else "+".join(key)


def _traj_tag(cell_line: str, drugs: Sequence[str]) -> str:
    label = "nodrug" if not drugs else "_".join(_condition_key(drugs))
    return f"{_slug(cell_line)}_full_{_slug(label)}"


def _kernel_tag(cell_line: str, drugs: Sequence[str]) -> str:
    label = "nodrug" if not drugs else "_".join(_condition_key(drugs))
    return f"{_kernel_slug(cell_line)}_full_{_kernel_slug(label)}"


def _discover_cell_lines(data_path: Path) -> list[str]:
    by_group = experiment_ids_by_column(data_path, GROUP_COLUMN, id_col="id")
    cell_lines = [name for name in sorted(by_group) if str(name).strip()]
    if CELL_LINE_FILTER is not None:
        missing = sorted(CELL_LINE_FILTER - set(cell_lines))
        if missing:
            raise SystemExit(f"CELL_LINE_FILTER values not in data: {missing}")
        cell_lines = [name for name in cell_lines if name in CELL_LINE_FILTER]
    if not cell_lines:
        raise SystemExit(f"no {GROUP_COLUMN!r} values in {data_path}")
    return cell_lines


def _cell_line_profiles(data_path: Path) -> dict[str, str]:
    profiles: dict[str, str] = {}
    with data_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cell_line = str(row.get(GROUP_COLUMN, "") or "").strip()
            profile = str(row.get(PROFILE_COLUMN, "") or "").strip()
            if not cell_line:
                continue
            prev = profiles.get(cell_line)
            if prev is None:
                profiles[cell_line] = profile
            elif prev != profile:
                raise SystemExit(
                    f"inconsistent {PROFILE_COLUMN} for {cell_line!r}"
                )
    return profiles


def _data_rows_by_id(data_path: Path) -> dict[int, dict[str, str]]:
    with data_path.open(newline="", encoding="utf-8") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def _rules_for_model(model_path: Path, primes: dict) -> tuple[str, Mapping[str, str]]:
    companion = _companion_bnet(model_path)
    if companion is not None:
        raw_rules = bnet_rules_for_cubewalkers(companion)
    else:
        from pyboolnet.file_exchange import primes2bnet

        complete = primes2bnet(primes, fname_bnet=None, minimize=False, header=True)
        raw_rules = _rules_text_for_cubewalkers(complete)
    return rewrite_bnet_rules_for_cubewalkers(raw_rules)


def _remap_traj_to_original(
    traj: np.ndarray,
    varnames_safe: Sequence[str],
    name_map: Mapping[str, str],
) -> tuple[np.ndarray, list[str]]:
    inv = {safe: orig for orig, safe in name_map.items()}
    return traj, [inv.get(name, name) for name in varnames_safe]


def _phenotype_series(
    traj: np.ndarray,
    varnames: Sequence[str],
    node_names: Sequence[str],
    phenotypes: Sequence[str] = PHENOTYPES,
) -> dict[str, np.ndarray]:
    idx_by_name = {name: i for i, name in enumerate(varnames)}
    out: dict[str, np.ndarray] = {}
    for node in phenotypes:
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


def _nav_from_traj(
    traj: np.ndarray,
    varnames: Sequence[str],
    node_names: Sequence[str],
    *,
    nav_steps: int,
) -> dict[str, float]:
    series = _phenotype_series(traj, varnames, node_names)
    window = int(nav_steps)
    if window < 1 or window > traj.shape[0]:
        raise SystemExit(f"NAV_STEPS={nav_steps} invalid for T={traj.shape[0]}")
    return {name: float(np.mean(values[-window:])) for name, values in series.items()}


def _permanent_clamps(
    cell_line: str,
    profiles: Mapping[str, str],
    primes: Mapping[str, Any],
) -> list[tuple[str, int]]:
    if cell_line not in profiles:
        raise SystemExit(f"missing {PROFILE_COLUMN} for {cell_line!r}")
    merged = _merge_clamps(
        _parse_assignment(FULL_MEDIA_SIGNALS),
        _parse_assignment(profiles[cell_line]),
    )
    return [(n, v) for n, v in merged if n in primes]


def _needed_conditions(pairs: Sequence[tuple[str, str]]) -> list[tuple[str, ...]]:
    needed: set[tuple[str, ...]] = {()}
    for a, b in pairs:
        needed.add((a,))
        needed.add((b,))
        needed.add(_condition_key((a, b)))
    return sorted(needed, key=lambda key: (len(key), key))


def _all_pairs() -> list[tuple[str, str]]:
    pairs = [tuple(sorted(pair)) for pair in combinations(DRUGS, 2)]
    if PAIR_FILTER is not None:
        unknown = sorted(
            {name for pair in PAIR_FILTER for name in pair} - _DRUG_SET
        )
        if unknown:
            raise SystemExit(f"PAIR_FILTER drugs not in DRUGS: {unknown}")
        missing = sorted(PAIR_FILTER - set(pairs))
        if missing:
            raise SystemExit(f"PAIR_FILTER pairs not in combinations: {missing}")
        pairs = [pair for pair in pairs if pair in PAIR_FILTER]
    return pairs


def _traj_cache_paths(
    cache_dir: Path,
    model_stem: str,
    tag: str,
) -> tuple[Path, Path]:
    return traj_cache.cache_paths(
        cache_dir,
        model_stem,
        tag,
        phase_steps=PHASE_STEPS,
        n_walkers=N_WALKERS,
        update_scheme=UPDATE_SCHEME,
        set_update_prob=SET_UPDATE_PROB,
    )


def _ensure_condition_traj(
    *,
    cache_dir: Path,
    cw_model: Any | None,
    model_path: Path,
    model_stem: str,
    cell_line: str,
    drugs: Sequence[str],
    primes: Mapping[str, Any],
    rules_safe: str,
    name_map: Mapping[str, str],
    permanent: Sequence[tuple[str, int]],
    maskfunction,
    next_name,
) -> tuple[np.ndarray, list[str], Path, Any | None]:
    """Load or simulate one delayed full-media trajectory."""
    delayed = [(name, 1) for name in _condition_key(drugs)]
    missing = [name for name, _ in delayed if name not in primes]
    if missing:
        raise SystemExit(
            f"drug nodes missing from model {model_stem}: {missing}"
        )
    tag = _traj_tag(cell_line, drugs)
    fingerprint = _clamps_fingerprint(permanent, delayed)
    model_digest = traj_cache.file_sha256(model_path)
    npz_path, csv_path = _traj_cache_paths(cache_dir, model_stem, tag)
    drug_label = _condition_label(drugs)
    if not OVERWRITE_TRAJ:
        loaded = traj_cache.load_traj_cache(npz_path)
        if loaded is not None:
            traj, varnames, meta = loaded
            if traj_cache.meta_matches(
                meta,
                tag=tag,
                cell_line=cell_line,
                drug=drug_label,
                phase_steps=PHASE_STEPS,
                n_walkers=N_WALKERS,
                update_scheme=UPDATE_SCHEME,
                set_update_prob=SET_UPDATE_PROB,
                fingerprint=fingerprint,
                model_digest=model_digest,
            ):
                print(
                    f"  traj cache hit [{cell_line} {drug_label}]: "
                    f"{npz_path.name}  shape={traj.shape}"
                )
                return traj, varnames, npz_path, cw_model
            print(f"  traj cache meta mismatch, ignoring {npz_path.name}")
    elif npz_path.is_file():
        print(f"  OVERWRITE_TRAJ: re-simulating [{cell_line}] {drug_label}")

    if cw_model is None:
        n_time_steps = 2 * int(PHASE_STEPS)
        cw_model = _make_cw_model(
            rules_safe,
            n_time_steps=n_time_steps,
            n_walkers=N_WALKERS,
            model_name=next_name(f"combo_{_kernel_slug(cell_line)}"),
        )

    permanent_safe = remap_clamps(list(permanent), name_map) or []
    delayed_safe = remap_clamps(list(delayed), name_map) or []
    n_time_steps = 2 * int(PHASE_STEPS)
    intervals = _timed_clamp_intervals(
        permanent_safe, delayed_safe, phase_steps=PHASE_STEPS
    )
    t0 = perf_counter()
    traj_safe, varnames_safe = _simulate_traj_on_model(
        cw_model,
        n_time_steps=n_time_steps,
        threads_per_block=THREADS_PER_BLOCK,
        maskfunction=maskfunction,
        set_update_prob=SET_UPDATE_PROB,
        clamp_intervals=intervals,
    )
    print(
        f"  traj simulate [{tag}]: {perf_counter() - t0:.2f}s  "
        f"shape={traj_safe.shape}  delayed={delayed}"
    )
    traj, varnames = _remap_traj_to_original(traj_safe, varnames_safe, name_map)
    traj_cache.save_traj_cache(
        npz_path,
        csv_path,
        traj=traj,
        varnames=varnames,
        model_stem=model_stem,
        tag=tag,
        cell_line=cell_line,
        drug=drug_label,
        fingerprint=fingerprint,
        phase_steps=PHASE_STEPS,
        n_walkers=N_WALKERS,
        update_scheme=UPDATE_SCHEME,
        set_update_prob=SET_UPDATE_PROB,
        drug_onset=PHASE_STEPS,
        model_digest=model_digest,
    )
    print(f"  wrote traj cache: {npz_path}")
    return traj, varnames, npz_path, cw_model


def _intervention_drugs(
    intervention: Sequence[tuple[str, int]],
) -> tuple[frozenset[str], bool]:
    """Return ``(drug names at 1, has_extra)`` for a drug-only intervention."""
    drugs: set[str] = set()
    extra = False
    for node, value in intervention:
        if node in _DRUG_SET and int(value) == 1:
            drugs.add(node)
        else:
            extra = True
    return frozenset(drugs), extra


def _row_is_full_media(row: Mapping[str, str]) -> bool:
    notes = str(row.get(CULTURE_NOTES_COLUMN, "") or "").strip()
    signals = str(row.get(CULTURE_SIGNALS_COLUMN, "") or "").strip()
    return notes == FULL_MEDIA_NOTES and signals == FULL_MEDIA_SIGNALS


def _experiment_match(
    exp,
    row: Mapping[str, str],
    *,
    cell_line: str,
) -> tuple[frozenset[str], str] | None:
    if str(row.get(GROUP_COLUMN, "") or "") != cell_line:
        return None
    if not _row_is_full_media(row):
        return None
    observed = str(exp.observed)
    if observed not in PHENOTYPES:
        return None
    drugs, extra = _intervention_drugs(exp.intervention)
    if extra:
        return None
    return drugs, observed


def _quad_conditions(drug_a: str, drug_b: str) -> dict[str, frozenset[str]]:
    return {
        "none": frozenset(),
        "A": frozenset({drug_a}),
        "B": frozenset({drug_b}),
        "AB": frozenset({drug_a, drug_b}),
    }


def _slot_ids() -> list[str]:
    slots = ["abs:none", "abs:A", "abs:B", "abs:AB"]
    names = ["none", "A", "B", "AB"]
    for left, right in combinations(names, 2):
        slots.append(f"cmp:{left}-{right}")
    return slots


def _pair_slot(left: str, right: str) -> str:
    order = {"none": 0, "A": 1, "B": 2, "AB": 3}
    a, b = (left, right) if order[left] < order[right] else (right, left)
    return f"cmp:{a}-{b}"


def _score_quadruple(
    *,
    cell_line: str,
    drug_a: str,
    drug_b: str,
    navs: Mapping[tuple[str, ...], Mapping[str, float]],
    experiments: Sequence[Any],
    rows_by_id: Mapping[int, Mapping[str, str]],
    node_names: Sequence[str],
) -> dict[str, Any]:
    """Coverage /10 and mean agreement for one quadruple."""
    conds = _quad_conditions(drug_a, drug_b)
    key_to_name = {drugs: name for name, drugs in conds.items()}
    exp_by_id = {int(exp.id): exp for exp in experiments}
    matched: dict[str, list[dict[str, Any]]] = {slot: [] for slot in _slot_ids()}

    for exp in experiments:
        row = rows_by_id.get(int(exp.id))
        if row is None:
            continue
        hit = _experiment_match(exp, row, cell_line=cell_line)
        if hit is None:
            continue
        drugs, observed = hit
        if drugs not in key_to_name:
            continue
        this_name = key_to_name[drugs]
        outcome = exp.outcome
        if not isinstance(outcome, ComparativeOutcome):
            # Absolute rows may also be stored as parsed floats / labels.
            if isinstance(outcome, str):
                try:
                    outcome = parse_outcome(outcome)
                except ValueError:
                    continue
            if isinstance(outcome, ComparativeOutcome):
                pass
            else:
                slot = f"abs:{this_name}"
                predict = float(navs[_condition_key(drugs)][observed])
                agreement = _agreement_score(outcome, predict)
                matched[slot].append(
                    {
                        "id": int(exp.id),
                        "observed": observed,
                        "agreement": agreement,
                    }
                )
                continue

        other = exp_by_id.get(int(outcome.other_id))
        if other is None:
            continue
        other_row = rows_by_id.get(int(other.id))
        if other_row is None:
            continue
        other_hit = _experiment_match(other, other_row, cell_line=cell_line)
        if other_hit is None:
            continue
        other_drugs, other_observed = other_hit
        if other_observed != observed or other_drugs not in key_to_name:
            continue
        other_name = key_to_name[other_drugs]
        if other_name == this_name:
            continue
        slot = _pair_slot(this_name, other_name)
        this_val = float(navs[_condition_key(drugs)][observed])
        other_val = float(navs[_condition_key(other_drugs)][observed])
        predict = _comparative_predict_value(outcome, this_val, other_val)
        max_level = None
        if outcome.relation != "same":
            related = _related_node_names(observed, node_names)
            max_level = entity_max_level(observed, related)
        agreement = _agreement_score(outcome, predict, max_level=max_level)
        matched[slot].append(
            {
                "id": int(exp.id),
                "observed": observed,
                "agreement": agreement,
            }
        )

    covered = [slot for slot, rows in matched.items() if rows]
    agreements = [
        float(item["agreement"])
        for rows in matched.values()
        for item in rows
    ]
    mean_agreement = (
        float(sum(agreements) / len(agreements)) if agreements else float("nan")
    )
    return {
        "coverage": len(covered),
        "coverage_slots": covered,
        "n_matched_rows": len(agreements),
        "mean_agreement": mean_agreement,
        "matched": matched,
    }


def _is_synergy(
    navs: Mapping[tuple[str, ...], Mapping[str, float]],
    drug_a: str,
    drug_b: str,
    *,
    threshold: float = SYNERGY_THRESHOLD,
) -> tuple[bool, bool, bool]:
    a = navs[(drug_a,)]
    b = navs[(drug_b,)]
    ab = navs[_condition_key((drug_a, drug_b))]
    gap = float(threshold)
    prolif = (
        float(a["Proliferation"]) - float(ab["Proliferation"]) >= gap
        and float(b["Proliferation"]) - float(ab["Proliferation"]) >= gap
    )
    apop = (
        float(ab["Apoptosis"]) - float(a["Apoptosis"]) >= gap
        and float(ab["Apoptosis"]) - float(b["Apoptosis"]) >= gap
    )
    return prolif or apop, prolif, apop


def _write_synergy_plot(
    path: Path,
    *,
    cell_line: str,
    drug_a: str,
    drug_b: str,
    series: Mapping[tuple[str, ...], Mapping[str, np.ndarray]],
    coverage: int,
    agreement: float,
    phase_steps: int,
) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 7.4), sharex=True)
    colors = {
        drug_a: "#1f4e79",
        drug_b: "#c45c26",
        f"{drug_a}+{drug_b}": "#2a9d8f",
    }
    curves = [
        ((drug_a,), drug_a),
        ((drug_b,), drug_b),
        (_condition_key((drug_a, drug_b)), f"{drug_a}+{drug_b}"),
    ]
    for ax, phenotype in zip(axes, ("Apoptosis", "Proliferation"), strict=True):
        for key, label in curves:
            values = series[key][phenotype]
            t = np.arange(values.shape[0])
            ax.plot(t, values, lw=1.8, label=label, color=colors[label])
        ax.axvline(phase_steps, color="0.35", ls="--", lw=1.2, label="drugs on")
        ax.set_xlim(0, int(t[-1]))
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(f"{phenotype} NAV")
        ax.grid(True, which="major", color="0.88", lw=0.7)
        ax.legend(loc="best", frameon=False, fontsize=8)
    axes[-1].set_xlabel("time step")
    agr = "n/a" if math.isnan(agreement) else f"{agreement:.3f}"
    fig.suptitle(
        f"{cell_line}  {drug_a} + {drug_b}    "
        f"coverage {coverage}/10    agreement {agr}",
        fontsize=11,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _select_best_models(
    *,
    refs: Sequence[dict],
    cell_lines: Sequence[str],
    scores,
    evaluator,
    data_path: Path,
) -> list[dict]:
    """Score / cache partials and return one best model per cell line."""
    subset_evaluators = {}
    for cell_line in cell_lines:
        try:
            subset_evaluators[cell_line] = build_partial_evaluator(
                evaluator,
                data_path,
                column=GROUP_COLUMN,
                value=cell_line,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    scored: dict[str, list[dict]] = {cl: [] for cl in cell_lines}
    for i, ref in enumerate(refs, start=1):
        path: Path = ref["path"]
        seed_label = "—" if ref["seed"] is None else f"{ref['seed']:03d}"
        print(
            f"\n=== score [{i}/{len(refs)}] {ref['source']} "
            f"seed={seed_label}  {path.name} ==="
        )
        model = None
        cached_whole = scores.lookup_whole(path)
        if cached_whole is not None:
            whole_score = float(cached_whole["score"])
        else:
            model = load_model(path, base=evaluator.base)
            whole = evaluator.evaluate(model)
            whole_score = float(whole.score)
            print(f"  whole: {format_score(whole)}")
            scores.store_whole(
                path,
                score=whole_score,
                max_score=float(whole.max_score),
                n_exps=len(evaluator.experiments),
                source=str(ref["source"]),
                seed=ref["seed"],
                n_nodes=len(model.primes),
            )

        for cell_line in cell_lines:
            sub_ev = subset_evaluators[cell_line]
            cached = scores.lookup_partial(path, cell_line)
            if cached is not None:
                score = float(cached["score"])
                max_score = float(cached["max_score"])
                n_exps = int(cached["n_exps"])
                print(
                    f"  {cell_line}: cache hit  {score:.4g} / {max_score:.6g} "
                    f"({_pct(score, max_score):.1f}%)"
                )
            else:
                if model is None:
                    model = load_model(path, base=evaluator.base)
                t0 = perf_counter()
                result = sub_ev.evaluate(model)
                elapsed = perf_counter() - t0
                score = float(result.score)
                max_score = float(result.max_score)
                n_exps = len(sub_ev.experiments)
                print(f"  {cell_line}: {format_score(result)}  ({elapsed:.2f}s)")
                scores.store_partial(
                    path,
                    cell_line,
                    score=score,
                    max_score=max_score,
                    n_exps=n_exps,
                    source=str(ref["source"]),
                    seed=ref["seed"],
                    n_nodes=len(model.primes),
                )
            scored[cell_line].append(
                {
                    "cell_line": cell_line,
                    "source": ref["source"],
                    "seed": "" if ref["seed"] is None else ref["seed"],
                    "model": path.stem,
                    "path": path,
                    "score": score,
                    "max_score": max_score,
                    "pct": _pct(score, max_score),
                    "n_exps": n_exps,
                    "whole_score": whole_score,
                }
            )

    best_rows: list[dict] = []
    for cell_line in cell_lines:
        ranked = sorted(
            scored[cell_line],
            key=lambda row: (
                -float(row["score"]),
                -float(row["whole_score"]),
                str(row["path"]),
            ),
        )
        winner = ranked[0]
        print(
            f"best [{cell_line}]: {winner['model']}  "
            f"{winner['score']:.4g}/{winner['max_score']} "
            f"({winner['pct']:.1f}%)"
        )
        best_rows.append(winner)
    return best_rows


def main() -> None:
    run_dir = _resolve_run_dir(sys.argv[1] if len(sys.argv) > 1 else RUN_DIR)
    config_path = run_dir / "config.json"
    data_path = run_dir / "data.csv"
    for path, label in ((config_path, "config"), (data_path, "data")):
        if not path.is_file():
            raise SystemExit(f"missing {label}: {path}")

    log_dir = (
        Path(__file__).resolve().parent / "logs" / _SCRIPT_NAME / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    traj_cache_dir = traj_cache.cache_dir_for_batch(run_dir.name)
    traj_cache_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"{_SCRIPT_NAME}_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"config:  {config_path}")
    print(f"data:    {data_path}")
    print(f"log:     {log_path}")
    print(f"traj cache: {traj_cache_dir}")
    print(f"OVERWRITE_TRAJ: {OVERWRITE_TRAJ}")
    print(f"OVERWRITE_SCORES: {OVERWRITE_SCORES}")
    print(f"CELL_LINE_FILTER: {CELL_LINE_FILTER}")
    print(f"PAIR_FILTER: {PAIR_FILTER}")
    print(
        f"PHASE_STEPS={PHASE_STEPS}  NAV_STEPS={NAV_STEPS}  "
        f"N_WALKERS={N_WALKERS}  SYNERGY_THRESHOLD={SYNERGY_THRESHOLD}"
    )
    print(
        f"UPDATE_SCHEME={UPDATE_SCHEME}  SET_UPDATE_PROB={SET_UPDATE_PROB}  "
        f"THREADS_PER_BLOCK={THREADS_PER_BLOCK}"
    )
    print(f"full media: notes={FULL_MEDIA_NOTES!r}  signals={FULL_MEDIA_SIGNALS}")
    print(f"drugs ({len(DRUGS)}): {list(DRUGS)}")

    if len(DRUGS) != 18:
        raise SystemExit(f"expected 18 drugs, got {len(DRUGS)}")
    pairs = _all_pairs()
    print(f"pairs: {len(pairs)}")

    ensure_asp_backend()
    print("building full evaluator …")
    evaluator = build_evaluator(config_path, verbose=True)
    if evaluator.run_type != "NAV":
        raise SystemExit(f"expected NAV run_type, got {evaluator.run_type!r}")

    missing_drugs = [name for name in DRUGS if name not in evaluator.base.primes]
    if missing_drugs:
        raise SystemExit(f"drug nodes missing from base model: {missing_drugs}")

    scores = score_cache.ScoreCache.open(
        run_dir=run_dir,
        data_path=data_path,
        config_path=config_path,
        nav_method=evaluator.nav_method,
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
    print(f"models: {len(refs)}")

    cell_lines = _discover_cell_lines(data_path)
    print(f"cell lines: {cell_lines}")
    profiles = _cell_line_profiles(data_path)
    rows_by_id = _data_rows_by_id(data_path)

    best_rows = _select_best_models(
        refs=refs,
        cell_lines=cell_lines,
        scores=scores,
        evaluator=evaluator,
        data_path=data_path,
    )
    best_csv = log_dir / f"best_models_{stamp}.csv"
    with best_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "cell_line",
                "source",
                "seed",
                "model",
                "path",
                "score",
                "max_score",
                "pct",
                "n_exps",
                "whole_score",
            ],
        )
        writer.writeheader()
        for row in best_rows:
            out = dict(row)
            out["path"] = str(Path(row["path"]).relative_to(run_dir))
            writer.writerow(out)
    print(f"wrote best models: {best_csv}")

    print("\nchecking CubeWalkers / CUDA …")
    cw, _cp = require_cubewalkers()
    try:
        maskfunction = getattr(cw.update_schemes, UPDATE_SCHEME)
    except AttributeError as exc:
        raise SystemExit(f"unknown UPDATE_SCHEME={UPDATE_SCHEME!r}") from exc
    next_name = make_model_namer()
    print("CubeWalkers OK")

    quad_rows: list[dict] = []
    n_plots = 0
    for best in best_rows:
        cell_line = str(best["cell_line"])
        model_path = Path(best["path"])
        cell_dir = log_dir / cell_line
        cell_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{'=' * 72}")
        print(f"CELL LINE: {cell_line}  model={model_path.stem}")
        print(f"{'=' * 72}")

        model = load_model(model_path, base=evaluator.base)
        primes = model.primes
        rules_safe, name_map = _rules_for_model(model_path, primes)
        permanent = _permanent_clamps(cell_line, profiles, primes)
        print(f"permanent clamps: {permanent}")

        needed = _needed_conditions(pairs)
        print(f"conditions to load/simulate: {len(needed)}")
        trajs: dict[tuple[str, ...], tuple[np.ndarray, list[str]]] = {}
        series: dict[tuple[str, ...], dict[str, np.ndarray]] = {}
        navs: dict[tuple[str, ...], dict[str, float]] = {}
        cw_model = None
        node_names = list(primes)
        for drugs in needed:
            traj, varnames, traj_path, cw_model = _ensure_condition_traj(
                cache_dir=traj_cache_dir,
                cw_model=cw_model,
                model_path=model_path,
                model_stem=model_path.stem,
                cell_line=cell_line,
                drugs=drugs,
                primes=primes,
                rules_safe=rules_safe,
                name_map=name_map,
                permanent=permanent,
                maskfunction=maskfunction,
                next_name=next_name,
            )
            print(f"  source [{_condition_label(drugs)}]: {traj_path.name}")
            trajs[drugs] = (traj, varnames)
            series[drugs] = _phenotype_series(traj, varnames, node_names)
            navs[drugs] = _nav_from_traj(
                traj, varnames, node_names, nav_steps=NAV_STEPS
            )
            print(
                f"  NAV last {NAV_STEPS}: "
                f"Apoptosis={navs[drugs]['Apoptosis']:.4f}  "
                f"Proliferation={navs[drugs]['Proliferation']:.4f}"
            )

        for drug_a, drug_b in pairs:
            scored = _score_quadruple(
                cell_line=cell_line,
                drug_a=drug_a,
                drug_b=drug_b,
                navs=navs,
                experiments=evaluator.experiments,
                rows_by_id=rows_by_id,
                node_names=node_names,
            )
            synergistic, prolif_syn, apop_syn = _is_synergy(navs, drug_a, drug_b)
            none = navs[()]
            a = navs[(drug_a,)]
            b = navs[(drug_b,)]
            ab = navs[_condition_key((drug_a, drug_b))]
            agr = scored["mean_agreement"]
            print(
                f"\nquadruple {drug_a}+{drug_b}: "
                f"coverage={scored['coverage']}/10  "
                f"agreement={agr if not math.isnan(agr) else 'n/a'}  "
                f"matched_rows={scored['n_matched_rows']}  "
                f"synergy={synergistic} "
                f"(prolif={prolif_syn}, apop={apop_syn})"
            )
            print(f"  slots: {scored['coverage_slots']}")
            row = {
                "cell_line": cell_line,
                "model": model_path.stem,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "coverage": scored["coverage"],
                "coverage_slots": ";".join(scored["coverage_slots"]),
                "n_matched_rows": scored["n_matched_rows"],
                "mean_agreement": agr,
                "synergy": synergistic,
                "synergy_proliferation": prolif_syn,
                "synergy_apoptosis": apop_syn,
                "nav_none_apoptosis": none["Apoptosis"],
                "nav_none_proliferation": none["Proliferation"],
                "nav_a_apoptosis": a["Apoptosis"],
                "nav_a_proliferation": a["Proliferation"],
                "nav_b_apoptosis": b["Apoptosis"],
                "nav_b_proliferation": b["Proliferation"],
                "nav_ab_apoptosis": ab["Apoptosis"],
                "nav_ab_proliferation": ab["Proliferation"],
            }
            quad_rows.append(row)
            if PLOT and synergistic:
                fig_path = _write_synergy_plot(
                    cell_dir
                    / f"synergy_{_slug(drug_a)}_{_slug(drug_b)}_{stamp}.png",
                    cell_line=cell_line,
                    drug_a=drug_a,
                    drug_b=drug_b,
                    series=series,
                    coverage=int(scored["coverage"]),
                    agreement=float(agr),
                    phase_steps=PHASE_STEPS,
                )
                n_plots += 1
                print(f"  wrote plot: {fig_path}")

    quad_csv = log_dir / f"quadruple_scores_{stamp}.csv"
    fields = [
        "cell_line",
        "model",
        "drug_a",
        "drug_b",
        "coverage",
        "coverage_slots",
        "n_matched_rows",
        "mean_agreement",
        "synergy",
        "synergy_proliferation",
        "synergy_apoptosis",
        "nav_none_apoptosis",
        "nav_none_proliferation",
        "nav_a_apoptosis",
        "nav_a_proliferation",
        "nav_b_apoptosis",
        "nav_b_proliferation",
        "nav_ab_apoptosis",
        "nav_ab_proliferation",
    ]
    with quad_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(quad_rows)
    print(f"\nwrote quadruple CSV: {quad_csv}")
    print(f"synergy plots: {n_plots}")
    print(
        f"score cache: hits={scores.hits}  misses={scores.misses}  "
        f"path={scores.path}"
    )
    print("done.")
    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
