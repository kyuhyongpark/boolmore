#!/usr/bin/env python3
"""Best cell-line models, delayed combo trajectories, synergy labels.

For a batch:

1. Read cached partial NAV scores and keep the best model for each cell line.
2. Load delayed trajectories for untreated, each of 18 drugs, and every
   drug pair in full media. Also load the studied experimental combo
   cultures so predictions can be checked in the same culture. Drugs are
   delayed until ``PHASE_STEPS``. Trajectories come from the shared
   ``traj_cache``. ``CACHE_ONLY`` (default on) skips missing files instead
   of simulating.
3. For every loaded quadruple untreated / A / B / A+B, average the last
   ``NAV_STEPS`` of Apoptosis and Proliferation, score coverage against
   matching training rows, and classify each phenotype as synergy /
   no synergy / undetermined. Combo better / same / worse uses
   ``SYNERGY_THRESHOLD``. Real labels use the same ranking rules as
   ``analyze_drug_combo_synergy.py``. A pair is synergy when either
   phenotype is synergy.
4. Write information-matched and strict-complete confusion matrices of
   merged pair labels, with prediction True/False as rows. The
   information-matched matrix hides model comparisons the experiment did
   not resolve. The strict matrix keeps only experiments that know all
   three combo comparisons. The evaluation figure shows the
   information-matched matrix, with a right-hand column for pairs the
   experiment cannot classify, using the model's full prediction. Plot
   trajectories for pairs the model calls synergistic on either phenotype.

Writes under
``analysis/models/logs/combo_synergy/<batch_run_id>/``:
console log, best-model CSV, per-quadruple CSV, per-pair CSV,
confusion-matrix CSV, evaluation PNG, and synergy PNGs under each
``<cell_line>/``. Partial
scores use ``analysis/models/logs/score_cache/<batch_run_id>/``.
Trajectories use ``analysis/models/logs/traj_cache/<batch_run_id>/``.
The pair CSV and confusion-matrix CSV keep every label and count needed
to remake the evaluation figure.

Edit the knobs below, then::

    python boolmore/analysis/models/combo_synergy.py

Smoke two MCF7 pairs with full walker / step counts::

    CELL_LINE_FILTER=MCF7 \\
    PAIR_FILTER=Everolimus+Fulvestrant,Everolimus+Trametinib \\
    python boolmore/analysis/models/combo_synergy.py

Allow simulation of cache misses::

    CACHE_ONLY=0 python boolmore/analysis/models/combo_synergy.py

Force re-simulation (requires ``CACHE_ONLY=0``)::

    CACHE_ONLY=0 OVERWRITE_TRAJ=1 python boolmore/analysis/models/combo_synergy.py

Remake only the evaluation figure from a previous run's CSVs::

    PLOT_EVAL_ONLY=1 python boolmore/analysis/models/combo_synergy.py

    python boolmore/analysis/models/combo_synergy.py --plot-eval-only

    python boolmore/analysis/models/combo_synergy.py --plot-eval-only \\
        --eval-stamp 20261223T182138Z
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
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
# Ignored while CACHE_ONLY is on.
OVERWRITE_TRAJ = os.environ.get("OVERWRITE_TRAJ") == "1"
# True / OVERWRITE_SCORES=1: ignore shared score_cache and re-score.
OVERWRITE_SCORES = os.environ.get("OVERWRITE_SCORES") == "1"
# Default on. CACHE_ONLY=0 allows simulation of cache misses.
CACHE_ONLY = os.environ.get("CACHE_ONLY", "1") != "0"
# True / PLOT_EVAL_ONLY=1 / --plot-eval-only: remake the evaluation PNG
# from pair_scores_*.csv or confusion_matrix_*.csv and skip scoring.
PLOT_EVAL_ONLY = os.environ.get("PLOT_EVAL_ONLY") == "1"
# Optional stamp of the CSV run to remake, e.g. 20261223T182138Z.
# Empty / EVAL_STAMP= uses the latest pair_scores or confusion_matrix CSV.
EVAL_STAMP = os.environ.get("EVAL_STAMP") or None

GROUP_COLUMN = "Cell line"
CULTURE_COLUMN = "Culture"
CULTURE_NOTES_COLUMN = "Culture notes"
CULTURE_SIGNALS_COLUMN = "Culture Signals"
PROFILE_COLUMN = "Cell line characteristic profile"
DRUG_COLUMN = "Drug treatment/intervention"
FULL_MEDIA_CULTURE = "2D culture"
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
# Combo vs untreated / A / B: a NAV gap below this counts as same.
SYNERGY_THRESHOLD = 0.1
N_WALKERS = 2048
THREADS_PER_BLOCK: tuple[int, int] = (16, 16)
UPDATE_SCHEME = "asynchronous_set"
SET_UPDATE_PROB = 0.5
# ------------------------------------------------

_SCRIPT_NAME = "combo_synergy"
_SEED_DIR_RE = re.compile(r"^seed_(\d+)$")
_DRUG_SET = frozenset(DRUGS)
_PROLIF_RE = re.compile(r"^Proliferation(?:_\d+)?$")
CLASS_LABELS: tuple[str, ...] = ("synergy", "no synergy", "undetermined")
CONFUSION_LABELS: tuple[str, ...] = ("synergy", "no synergy")
PRED_TRUE_FALSE: tuple[str, ...] = ("True", "False")
REAL_TRUE_FALSE: tuple[str, ...] = ("True", "False")
UNKNOWN_REAL_LABEL = "unknown"
QUAD_ROLES: tuple[str, ...] = ("none", "A", "B", "AB")
OTHER_ROLES: tuple[str, ...] = ("none", "A", "B")
CultureContext = tuple[str, str, str]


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


def _parse_cli(argv: Sequence[str]) -> tuple[str, bool, str | None]:
    """Return ``(run_dir, plot_eval_only, eval_stamp)``."""
    plot_eval_only = PLOT_EVAL_ONLY
    eval_stamp = EVAL_STAMP
    rest: list[str] = []
    args = list(argv)
    while args:
        token = args.pop(0)
        if token in {"--plot-eval-only", "--remake-eval"}:
            plot_eval_only = True
            continue
        if token == "--eval-stamp":
            if not args:
                raise SystemExit("--eval-stamp needs a timestamp such as 20261223T182138Z")
            eval_stamp = args.pop(0)
            continue
        if token.startswith("--eval-stamp="):
            eval_stamp = token.split("=", 1)[1]
            continue
        if token.startswith("-"):
            raise SystemExit(f"unknown flag {token}")
        rest.append(token)
    run_dir = rest[0] if rest else RUN_DIR
    if eval_stamp is not None:
        eval_stamp = eval_stamp.strip() or None
    return run_dir, plot_eval_only, eval_stamp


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
    *,
    media: str = "full",
) -> str:
    payload = {
        "permanent": [(n, int(v)) for n, v in permanent],
        "delayed": [(n, int(v)) for n, v in delayed],
        "media": media,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def _condition_key(drugs: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(drugs))


def _condition_label(drugs: Sequence[str]) -> str:
    key = _condition_key(drugs)
    return "none" if not key else "+".join(key)


def _is_full_media_context(context: CultureContext) -> bool:
    culture, notes, _cell_line = context
    return culture == FULL_MEDIA_CULTURE and notes == FULL_MEDIA_NOTES


def _full_media_context(cell_line: str) -> CultureContext:
    return (FULL_MEDIA_CULTURE, FULL_MEDIA_NOTES, cell_line)


def _media_tag(culture: str, notes: str) -> str:
    if culture == FULL_MEDIA_CULTURE and notes == FULL_MEDIA_NOTES:
        return "full"
    notes_part = notes if notes else "none"
    return f"{_slug(culture)}_{_slug(notes_part)}"


def _fmt_context(context: CultureContext) -> str:
    culture, notes, cell_line = context
    return f"{cell_line} | {culture} | {notes or '-'}"


def _traj_tag(cell_line: str, drugs: Sequence[str], *, media: str = "full") -> str:
    label = "nodrug" if not drugs else "_".join(_condition_key(drugs))
    return f"{_slug(cell_line)}_{_slug(media)}_{_slug(label)}"


def _kernel_tag(cell_line: str, drugs: Sequence[str], *, media: str = "full") -> str:
    label = "nodrug" if not drugs else "_".join(_condition_key(drugs))
    return f"{_kernel_slug(cell_line)}_{_kernel_slug(media)}_{_kernel_slug(label)}"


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
    *,
    culture_signals: str = FULL_MEDIA_SIGNALS,
) -> list[tuple[str, int]]:
    if cell_line not in profiles:
        raise SystemExit(f"missing {PROFILE_COLUMN} for {cell_line!r}")
    merged = _merge_clamps(
        _parse_assignment(culture_signals),
        _parse_assignment(profiles[cell_line]),
    )
    return [(n, v) for n, v in merged if n in primes]


def _culture_signals_by_context(data_path: Path) -> dict[CultureContext, str]:
    signals_by_ctx: dict[CultureContext, str] = {}
    with data_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cell_line = str(row.get(GROUP_COLUMN, "") or "").strip()
            culture = str(row.get(CULTURE_COLUMN, "") or "").strip()
            notes = str(row.get(CULTURE_NOTES_COLUMN, "") or "").strip()
            signals = str(row.get(CULTURE_SIGNALS_COLUMN, "") or "").strip()
            if not cell_line or not culture:
                continue
            key = (culture, notes, cell_line)
            prev = signals_by_ctx.get(key)
            if prev is None:
                signals_by_ctx[key] = signals
            elif prev != signals:
                raise SystemExit(
                    f"inconsistent {CULTURE_SIGNALS_COLUMN} for {_fmt_context(key)}"
                )
    return signals_by_ctx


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
    media: str = "full",
    culture_label: str = "",
) -> tuple[np.ndarray, list[str], Path, Any | None] | None:
    """Load or simulate one delayed trajectory. ``None`` if cache-only miss."""
    delayed = [(name, 1) for name in _condition_key(drugs)]
    missing = [name for name, _ in delayed if name not in primes]
    if missing:
        raise SystemExit(
            f"drug nodes missing from model {model_stem}: {missing}"
        )
    tag = _traj_tag(cell_line, drugs, media=media)
    fingerprint = _clamps_fingerprint(permanent, delayed, media=media)
    model_digest = traj_cache.file_sha256(model_path)
    npz_path, csv_path = _traj_cache_paths(cache_dir, model_stem, tag)
    drug_label = _condition_label(drugs)
    where = culture_label or media
    use_cache = CACHE_ONLY or not OVERWRITE_TRAJ
    if use_cache:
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
                    f"  traj cache hit [{cell_line} {where} {drug_label}]: "
                    f"{npz_path.name}  shape={traj.shape}"
                )
                return traj, varnames, npz_path, cw_model
            print(f"  traj cache meta mismatch, ignoring {npz_path.name}")
        if CACHE_ONLY:
            print(
                f"  traj cache miss [{cell_line} {where} {drug_label}]: "
                f"{npz_path.name}"
            )
            return None
    elif npz_path.is_file():
        print(f"  OVERWRITE_TRAJ: re-simulating [{cell_line} {where}] {drug_label}")

    if maskfunction is None or next_name is None:
        raise SystemExit("simulation requested but CubeWalkers is not initialized")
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


def _row_matches_culture(
    row: Mapping[str, str],
    *,
    culture: str,
    notes: str,
    signals: str,
) -> bool:
    row_culture = str(row.get(CULTURE_COLUMN, "") or "").strip()
    row_notes = str(row.get(CULTURE_NOTES_COLUMN, "") or "").strip()
    row_signals = str(row.get(CULTURE_SIGNALS_COLUMN, "") or "").strip()
    return row_culture == culture and row_notes == notes and row_signals == signals


def _experiment_match(
    exp,
    row: Mapping[str, str],
    *,
    cell_line: str,
    culture: str,
    notes: str,
    signals: str,
) -> tuple[frozenset[str], str] | None:
    if str(row.get(GROUP_COLUMN, "") or "") != cell_line:
        return None
    if not _row_matches_culture(row, culture=culture, notes=notes, signals=signals):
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
    culture: str = FULL_MEDIA_CULTURE,
    notes: str = FULL_MEDIA_NOTES,
    signals: str = FULL_MEDIA_SIGNALS,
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
        hit = _experiment_match(
            exp,
            row,
            cell_line=cell_line,
            culture=culture,
            notes=notes,
            signals=signals,
        )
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
        other_hit = _experiment_match(
            other,
            other_row,
            cell_line=cell_line,
            culture=culture,
            notes=notes,
            signals=signals,
        )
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


def _phenotype_of(observed: str) -> str | None:
    if observed == "Apoptosis" or re.fullmatch(r"Apoptosis_\d+", observed):
        return "Apoptosis"
    if observed == "Proliferation" or _PROLIF_RE.fullmatch(observed):
        return "Proliferation"
    return None


def _exp_context(exp, row: Mapping[str, str] | None = None) -> CultureContext:
    meta = getattr(exp, "metadata", {}) or {}
    culture = str(meta.get(CULTURE_COLUMN, "") or "").strip()
    notes = str(meta.get(CULTURE_NOTES_COLUMN, "") or "").strip()
    cell_line = str(meta.get(GROUP_COLUMN, "") or "").strip()
    if row is not None:
        culture = culture or str(row.get(CULTURE_COLUMN, "") or "").strip()
        notes = notes or str(row.get(CULTURE_NOTES_COLUMN, "") or "").strip()
        cell_line = cell_line or str(row.get(GROUP_COLUMN, "") or "").strip()
    return (culture, notes, cell_line)


def _exact_drugs(intervention: Sequence[tuple[str, int]]) -> tuple[str, ...] | None:
    if not intervention:
        return tuple()
    mapping = dict(intervention)
    if any(node not in _DRUG_SET or int(value) != 1 for node, value in mapping.items()):
        return None
    return tuple(sorted(mapping))


def _numeric_outcome(outcome) -> float | None:
    if isinstance(outcome, bool):
        return None
    if isinstance(outcome, (int, float)):
        return float(outcome)
    return None


def _unique_numeric(values: Sequence[float]) -> float | None | str:
    if not values:
        return None
    uniq = {float(v) for v in values}
    if len(uniq) == 1:
        return next(iter(uniq))
    return "conflict"


def _role_intervention(pair: tuple[str, str], role: str) -> tuple[tuple[str, int], ...]:
    a, b = pair
    if role == "none":
        return ()
    if role == "A":
        return ((a, 1),)
    if role == "B":
        return ((b, 1),)
    if role == "AB":
        return tuple(sorted(((a, 1), (b, 1))))
    raise ValueError(role)


def _higher_is_better(phenotype: str) -> bool:
    return phenotype == "Apoptosis"


def _add_better(better: set[tuple[str, str]], winner: str, loser: str) -> None:
    if winner != loser:
        better.add((winner, loser))


def _pair_conflicted(
    better: set[tuple[str, str]],
    same: set[frozenset[str]],
    left: str,
    right: str,
) -> bool:
    ordered = (left, right) in better or (right, left) in better
    both_ways = (left, right) in better and (right, left) in better
    equal = frozenset((left, right)) in same
    return both_ways or (equal and ordered)


def _close_relations(
    better: set[tuple[str, str]],
    same: set[frozenset[str]],
) -> None:
    changed = True
    while changed:
        changed = False
        usable_better = [
            (winner, loser)
            for winner, loser in better
            if not _pair_conflicted(better, same, winner, loser)
        ]
        usable_same = [
            pair
            for pair in same
            if len(pair) == 2 and not _pair_conflicted(better, same, *tuple(pair))
        ]
        for winner, loser in usable_better:
            for winner2, loser2 in usable_better:
                if loser == winner2 and winner != loser2:
                    edge = (winner, loser2)
                    if edge not in better:
                        better.add(edge)
                        changed = True
        for pair in usable_same:
            x, y = tuple(pair)
            for winner, loser in usable_better:
                candidates = []
                if winner == x:
                    candidates.append((y, loser))
                if winner == y:
                    candidates.append((x, loser))
                if loser == x:
                    candidates.append((winner, y))
                if loser == y:
                    candidates.append((winner, x))
                for edge in candidates:
                    if edge[0] != edge[1] and edge not in better:
                        better.add(edge)
                        changed = True
            for other in usable_same:
                if pair & other:
                    union = pair | other
                    items = list(union)
                    for i, j in combinations(range(len(items)), 2):
                        fs = frozenset((items[i], items[j]))
                        if fs not in same:
                            same.add(fs)
                            changed = True


def _relation_of_combo(better, same, other: str) -> str:
    flags = []
    if ("AB", other) in better:
        flags.append("better")
    if (other, "AB") in better:
        flags.append("worse")
    if frozenset(("AB", other)) in same:
        flags.append("same")
    if not flags:
        return "unknown"
    if len(flags) == 1:
        return flags[0]
    return "conflict:" + "+".join(flags)


def _classify_quad(combo_vs: Mapping[str, str]) -> str:
    known_block = False
    known_better = False
    for rel in combo_vs.values():
        parts = rel.split(":", 1)[-1].split("+") if rel.startswith("conflict:") else [rel]
        if "same" in parts or "worse" in parts:
            known_block = True
        if "better" in parts:
            known_better = True
    if known_block:
        return "no synergy"
    if known_better:
        return "synergy"
    return "undetermined"


@dataclass
class _ExpQuad:
    context: CultureContext
    pair: tuple[str, str]
    phenotype: str
    combo_vs: dict[str, str]
    classification: str
    conflict: bool
    conflict_notes: list[str] = field(default_factory=list)


def _rank_experimental_quads(
    experiments: Sequence[Any],
    rows_by_id: Mapping[int, Mapping[str, str]],
) -> dict[tuple[CultureContext, tuple[str, str], str], _ExpQuad]:
    """Classify experimental combo quadruples with the scoring-script rules."""
    by_id = {int(exp.id): exp for exp in experiments}
    entity_exps: dict[tuple, list] = defaultdict(list)
    quad_keys: set[tuple[CultureContext, tuple[str, str], str]] = set()
    for exp in experiments:
        phenotype = _phenotype_of(str(exp.observed))
        if phenotype is None:
            continue
        row = rows_by_id.get(int(exp.id))
        context = _exp_context(exp, row)
        entity_exps[(context, tuple(exp.intervention), phenotype)].append(exp)
        drugs = _exact_drugs(exp.intervention)
        if drugs is not None and len(drugs) == 2:
            quad_keys.add((context, drugs, phenotype))

    ranked: dict[tuple[CultureContext, tuple[str, str], str], _ExpQuad] = {}
    for context, pair, phenotype in sorted(quad_keys):
        members: dict[str, list] = {}
        for role in QUAD_ROLES:
            key = (context, _role_intervention(pair, role), phenotype)
            members[role] = list(entity_exps.get(key, []))

        id_to_role: dict[int, str] = {}
        for role, exps in members.items():
            for exp in exps:
                id_to_role[int(exp.id)] = role

        better: set[tuple[str, str]] = set()
        same: set[frozenset[str]] = set()
        conflict_notes: list[str] = []
        higher_better = _higher_is_better(phenotype)

        seen_pairs: set[frozenset[int]] = set()
        for role, exps in members.items():
            for exp in exps:
                outcome = exp.outcome
                if isinstance(outcome, str):
                    try:
                        outcome = parse_outcome(outcome)
                    except ValueError:
                        continue
                if not isinstance(outcome, ComparativeOutcome):
                    continue
                other = by_id.get(int(outcome.other_id))
                if other is None or int(other.id) not in id_to_role:
                    continue
                id_key = frozenset((int(exp.id), int(other.id)))
                if id_key in seen_pairs:
                    continue
                seen_pairs.add(id_key)
                this_role = id_to_role[int(exp.id)]
                other_role = id_to_role[int(other.id)]
                if this_role == other_role:
                    continue
                rel = outcome.relation
                if rel == "same":
                    same.add(frozenset((this_role, other_role)))
                    continue
                this_higher = rel == "higher"
                if this_higher == higher_better:
                    _add_better(better, this_role, other_role)
                else:
                    _add_better(better, other_role, this_role)

        role_value: dict[str, float] = {}
        for role, exps in members.items():
            nums = [
                v
                for v in (_numeric_outcome(exp.outcome) for exp in exps)
                if v is not None
            ]
            summary = _unique_numeric(nums)
            if summary == "conflict":
                conflict_notes.append(f"{role} has conflicting absolute values {nums}")
            elif isinstance(summary, float):
                role_value[role] = summary
        for left, right in combinations(QUAD_ROLES, 2):
            if left not in role_value or right not in role_value:
                continue
            lv, rv = role_value[left], role_value[right]
            if lv == rv:
                same.add(frozenset((left, right)))
            else:
                left_higher = lv > rv
                if left_higher == higher_better:
                    _add_better(better, left, right)
                else:
                    _add_better(better, right, left)

        _close_relations(better, same)
        for left, right in combinations(QUAD_ROLES, 2):
            flags = []
            if (left, right) in better:
                flags.append(f"{left}>{right}")
            if (right, left) in better:
                flags.append(f"{right}>{left}")
            if frozenset((left, right)) in same:
                flags.append(f"{left}={right}")
            if len(flags) > 1:
                conflict_notes.append(f"{left} vs {right}: {', '.join(flags)}")

        combo_vs = {role: _relation_of_combo(better, same, role) for role in OTHER_ROLES}
        classification = _classify_quad(combo_vs)
        ranked[(context, pair, phenotype)] = _ExpQuad(
            context=context,
            pair=pair,
            phenotype=phenotype,
            combo_vs=combo_vs,
            classification=classification,
            conflict=bool(conflict_notes)
            or any(rel.startswith("conflict:") for rel in combo_vs.values()),
            conflict_notes=conflict_notes,
        )
    return ranked


def _combo_vs_partner(
    phenotype: str,
    combo: float,
    partner: float,
    *,
    threshold: float = SYNERGY_THRESHOLD,
) -> str:
    if phenotype == "Apoptosis":
        delta = float(combo) - float(partner)
    else:
        delta = float(partner) - float(combo)
    gap = float(threshold)
    if delta >= gap:
        return "better"
    if delta <= -gap:
        return "worse"
    return "same"


def _classify_model_phenotype(
    navs: Mapping[tuple[str, ...], Mapping[str, float]],
    drug_a: str,
    drug_b: str,
    phenotype: str,
    *,
    threshold: float = SYNERGY_THRESHOLD,
) -> tuple[str, dict[str, str]]:
    none = float(navs[()][phenotype])
    a = float(navs[(drug_a,)][phenotype])
    b = float(navs[(drug_b,)][phenotype])
    ab = float(navs[_condition_key((drug_a, drug_b))][phenotype])
    combo_vs = {
        "none": _combo_vs_partner(phenotype, ab, none, threshold=threshold),
        "A": _combo_vs_partner(phenotype, ab, a, threshold=threshold),
        "B": _combo_vs_partner(phenotype, ab, b, threshold=threshold),
    }
    return _classify_quad(combo_vs), combo_vs


def _real_label_for_eval(
    ranked: Mapping[tuple[CultureContext, tuple[str, str], str], _ExpQuad],
    context: CultureContext,
    pair: tuple[str, str],
    phenotype: str,
) -> str:
    item = ranked.get((context, pair, phenotype))
    if item is None:
        return "unstudied"
    return item.classification


def _relation_is_known(rel: str) -> bool:
    return bool(rel) and rel != "unknown"


def _combo_relations_complete(combo_vs: Mapping[str, str]) -> bool:
    return all(_relation_is_known(str(combo_vs.get(role, ""))) for role in OTHER_ROLES)


def _mask_combo_vs(
    pred_vs: Mapping[str, str],
    real_vs: Mapping[str, str],
) -> dict[str, str]:
    """Keep model relations only where the experiment resolved that comparison."""
    masked: dict[str, str] = {}
    for role in OTHER_ROLES:
        if _relation_is_known(str(real_vs.get(role, ""))):
            masked[role] = str(pred_vs[role])
        else:
            masked[role] = "unknown"
    return masked


def _merge_phenotype_classes(labels: Sequence[str]) -> str:
    """Pair label: synergy if either phenotype is synergy."""
    normalized = []
    for label in labels:
        if label in {"", "unstudied", "undetermined"}:
            normalized.append("undetermined")
        else:
            normalized.append(label)
    if "synergy" in normalized:
        return "synergy"
    if "no synergy" in normalized:
        return "no synergy"
    return "undetermined"


def _class_to_true_false(label: str) -> str:
    if label == "synergy":
        return "True"
    if label == "no synergy":
        return "False"
    return label


def _pair_key(row: Mapping[str, Any]) -> tuple[str, str, str, str, str]:
    return (
        str(row["cell_line"]),
        str(row["culture"]),
        str(row["culture_notes"]),
        str(row["drug_a"]),
        str(row["drug_b"]),
    )


def _pair_rows_from_quads(quad_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collapse phenotype rows to one pair row; synergy if either phenotype is."""
    grouped: dict[tuple[str, str, str, str, str], dict[str, Mapping[str, Any]]] = {}
    order: list[tuple[str, str, str, str, str]] = []
    for row in quad_rows:
        key = _pair_key(row)
        if key not in grouped:
            grouped[key] = {}
            order.append(key)
        grouped[key][str(row["phenotype"])] = row

    pair_rows: list[dict[str, Any]] = []
    for key in order:
        by_pheno = grouped[key]
        sample = next(iter(by_pheno.values()))
        real_labels = []
        pred_labels = []
        matched_labels = []
        studied_complete = []
        out: dict[str, Any] = {
            "cell_line": sample["cell_line"],
            "culture": sample["culture"],
            "culture_notes": sample["culture_notes"],
            "model": sample["model"],
            "drug_a": sample["drug_a"],
            "drug_b": sample["drug_b"],
        }
        for phenotype in PHENOTYPES:
            item = by_pheno.get(phenotype)
            suffix = phenotype.lower()
            if item is None:
                real_class = "unstudied"
                pred_class = "undetermined"
                matched_class = "undetermined"
                complete = False
                studied = False
            else:
                real_class = str(item["real_class"])
                pred_class = str(item["pred_class"])
                real_vs = {
                    role: str(item.get(f"real_vs_{role}", "") or "")
                    for role in OTHER_ROLES
                }
                pred_vs = {
                    role: str(item[f"pred_vs_{role}"]) for role in OTHER_ROLES
                }
                matched_class = _classify_quad(_mask_combo_vs(pred_vs, real_vs))
                studied = real_class not in {"", "unstudied"}
                complete = studied and _combo_relations_complete(real_vs)
            real_labels.append(real_class)
            pred_labels.append(pred_class)
            matched_labels.append(matched_class)
            if studied:
                studied_complete.append(complete)
            out[f"real_{suffix}"] = real_class
            out[f"pred_{suffix}"] = pred_class
            out[f"matched_{suffix}"] = matched_class
        out["real_class"] = _merge_phenotype_classes(real_labels)
        out["pred_class"] = _merge_phenotype_classes(pred_labels)
        out["matched_class"] = _merge_phenotype_classes(matched_labels)
        out["strict_complete"] = bool(studied_complete) and all(studied_complete)
        pair_rows.append(out)
    return pair_rows


def _quad_navs_complete(
    navs: Mapping[tuple[str, ...], Mapping[str, float]],
    drug_a: str,
    drug_b: str,
) -> bool:
    needed = ((), (drug_a,), (drug_b,), _condition_key((drug_a, drug_b)))
    return all(key in navs for key in needed)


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
    culture_label: str = "",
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
    culture_bit = f"  {culture_label}" if culture_label else ""
    fig.suptitle(
        f"{cell_line}{culture_bit}  {drug_a} + {drug_b}    "
        f"coverage {coverage}/10    agreement {agr}",
        fontsize=11,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _confusion_counts(
    rows: Sequence[Mapping[str, Any]],
    *,
    pred_key: str,
    strict_only: bool = False,
) -> dict[tuple[str, str], int]:
    """Counts keyed by ``(pred, real)`` so prediction is the row axis."""
    counts = {
        (pred, real): 0 for pred in CONFUSION_LABELS for real in CONFUSION_LABELS
    }
    for row in rows:
        if strict_only and not bool(row["strict_complete"]):
            continue
        real = str(row["real_class"])
        pred = str(row[pred_key])
        if real in CONFUSION_LABELS and pred in CONFUSION_LABELS:
            counts[(pred, real)] += 1
    return counts


def _unknown_real_counts(
    rows: Sequence[Mapping[str, Any]],
    *,
    pred_key: str,
    strict_only: bool = False,
) -> dict[str, int]:
    counts = {pred: 0 for pred in CONFUSION_LABELS}
    for row in rows:
        if strict_only and not bool(row["strict_complete"]):
            continue
        real = str(row["real_class"])
        pred = str(row[pred_key])
        if real in CONFUSION_LABELS:
            continue
        if pred not in CONFUSION_LABELS:
            continue
        counts[pred] += 1
    return counts


def _annotate_heatmap(
    ax,
    matrix: np.ndarray,
    *,
    vmax: float,
) -> None:
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix[i, j])
            color = "white" if vmax and value > 0.6 * vmax else "black"
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color=color,
                fontsize=16,
            )


def _ratio(num: int, den: int) -> str:
    if den <= 0:
        return "n/a"
    return f"{num / den:.3f}"


def _synergy_precision_recall(
    counts: Mapping[tuple[str, str], int],
) -> tuple[str, str]:
    """Precision and recall with synergy as the positive class."""
    tp = int(counts[("synergy", "synergy")])
    fp = int(counts[("synergy", "no synergy")])
    fn = int(counts[("no synergy", "synergy")])
    return _ratio(tp, tp + fp), _ratio(tp, tp + fn)


def _match_eval_cell_sizes(fig, ax_cm, ax_unlab) -> None:
    """Make every heatmap cell the same square size."""
    fig.canvas.draw()
    pos_cm = ax_cm.get_position()
    fig_w, fig_h = fig.get_size_inches()
    # Keep the left matrix square in display inches, then size the
    # unknown column to one of those cells.
    side = min(pos_cm.width * fig_w, pos_cm.height * fig_h, 2.3)
    cm_w = side / fig_w
    cm_h = side / fig_h
    cell_w = cm_w / 2.0
    gap = 0.045
    group_w = cm_w + gap + cell_w
    group_x = 0.5 - group_w / 2.0
    cm_x = group_x
    cm_y = pos_cm.y0 + (pos_cm.height - cm_h) / 2.0
    ax_cm.set_position([cm_x, cm_y, cm_w, cm_h])
    ax_unlab.set_position([cm_x + cm_w + gap, cm_y, cell_w, cm_h])
    ax_cm.set_aspect("auto")
    ax_unlab.set_aspect("auto")


def _draw_eval_panels(
    ax_cm,
    ax_unlab,
    *,
    counts: Mapping[tuple[str, str], int],
    unknown_counts: Mapping[str, int],
) -> None:
    matrix = np.array(
        [
            [counts[(pred, real)] for real in CONFUSION_LABELS]
            for pred in CONFUSION_LABELS
        ],
        dtype=float,
    )
    unknown = np.array(
        [[unknown_counts[pred]] for pred in CONFUSION_LABELS],
        dtype=float,
    )
    vmax = float(matrix.max()) if matrix.size else 0.0
    ax_cm.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax or 1.0, aspect="auto")
    ax_cm.set_xticks(range(len(REAL_TRUE_FALSE)), REAL_TRUE_FALSE)
    ax_cm.set_yticks(range(len(PRED_TRUE_FALSE)), PRED_TRUE_FALSE)
    ax_cm.xaxis.tick_top()
    ax_cm.xaxis.set_label_position("top")
    ax_cm.tick_params(pad=2)
    ax_cm.set_xlabel("real", labelpad=4)
    ax_cm.set_ylabel("predicted", labelpad=4)
    _annotate_heatmap(ax_cm, matrix, vmax=vmax)

    unknown_vmax = float(unknown.max()) if unknown.size else 0.0
    ax_unlab.imshow(
        unknown, cmap="Blues", vmin=0, vmax=unknown_vmax or 1.0, aspect="auto"
    )
    ax_unlab.set_xticks([0], [UNKNOWN_REAL_LABEL])
    ax_unlab.set_yticks(range(len(PRED_TRUE_FALSE)), PRED_TRUE_FALSE)
    ax_unlab.xaxis.tick_top()
    ax_unlab.xaxis.set_label_position("top")
    ax_unlab.yaxis.tick_right()
    ax_unlab.yaxis.set_label_position("right")
    ax_unlab.tick_params(pad=2)
    ax_unlab.set_xlabel("real", labelpad=4)
    ax_unlab.set_ylabel("predicted", labelpad=4)
    _annotate_heatmap(ax_unlab, unknown, vmax=unknown_vmax)


def _eval_plot_payload(
    pair_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[tuple[str, str], int], dict[str, int]]:
    return (
        _confusion_counts(pair_rows, pred_key="matched_class", strict_only=False),
        _unknown_real_counts(pair_rows, pred_key="pred_class", strict_only=False),
    )


def _write_eval_plot(
    path: Path,
    pair_rows: Sequence[Mapping[str, Any]],
) -> Path:
    return _write_eval_plot_from_payload(path, _eval_plot_payload(pair_rows))


def _write_eval_plot_from_payload(
    path: Path,
    payload: tuple[Mapping[tuple[str, str], int], Mapping[str, int]],
) -> Path:
    counts, unknown_counts = payload
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(5.8, 3.7),
        gridspec_kw={"width_ratios": [2.0, 1.0]},
    )
    _draw_eval_panels(
        axes[0],
        axes[1],
        counts=counts,
        unknown_counts=unknown_counts,
    )
    fig.tight_layout(rect=(0.02, 0.08, 0.98, 0.90))
    _match_eval_cell_sizes(fig, axes[0], axes[1])
    title_y = min(0.98, axes[0].get_position().y1 + 0.175)
    fig.suptitle("Predicted vs experimental combo synergy", fontsize=12, y=title_y)
    precision, recall = _synergy_precision_recall(counts)
    fig.text(
        0.5,
        0.03,
        "True = synergy, False = no synergy    "
        f"precision {precision}    recall {recall}",
        ha="center",
        va="bottom",
        fontsize=10,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return path


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _csv_stamp(path: Path, prefix: str) -> str | None:
    name = path.name
    if not name.startswith(prefix) or not name.endswith(".csv"):
        return None
    stamp = name[len(prefix) : -len(".csv")]
    return stamp or None


def _latest_csv(log_dir: Path, prefix: str) -> Path | None:
    matches = sorted(log_dir.glob(f"{prefix}*.csv"))
    return matches[-1] if matches else None


def _resolve_eval_csv(log_dir: Path, stamp: str | None) -> tuple[Path, str, str]:
    """Return ``(csv_path, stamp, kind)`` for remaking the evaluation figure."""
    if stamp:
        pair_path = log_dir / f"pair_scores_{stamp}.csv"
        confusion_path = log_dir / f"confusion_matrix_{stamp}.csv"
        if pair_path.is_file():
            return pair_path, stamp, "pair"
        if confusion_path.is_file():
            return confusion_path, stamp, "confusion"
        raise SystemExit(
            f"no pair_scores_{stamp}.csv or confusion_matrix_{stamp}.csv in {log_dir}"
        )
    pair_path = _latest_csv(log_dir, "pair_scores_")
    if pair_path is not None:
        found = _csv_stamp(pair_path, "pair_scores_")
        if found:
            return pair_path, found, "pair"
    confusion_path = _latest_csv(log_dir, "confusion_matrix_")
    if confusion_path is not None:
        found = _csv_stamp(confusion_path, "confusion_matrix_")
        if found:
            return confusion_path, found, "confusion"
    raise SystemExit(
        f"no pair_scores_*.csv or confusion_matrix_*.csv in {log_dir}"
    )


def _load_pair_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    needed = {"real_class", "pred_class", "matched_class", "strict_complete"}
    if not rows:
        raise SystemExit(f"empty pair CSV: {path}")
    missing = needed - set(rows[0])
    if missing:
        raise SystemExit(f"{path} missing columns: {sorted(missing)}")
    loaded: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["strict_complete"] = _as_bool(row["strict_complete"])
        loaded.append(item)
    return loaded


def _load_eval_payload_from_confusion(
    path: Path,
) -> tuple[dict[tuple[str, str], int], dict[str, int]]:
    counts = {
        (pred, real): 0 for pred in CONFUSION_LABELS for real in CONFUSION_LABELS
    }
    unknown_counts = {pred: 0 for pred in CONFUSION_LABELS}
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"empty confusion CSV: {path}")
    needed = {"scheme", "pred_class", "real_class", "count"}
    missing = needed - set(rows[0])
    if missing:
        raise SystemExit(f"{path} missing columns: {sorted(missing)}")
    for row in rows:
        if str(row["scheme"]) != "information_matched":
            continue
        pred = str(row["pred_class"])
        real = str(row["real_class"])
        count = int(row["count"])
        if pred not in CONFUSION_LABELS:
            continue
        if real == "unknown":
            unknown_counts[pred] = count
        elif real in CONFUSION_LABELS:
            counts[(pred, real)] = count
    return counts, unknown_counts


def _remake_eval_plot(log_dir: Path, stamp: str | None) -> Path:
    csv_path, source_stamp, kind = _resolve_eval_csv(log_dir, stamp)
    print(f"PLOT_EVAL_ONLY: reading {csv_path}")
    if kind == "pair":
        pair_rows = _load_pair_rows(csv_path)
        payload = _eval_plot_payload(pair_rows)
        print(f"pair rows: {len(pair_rows)}")
    else:
        payload = _load_eval_payload_from_confusion(csv_path)
    eval_path = log_dir / f"synergy_eval_{source_stamp}.png"
    _write_eval_plot_from_payload(eval_path, payload)
    print(f"wrote evaluation plot: {eval_path}")
    return eval_path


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
    run_dir_arg, plot_eval_only, eval_stamp = _parse_cli(sys.argv[1:])
    run_dir = _resolve_run_dir(run_dir_arg)
    config_path = run_dir / "config.json"
    data_path = run_dir / "data.csv"
    if not plot_eval_only:
        for path, label in ((config_path, "config"), (data_path, "data")):
            if not path.is_file():
                raise SystemExit(f"missing {label}: {path}")

    log_dir = (
        Path(__file__).resolve().parent / "logs" / _SCRIPT_NAME / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    traj_cache_dir = traj_cache.cache_dir_for_batch(run_dir.name)
    if not plot_eval_only:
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
    print(f"PLOT_EVAL_ONLY: {plot_eval_only}")
    print(f"EVAL_STAMP: {eval_stamp}")
    if plot_eval_only:
        _remake_eval_plot(log_dir, eval_stamp)
        print("done.")
        log_file.close()
        sys.stdout = sys.__stdout__
        return
    print(f"OVERWRITE_TRAJ: {OVERWRITE_TRAJ}")
    print(f"OVERWRITE_SCORES: {OVERWRITE_SCORES}")
    print(f"CACHE_ONLY: {CACHE_ONLY}")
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
    print(
        f"full media: culture={FULL_MEDIA_CULTURE!r}  "
        f"notes={FULL_MEDIA_NOTES!r}  signals={FULL_MEDIA_SIGNALS}"
    )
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
    culture_signals = _culture_signals_by_context(data_path)
    real_quads = _rank_experimental_quads(evaluator.experiments, rows_by_id)
    print(f"experimental combo quadruples: {len(real_quads)}")
    real_counts = Counter(item.classification for item in real_quads.values())
    for label in CLASS_LABELS:
        print(f"  real {label}: {real_counts[label]}")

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

    maskfunction = None
    next_name = None
    if CACHE_ONLY:
        print("\nCACHE_ONLY: skipping CubeWalkers / CUDA setup")
    else:
        print("\nchecking CubeWalkers / CUDA …")
        cw, _cp = require_cubewalkers()
        try:
            maskfunction = getattr(cw.update_schemes, UPDATE_SCHEME)
        except AttributeError as exc:
            raise SystemExit(f"unknown UPDATE_SCHEME={UPDATE_SCHEME!r}") from exc
        next_name = make_model_namer()
        print("CubeWalkers OK")

    extra_pairs_by_line: dict[str, dict[CultureContext, set[tuple[str, str]]]] = {
        cell_line: defaultdict(set) for cell_line in cell_lines
    }
    for (context, pair, _phenotype), _item in real_quads.items():
        cell_line = context[2]
        if cell_line not in extra_pairs_by_line:
            continue
        if _is_full_media_context(context):
            continue
        if PAIR_FILTER is not None and pair not in PAIR_FILTER:
            continue
        extra_pairs_by_line[cell_line][context].add(pair)

    quad_rows: list[dict] = []
    n_plots = 0
    n_cache_miss = 0
    n_model_undetermined = 0

    def _load_culture_navs(
        *,
        model_path: Path,
        cell_line: str,
        primes: Mapping[str, Any],
        rules_safe: str,
        name_map: Mapping[str, str],
        context: CultureContext,
        culture_pairs: Sequence[tuple[str, str]],
        cw_model: Any | None,
        node_names: Sequence[str],
    ) -> tuple[
        dict[tuple[str, ...], dict[str, np.ndarray]],
        dict[tuple[str, ...], dict[str, float]],
        Any | None,
        int,
    ]:
        culture, notes, _ = context
        media = _media_tag(culture, notes)
        signals = culture_signals.get(context)
        if signals is None:
            if _is_full_media_context(context):
                signals = FULL_MEDIA_SIGNALS
            else:
                raise SystemExit(
                    f"missing {CULTURE_SIGNALS_COLUMN} for {_fmt_context(context)}"
                )
        permanent = _permanent_clamps(
            cell_line, profiles, primes, culture_signals=signals
        )
        print(f"culture: {_fmt_context(context)}")
        print(f"permanent clamps: {permanent}")
        needed = _needed_conditions(culture_pairs)
        print(f"conditions to load/simulate: {len(needed)}")
        series: dict[tuple[str, ...], dict[str, np.ndarray]] = {}
        navs: dict[tuple[str, ...], dict[str, float]] = {}
        misses = 0
        for drugs in needed:
            loaded = _ensure_condition_traj(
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
                media=media,
                culture_label=_fmt_context(context),
            )
            if loaded is None:
                misses += 1
                continue
            traj, varnames, traj_path, cw_model = loaded
            print(f"  source [{_condition_label(drugs)}]: {traj_path.name}")
            series[drugs] = _phenotype_series(traj, varnames, node_names)
            navs[drugs] = _nav_from_traj(
                traj, varnames, node_names, nav_steps=NAV_STEPS
            )
            print(
                f"  NAV last {NAV_STEPS}: "
                f"Apoptosis={navs[drugs]['Apoptosis']:.4f}  "
                f"Proliferation={navs[drugs]['Proliferation']:.4f}"
            )
        return series, navs, cw_model, misses

    def _eval_pairs(
        *,
        cell_line: str,
        model_stem: str,
        context: CultureContext,
        culture_pairs: Sequence[tuple[str, str]],
        series: Mapping[tuple[str, ...], Mapping[str, np.ndarray]],
        navs: Mapping[tuple[str, ...], Mapping[str, float]],
        node_names: Sequence[str],
        cell_dir: Path,
        signals: str,
    ) -> None:
        nonlocal n_plots, n_model_undetermined
        culture, notes, _ = context
        media = _media_tag(culture, notes)
        for drug_a, drug_b in culture_pairs:
            if not _quad_navs_complete(navs, drug_a, drug_b):
                print(
                    f"\nquadruple {drug_a}+{drug_b} [{_fmt_context(context)}]: "
                    "skipped, incomplete trajectory cache"
                )
                continue
            scored = _score_quadruple(
                cell_line=cell_line,
                drug_a=drug_a,
                drug_b=drug_b,
                navs=navs,
                experiments=evaluator.experiments,
                rows_by_id=rows_by_id,
                node_names=node_names,
                culture=culture,
                notes=notes,
                signals=signals,
            )
            none = navs[()]
            a = navs[(drug_a,)]
            b = navs[(drug_b,)]
            ab = navs[_condition_key((drug_a, drug_b))]
            agr = scored["mean_agreement"]
            pred_by_pheno: dict[str, str] = {}
            combo_by_pheno: dict[str, dict[str, str]] = {}
            for phenotype in PHENOTYPES:
                pred, combo_vs = _classify_model_phenotype(
                    navs, drug_a, drug_b, phenotype
                )
                pred_by_pheno[phenotype] = pred
                combo_by_pheno[phenotype] = combo_vs
                if pred == "undetermined":
                    n_model_undetermined += 1
            synergistic = any(
                pred_by_pheno[phenotype] == "synergy" for phenotype in PHENOTYPES
            )
            print(
                f"\nquadruple {drug_a}+{drug_b} [{_fmt_context(context)}]: "
                f"coverage={scored['coverage']}/10  "
                f"agreement={agr if not math.isnan(agr) else 'n/a'}  "
                f"matched_rows={scored['n_matched_rows']}  "
                f"synergy={synergistic} "
                f"(Apoptosis={pred_by_pheno['Apoptosis']}, "
                f"Proliferation={pred_by_pheno['Proliferation']})"
            )
            print(f"  slots: {scored['coverage_slots']}")
            for phenotype in PHENOTYPES:
                real_class = _real_label_for_eval(
                    real_quads, context, (drug_a, drug_b), phenotype
                )
                combo_vs = combo_by_pheno[phenotype]
                real_item = real_quads.get((context, (drug_a, drug_b), phenotype))
                real_vs = {
                    role: (
                        "" if real_item is None else real_item.combo_vs[role]
                    )
                    for role in OTHER_ROLES
                }
                matched_vs = _mask_combo_vs(combo_vs, real_vs)
                matched_class = _classify_quad(matched_vs)
                quad_rows.append(
                    {
                        "cell_line": cell_line,
                        "culture": culture,
                        "culture_notes": notes or "-",
                        "model": model_stem,
                        "drug_a": drug_a,
                        "drug_b": drug_b,
                        "phenotype": phenotype,
                        "coverage": scored["coverage"],
                        "coverage_slots": ";".join(scored["coverage_slots"]),
                        "n_matched_rows": scored["n_matched_rows"],
                        "mean_agreement": agr,
                        "pred_class": pred_by_pheno[phenotype],
                        "matched_class": matched_class,
                        "real_class": real_class,
                        "pred_vs_none": combo_vs["none"],
                        "pred_vs_A": combo_vs["A"],
                        "pred_vs_B": combo_vs["B"],
                        "matched_vs_none": matched_vs["none"],
                        "matched_vs_A": matched_vs["A"],
                        "matched_vs_B": matched_vs["B"],
                        "real_vs_none": real_vs["none"],
                        "real_vs_A": real_vs["A"],
                        "real_vs_B": real_vs["B"],
                        "nav_none_apoptosis": none["Apoptosis"],
                        "nav_none_proliferation": none["Proliferation"],
                        "nav_a_apoptosis": a["Apoptosis"],
                        "nav_a_proliferation": a["Proliferation"],
                        "nav_b_apoptosis": b["Apoptosis"],
                        "nav_b_proliferation": b["Proliferation"],
                        "nav_ab_apoptosis": ab["Apoptosis"],
                        "nav_ab_proliferation": ab["Proliferation"],
                    }
                )
            if PLOT and synergistic:
                fig_path = _write_synergy_plot(
                    cell_dir
                    / (
                        f"synergy_{_slug(media)}_{_slug(drug_a)}_"
                        f"{_slug(drug_b)}_{stamp}.png"
                    ),
                    cell_line=cell_line,
                    drug_a=drug_a,
                    drug_b=drug_b,
                    series=series,
                    coverage=int(scored["coverage"]),
                    agreement=float(agr),
                    phase_steps=PHASE_STEPS,
                    culture_label=_fmt_context(context),
                )
                n_plots += 1
                print(f"  wrote plot: {fig_path}")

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
        node_names = list(primes)
        cw_model = None

        full_context = _full_media_context(cell_line)
        full_signals = culture_signals.get(full_context, FULL_MEDIA_SIGNALS)
        series, navs, cw_model, misses = _load_culture_navs(
            model_path=model_path,
            cell_line=cell_line,
            primes=primes,
            rules_safe=rules_safe,
            name_map=name_map,
            context=full_context,
            culture_pairs=pairs,
            cw_model=cw_model,
            node_names=node_names,
        )
        n_cache_miss += misses
        _eval_pairs(
            cell_line=cell_line,
            model_stem=model_path.stem,
            context=full_context,
            culture_pairs=pairs,
            series=series,
            navs=navs,
            node_names=node_names,
            cell_dir=cell_dir,
            signals=full_signals,
        )

        for context, pair_set in sorted(extra_pairs_by_line[cell_line].items()):
            culture_pairs = sorted(pair_set)
            extra_signals = culture_signals[context]
            extra_series, extra_navs, cw_model, misses = _load_culture_navs(
                model_path=model_path,
                cell_line=cell_line,
                primes=primes,
                rules_safe=rules_safe,
                name_map=name_map,
                context=context,
                culture_pairs=culture_pairs,
                cw_model=cw_model,
                node_names=node_names,
            )
            n_cache_miss += misses
            _eval_pairs(
                cell_line=cell_line,
                model_stem=model_path.stem,
                context=context,
                culture_pairs=culture_pairs,
                series=extra_series,
                navs=extra_navs,
                node_names=node_names,
                cell_dir=cell_dir,
                signals=extra_signals,
            )

    quad_csv = log_dir / f"quadruple_scores_{stamp}.csv"
    fields = [
        "cell_line",
        "culture",
        "culture_notes",
        "model",
        "drug_a",
        "drug_b",
        "phenotype",
        "coverage",
        "coverage_slots",
        "n_matched_rows",
        "mean_agreement",
        "pred_class",
        "matched_class",
        "real_class",
        "pred_vs_none",
        "pred_vs_A",
        "pred_vs_B",
        "matched_vs_none",
        "matched_vs_A",
        "matched_vs_B",
        "real_vs_none",
        "real_vs_A",
        "real_vs_B",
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

    pair_rows = _pair_rows_from_quads(quad_rows)
    pair_csv = log_dir / f"pair_scores_{stamp}.csv"
    pair_fields = [
        "cell_line",
        "culture",
        "culture_notes",
        "model",
        "drug_a",
        "drug_b",
        "real_apoptosis",
        "real_proliferation",
        "pred_apoptosis",
        "pred_proliferation",
        "matched_apoptosis",
        "matched_proliferation",
        "real_class",
        "pred_class",
        "matched_class",
        "strict_complete",
    ]
    with pair_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pair_fields)
        writer.writeheader()
        writer.writerows(pair_rows)
    print(f"wrote pair CSV: {pair_csv}")

    def _print_eval_block(
        title: str,
        *,
        pred_key: str,
        strict_only: bool,
        unknown_pred_key: str,
    ) -> tuple[dict[tuple[str, str], int], dict[str, int]]:
        counts = _confusion_counts(
            pair_rows, pred_key=pred_key, strict_only=strict_only
        )
        unknown = _unknown_real_counts(
            pair_rows, pred_key=unknown_pred_key, strict_only=strict_only
        )
        print(f"\n{title} (predicted x real; True = synergy):")
        print("    pred\\real     True    False    unknown")
        for pred in CONFUSION_LABELS:
            print(
                f"    {_class_to_true_false(pred):<12}  "
                f"{counts[(pred, 'synergy')]:>5}  "
                f"{counts[(pred, 'no synergy')]:>7}  "
                f"{unknown[pred]:>9}"
            )
        return counts, unknown

    matched_counts, matched_unknown = _print_eval_block(
        "information-matched confusion matrix",
        pred_key="matched_class",
        strict_only=False,
        unknown_pred_key="pred_class",
    )
    strict_counts, strict_unknown = _print_eval_block(
        "strict complete confusion matrix",
        pred_key="pred_class",
        strict_only=True,
        unknown_pred_key="pred_class",
    )

    confusion_csv = log_dir / f"confusion_matrix_{stamp}.csv"
    with confusion_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["scheme", "pred_class", "real_class", "count"],
        )
        writer.writeheader()
        for scheme, counts, unknown in (
            ("information_matched", matched_counts, matched_unknown),
            ("strict_complete", strict_counts, strict_unknown),
        ):
            for pred in CONFUSION_LABELS:
                for real in CONFUSION_LABELS:
                    writer.writerow(
                        {
                            "scheme": scheme,
                            "pred_class": pred,
                            "real_class": real,
                            "count": counts[(pred, real)],
                        }
                    )
                writer.writerow(
                    {
                        "scheme": scheme,
                        "pred_class": pred,
                        "real_class": "unknown",
                        "count": unknown[pred],
                    }
                )
    print(f"wrote confusion CSV: {confusion_csv}")

    pred_counts = Counter(str(row["pred_class"]) for row in pair_rows)
    matched_pred_counts = Counter(str(row["matched_class"]) for row in pair_rows)
    real_counts = Counter(str(row["real_class"]) for row in pair_rows)
    print("\npair label counts:")
    for label in CLASS_LABELS:
        print(
            f"  {label}: real={real_counts[label]}  "
            f"pred={pred_counts[label]}  matched={matched_pred_counts[label]}"
        )
    n_strict = sum(1 for row in pair_rows if row["strict_complete"])
    print(f"strict complete pairs: {n_strict} / {len(pair_rows)}")
    if n_model_undetermined:
        print(
            f"warning: model undetermined phenotype predictions: {n_model_undetermined} "
            "(expected none with complete NAV quadruples)"
        )
    else:
        print("model undetermined phenotype predictions: 0")
    print(f"trajectory cache misses: {n_cache_miss}")

    if PLOT:
        eval_path = _write_eval_plot(
            log_dir / f"synergy_eval_{stamp}.png",
            pair_rows,
        )
        print(f"wrote evaluation plot: {eval_path}")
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
