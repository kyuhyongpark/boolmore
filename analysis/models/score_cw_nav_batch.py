#!/usr/bin/env python3
"""Re-score a batch run's best models with CubeWalkers NAV vs LDOI.

For each seed's best model in ``summary.csv``, score the whole NAV experiment
set four ways:

1. **cw1** — CubeWalkers with context + intervention permanently clamped
2. **cw2** — LDOI → rewrite ``.bnet`` → Primer-B → CW on the free subnet
   (Arm B from ``dev/benchmarks/compare_percolation_methods.py``)
3. **cw3** — CubeWalkers with delayed drugs (reference): context + non-drug
   interventions clamped; drugs held at 0 for ``T`` steps, then imposed for
   another ``T`` steps; NAV from the final ``T_window``
4. **ldoi** — current LDOI NAV scorer from the batch config

Compares method 3 against 1, 2, and LDOI.

Writes under ``analysis/models/logs/score_cw_nav_batch/<batch_run_id>/``
(time-tagged): console log, comparison CSV, and a 2×3 scatter (whole +
partial pct; cw3 vs cw1 / cw2 / LDOI).

Edit the knobs below, then::

    python boolmore/analysis/models/score_cw_nav_batch.py
"""

from __future__ import annotations

import csv
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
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
from pyboolnet.file_exchange import primes2bnet
from pyboolnet.prime_implicants import find_constants

from boolmore.boolean_functions import assignment_to_dict
from boolmore.evaluation.score import format_score, get_model_score
from boolmore.inference.asp_backend import ensure_asp_backend
from boolmore.inference.ldoi import logical_domain_of_influence
from boolmore.inference.prediction import NAVPrediction
from boolmore.io.bnet_primes import bnet_text_to_primes
from boolmore.io.load import load_model
from boolmore.io.nav import _merge_fixes
from boolmore.io.paths import project_root
from boolmore.run_setup import build_evaluator
from boolmore.types import Assignment

# ``cw_helpers`` lives under ``boolmore/dev/`` (not an installed package).
_DEV = Path(__file__).resolve().parents[2] / "dev"
if str(_DEV) not in sys.path:
    sys.path.insert(0, str(_DEV))
from cw_helpers import (  # noqa: E402
    DEFAULT_THREADS_PER_BLOCK,
    bnet_rules_for_cubewalkers,
    make_model_namer,
    remap_clamps,
    remap_nav_names,
    require_cubewalkers,
    rewrite_bnet_rules_for_cubewalkers,
    simulate_mean_nav,
)

# --- edit these to analyze a different batch ---
RUN_DIR = "case_study/breast_cancer/runs/20261209T213513Z"
MAX_SEEDS: int | None = None  # None = all seeds in summary.csv
SEED_FILTER: set[int] | None = None  # e.g. {0, 4, 6}
PLOT = True
DRUG_COLUMN = "Drug treatment/intervention"

# Simulation knobs. ``None`` → T = 5*N, T_WINDOW = max(N, T//4).
# Longer accuracy-style override: T = 55*N + 6000, T_WINDOW = max(1000, T//4).
N_WALKERS = 2048
N_TIME_STEPS: int | None = None
T_WINDOW: int | None = None
# RTX 5080: maxThreadsPerBlock=1024, so (32, 32) is fine (cubewalkers default).
# Repo DEFAULT_THREADS_PER_BLOCK=(16, 16) was for small GPUs (e.g. MX150).
THREADS_PER_BLOCK: tuple[int, int] = (32, 32)
# Multi-node random updates (``asynchronous_set``); each node updates with
# probability SET_UPDATE_PROB independently each step. Other options:
# ``asynchronous`` (one node/step), ``synchronous`` (all nodes).
UPDATE_SCHEME = "asynchronous_set"
SET_UPDATE_PROB = 0.5

# Optional: ``SMOKE=1`` for a tiny end-to-end check.
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    MAX_SEEDS = 1 if MAX_SEEDS is None else min(MAX_SEEDS, 1)
    N_WALKERS = 64
    N_TIME_STEPS = 80
    T_WINDOW = 16
# ------------------------------------------------

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BOOL_CONST_NAMES = frozenset({"true", "false"})
_SCRIPT_NAME = "score_cw_nav_batch"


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


def _best_model_path(run_dir: Path, seed: int, best_rel: str) -> Path:
    stem = Path(best_rel).stem
    seed_dir = run_dir / f"seed_{seed:03d}"
    pkl = seed_dir / f"{stem}.pkl"
    if pkl.is_file():
        return pkl
    bnet = seed_dir / f"{stem}.bnet"
    if bnet.is_file():
        return bnet
    raise SystemExit(f"best model not found for seed {seed:03d}: {stem}.pkl/.bnet")


def _companion_bnet(model_path: Path) -> Path | None:
    bnet = model_path.with_suffix(".bnet")
    return bnet if bnet.is_file() else None


def _complete_bnet_text(model_path: Path, primes: dict) -> str:
    companion = _companion_bnet(model_path)
    if companion is not None:
        return companion.read_text(encoding="utf-8")
    return primes2bnet(primes, fname_bnet=None, minimize=False, header=True)


def _horizon(n_nodes: int) -> tuple[int, int]:
    """Return ``(T, T_WINDOW)`` for a network of size ``n_nodes``."""
    if n_nodes < 1:
        raise ValueError("n_nodes must be >= 1")
    if N_TIME_STEPS is not None:
        t = int(N_TIME_STEPS)
    else:
        t = 5 * n_nodes
    if T_WINDOW is not None:
        tw = int(T_WINDOW)
    else:
        tw = max(n_nodes, t // 4)
    if tw > t or tw < 1:
        raise ValueError(f"T_WINDOW={tw} must be in [1, T={t}]")
    return t, tw


def _load_drug_assignments(data_path: Path, drug_column: str) -> dict[int, Assignment]:
    """Map experiment id → assignment from the drug-treatment column only."""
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


# ---------------------------------------------------------------------------
# Bnet rewrite helpers (Arm B; mirror compare_percolation_methods)
# ---------------------------------------------------------------------------


def _parse_bnet_rules(text: str) -> dict[str, str]:
    rules: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lower = "".join(line.lower().split())
        if lower == "targets,factors" or lower.startswith("targets,factors"):
            continue
        if "," not in line:
            raise ValueError(f"invalid bnet line (no comma): {raw!r}")
        name, expr = line.split(",", 1)
        name = name.strip()
        expr = expr.strip()
        if not name:
            raise ValueError(f"invalid bnet line (empty target): {raw!r}")
        rules[name] = expr
    return rules


def _substitute_fixed_in_expr(expr: str, fixed: dict[str, int]) -> str:
    def _repl(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.lower() in _BOOL_CONST_NAMES:
            return tok
        if tok in fixed:
            return str(int(fixed[tok]))
        return tok

    return _IDENT_RE.sub(_repl, expr)


def _bnet_text_from_rules(rules: dict[str, str]) -> str:
    lines = ["targets, factors"]
    for name in sorted(rules):
        lines.append(f"{name}, {rules[name]}")
    return "\n".join(lines) + "\n"


def _strip_constant_primes(primes: dict) -> tuple[dict, dict[str, int]]:
    consts = {n: int(v) for n, v in find_constants(primes).items()}
    if not consts:
        return primes, {}
    free = {n: p for n, p in primes.items() if n not in consts}
    return free, consts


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


def arm_b_ldoi_primer(
    primes: dict,
    seed: dict[str, int],
    complete_bnet_text: str,
) -> tuple[dict, dict[str, int]]:
    """LDOI → rewrite bnet → Primer-B → strip residual constants."""
    fixed = dict(logical_domain_of_influence(primes, seed))
    rules = _parse_bnet_rules(complete_bnet_text)
    free_rules: dict[str, str] = {}
    for name, expr in rules.items():
        if name in fixed:
            continue
        free_rules[name] = _substitute_fixed_in_expr(expr, fixed)

    if not free_rules:
        return {}, fixed

    plugged_primes = bnet_text_to_primes(_bnet_text_from_rules(free_rules))
    reduced, extra = _strip_constant_primes(plugged_primes)
    for node, value in extra.items():
        fixed[node] = int(value)
    return reduced, fixed


# ---------------------------------------------------------------------------
# CubeWalkers simulation helpers
# ---------------------------------------------------------------------------


def _timed_clamp_intervals(
    permanent: Sequence[tuple[str, int]] | None,
    delayed: Sequence[tuple[str, int]] | None,
    *,
    phase_steps: int,
) -> list[tuple[str, float, float, int]]:
    """Permanent clamps + delayed nodes off ``[0, phase)`` then on ``[phase, inf]``.

    Endpoints are non-overlapping (inclusive windows meet at ``phase_steps`` would
    be rejected by cubewalkers).
    """
    import math

    intervals: list[tuple[str, float, float, int]] = []
    if permanent:
        for node, value in permanent:
            intervals.append((node, 0.0, math.inf, int(value)))
    if delayed:
        phase = int(phase_steps)
        for node, value in delayed:
            if phase > 0:
                intervals.append((node, 0.0, float(phase - 1), 0))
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

def _fill_nav(node_list: Sequence[str], values: Mapping[str, float]) -> dict[str, float | None]:
    return {node: float(values[node]) if node in values else 0.5 for node in node_list}


# ---------------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------------


def predict_cw1(
    primes: dict,
    experiments: Sequence[Any],
    *,
    rules_safe: str,
    name_map: Mapping[str, str],
    n_walkers: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    next_name: Callable[[str], str],
    shared_model: Any | None = None,
) -> dict[Assignment, NAVPrediction]:
    """Method 1: permanently clamp all fixes, simulate full network.

    Reuses one CubeWalkers ``Model`` and runtime ``clamps=`` so NVRTC runs once.
    """
    import cupy as cp

    node_list = list(primes)
    n_nodes = len(node_list)
    t_steps, t_window = _horizon(n_nodes)
    model = shared_model
    if model is None:
        model = _make_shared_model(
            rules_safe,
            n_time_steps=t_steps,
            n_walkers=n_walkers,
            model_name=next_name("cw_shared"),
        )
    cache: dict[Assignment, NAVPrediction] = {}
    for exp in experiments:
        fixes = exp.fixes
        if fixes in cache:
            continue
        clamps = remap_clamps(
            [(n, int(v)) for n, v in fixes if n in primes], name_map
        )
        nav_safe = _simulate_on_model(
            model,
            n_time_steps=t_steps,
            t_window=t_window,
            threads_per_block=threads_per_block,
            maskfunction=maskfunction,
            set_update_prob=set_update_prob,
            clamps=clamps,
        )
        nav = remap_nav_names(nav_safe, name_map)
        cache[fixes] = NAVPrediction(
            fixes=fixes, average_values=_fill_nav(node_list, nav)
        )
    cp.get_default_memory_pool().free_all_blocks()
    return cache


def predict_cw2(
    primes: dict,
    experiments: Sequence[Any],
    *,
    complete_bnet_text: str,
    n_walkers: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    next_name: Callable[[str], str],
) -> dict[Assignment, NAVPrediction]:
    """Method 2: LDOI → rewrite → Primer-B → CW on free subnet."""
    node_list = list(primes)
    cache: dict[Assignment, NAVPrediction] = {}
    for exp in experiments:
        fixes = exp.fixes
        if fixes in cache:
            continue
        seed = assignment_to_dict(fixes)
        reduced, fixed = arm_b_ldoi_primer(primes, seed, complete_bnet_text)
        nav: dict[str, float] = {n: float(v) for n, v in fixed.items()}
        if reduced:
            reduced_bnet = primes2bnet(
                reduced, fname_bnet=None, minimize=False, header=True
            )
            raw_rules = _rules_text_for_cubewalkers(reduced_bnet)
            rules_safe, free_map = rewrite_bnet_rules_for_cubewalkers(raw_rules)
            t_steps, t_window = _horizon(len(reduced))
            nav_safe, _ = simulate_mean_nav(
                rules_safe,
                n_time_steps=t_steps,
                t_window=t_window,
                n_walkers=n_walkers,
                clamps=None,
                threads_per_block=threads_per_block,
                model_name=next_name("cw2"),
                maskfunction=maskfunction,
                set_update_prob=set_update_prob,
            )
            nav_free = remap_nav_names(nav_safe, free_map)
            for name, value in nav_free.items():
                nav[name] = float(value)
        cache[fixes] = NAVPrediction(
            fixes=fixes, average_values=_fill_nav(node_list, nav)
        )
    return cache


def _drugs_for_fixes(
    fixes: Assignment,
    exp_ids: Sequence[int],
    drug_by_id: Mapping[int, Assignment],
    primes: Mapping[str, Any],
) -> Assignment:
    """Union of drug-column nodes (in ``fixes`` ∩ model) across experiments."""
    fix_vals = dict(fixes)
    drug_nodes: set[str] = set()
    for exp_id in exp_ids:
        for node, _value in drug_by_id.get(exp_id, ()):
            if node in fix_vals and node in primes:
                drug_nodes.add(node)
    return tuple(sorted((n, int(fix_vals[n])) for n in drug_nodes))


def predict_cw3(
    primes: dict,
    experiments: Sequence[Any],
    *,
    rules_safe: str,
    name_map: Mapping[str, str],
    drug_by_id: Mapping[int, Assignment],
    cw1_cache: Mapping[Assignment, NAVPrediction],
    n_walkers: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    next_name: Callable[[str], str],
    shared_model: Any | None = None,
) -> dict[Assignment, NAVPrediction]:
    """Method 3: delay drug clamps; reuse cw1 when no drugs.

    Scorer keys by ``fixes``, so each unique assignment gets one NAV. Drug
    nodes are the union of ``Drug treatment`` entries across experiments that
    share the same ``fixes``. Uses one shared Model + runtime ``clamp_intervals``.
    """
    import cupy as cp

    node_list = list(primes)
    n_nodes = len(node_list)
    phase_t, t_window = _horizon(n_nodes)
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
    for fixes, exp_ids in ids_by_fixes.items():
        drugs = _drugs_for_fixes(fixes, exp_ids, drug_by_id, primes)
        if not drugs:
            pred = cw1_cache.get(fixes)
            if pred is None:
                clamps = remap_clamps(
                    [(n, int(v)) for n, v in fixes if n in primes], name_map
                )
                nav_safe = _simulate_on_model(
                    model,
                    n_time_steps=phase_t,
                    t_window=t_window,
                    threads_per_block=threads_per_block,
                    maskfunction=maskfunction,
                    set_update_prob=set_update_prob,
                    clamps=clamps,
                )
                nav = remap_nav_names(nav_safe, name_map)
                pred = NAVPrediction(
                    fixes=fixes, average_values=_fill_nav(node_list, nav)
                )
            out[fixes] = pred
            continue

        drug_nodes = {n for n, _ in drugs}
        permanent = [
            (n, int(v)) for n, v in fixes if n not in drug_nodes and n in primes
        ]
        permanent_safe = remap_clamps(permanent, name_map) or []
        delayed_safe = remap_clamps(drugs, name_map) or []
        intervals = _timed_clamp_intervals(
            permanent_safe, delayed_safe, phase_steps=phase_t
        )
        nav_safe = _simulate_on_model(
            model,
            n_time_steps=2 * phase_t,
            t_window=t_window,
            threads_per_block=threads_per_block,
            maskfunction=maskfunction,
            set_update_prob=set_update_prob,
            clamp_intervals=intervals,
        )
        nav = remap_nav_names(nav_safe, name_map)
        out[fixes] = NAVPrediction(
            fixes=fixes, average_values=_fill_nav(node_list, nav)
        )
    cp.get_default_memory_pool().free_all_blocks()
    return out


def _score_predictions(
    evaluator, predictions: dict[Assignment, NAVPrediction]
) -> tuple[float, float, float | None, float | None]:
    """Return ``(max_score, score, partial_max, partial_score)``.

    Partial scores use ``evaluator.partial_evaluator`` when multi-objective is
    configured; otherwise both partial fields are ``None``.
    """
    item_scores = evaluator.score_fn(evaluator.experiments, predictions)
    max_score, score = get_model_score(item_scores)
    partial_max: float | None = None
    partial_score: float | None = None
    partial_ev = getattr(evaluator, "partial_evaluator", None)
    if partial_ev is not None:
        p_items = partial_ev.score_fn(partial_ev.experiments, predictions)
        partial_max, partial_score = get_model_score(p_items)
    return max_score, score, partial_max, partial_score


def _format_method_score(
    score: float,
    max_score: float,
    partial_score: float | None,
    partial_max: float | None,
    *,
    elapsed_s: float,
) -> str:
    """Match ``format_score`` style, with wall time."""
    text = (
        f"score: {round(score, 2)} / {max_score} "
        f"({_pct(score, max_score):.1f}%)"
    )
    if partial_score is not None and partial_max is not None:
        text += (
            f"; partial: {round(partial_score, 2)} / {partial_max} "
            f"({_pct(partial_score, partial_max):.1f}%)"
        )
    text += f"  ({elapsed_s:.2f}s)"
    return text


# ---------------------------------------------------------------------------
# Plotting / I/O
# ---------------------------------------------------------------------------


def _write_scatter(path: Path, rows: Sequence[dict], run_name: str) -> Path:
    """2×3 scatter: whole (top) and partial (bottom) pct, cw3 vs cw1/cw2/LDOI."""
    whole_panels = [
        ("pct_cw1", "cw1 (clamped)"),
        ("pct_cw2", "cw2 (LDOI+Primer-B)"),
        ("pct_ldoi", "LDOI"),
    ]
    partial_panels = [
        ("pct_partial_cw1", "cw1 partial"),
        ("pct_partial_cw2", "cw2 partial"),
        ("pct_partial_ldoi", "LDOI partial"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.4), squeeze=False)
    lims = [0.0, 100.0]

    def _panel(ax, x_key: str, y_key: str, xlabel: str, ylabel: str, title: str) -> None:
        x = [float(r[x_key]) for r in rows]
        y = [float(r[y_key]) for r in rows]
        ax.scatter(
            x, y, s=36, c="#1f4e79", zorder=3, edgecolors="#333333", linewidths=0.4
        )
        ax.plot(lims, lims, color="0.6", lw=1, ls="--", zorder=2)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    for ax, (x_key, label) in zip(axes[0], whole_panels):
        _panel(
            ax,
            x_key,
            "pct_cw3",
            f"{label} pct",
            "cw3 (delayed-drug) pct",
            f"cw3 vs {label}",
        )
    for ax, (x_key, label) in zip(axes[1], partial_panels):
        _panel(
            ax,
            x_key,
            "pct_partial_cw3",
            f"{label} pct",
            "cw3 partial pct",
            f"cw3 vs {label}",
        )
    fig.suptitle(
        f"CW NAV methods — {run_name}  (n_seeds={len(rows)})",
        fontsize=12,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    run_dir = _resolve_run_dir(RUN_DIR)
    config_path = run_dir / "config.json"
    data_path = run_dir / "data.csv"
    summary_path = run_dir / "summary.csv"
    for path, label in (
        (config_path, "config"),
        (data_path, "data"),
        (summary_path, "summary"),
    ):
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
    print(f"config:  {config_path}")
    print(f"data:    {data_path}")
    print(f"log:     {log_path}")
    print(f"SMOKE:   {SMOKE}")
    print(
        f"N_WALKERS={N_WALKERS}  N_TIME_STEPS={N_TIME_STEPS}  T_WINDOW={T_WINDOW}"
    )
    print(
        f"UPDATE_SCHEME={UPDATE_SCHEME}  SET_UPDATE_PROB={SET_UPDATE_PROB}"
    )
    print(f"drug column: {DRUG_COLUMN}")

    print("checking CubeWalkers / CUDA …")
    cw, _cp = require_cubewalkers()
    try:
        maskfunction = getattr(cw.update_schemes, UPDATE_SCHEME)
    except AttributeError as exc:
        raise SystemExit(
            f"unknown UPDATE_SCHEME={UPDATE_SCHEME!r}; "
            f"expected one of asynchronous_set, asynchronous, synchronous"
        ) from exc
    next_name = make_model_namer()
    print("CubeWalkers OK")

    ensure_asp_backend()
    print("building full evaluator …")
    evaluator = build_evaluator(config_path, verbose=True)
    if evaluator.run_type != "NAV":
        raise SystemExit(f"expected NAV run_type, got {evaluator.run_type!r}")

    drug_by_id = _load_drug_assignments(data_path, DRUG_COLUMN)
    n_with_drugs = sum(1 for a in drug_by_id.values() if a)
    print(f"drug assignments: {len(drug_by_id)} rows, {n_with_drugs} non-empty")

    with summary_path.open(newline="", encoding="utf-8") as f:
        summary_rows = list(csv.DictReader(f))
    if SEED_FILTER is not None:
        summary_rows = [r for r in summary_rows if int(r["seed"]) in SEED_FILTER]
    summary_rows.sort(key=lambda r: int(r["seed"]))
    if MAX_SEEDS is not None:
        summary_rows = summary_rows[:MAX_SEEDS]
    if not summary_rows:
        raise SystemExit("no seeds selected from summary.csv")
    print(f"seeds to score: {len(summary_rows)}")

    experiments = evaluator.experiments
    n_unique_fixes = len({exp.fixes for exp in experiments})
    print(f"experiments: {len(experiments)}  unique fixes: {n_unique_fixes}")

    rows: list[dict] = []

    for summary_row in summary_rows:
        seed = int(summary_row["seed"])
        best_rel = str(summary_row["best_model"])
        model_path = _best_model_path(run_dir, seed, best_rel)
        print(f"\n=== seed {seed:03d}  {model_path.name} ===")
        model = load_model(model_path, base=evaluator.base)
        primes = model.primes
        n_nodes = len(primes)
        t_steps, t_window = _horizon(n_nodes)
        print(f"  N={n_nodes}  T={t_steps}  T_window={t_window}  walkers={N_WALKERS}")

        complete_bnet = _complete_bnet_text(model_path, primes)
        companion = _companion_bnet(model_path)
        if companion is not None:
            raw_rules = bnet_rules_for_cubewalkers(companion)
        else:
            raw_rules = _rules_text_for_cubewalkers(complete_bnet)
        rules_safe, name_map = rewrite_bnet_rules_for_cubewalkers(raw_rules)

        # One CW Model for cw1/cw3; runtime clamps avoid per-fix NVRTC.
        shared_cw = _make_shared_model(
            rules_safe,
            n_time_steps=t_steps,
            n_walkers=N_WALKERS,
            model_name=next_name("cw_shared"),
        )

        # --- LDOI (current) ---
        t0 = perf_counter()
        ldoi_result = evaluator.evaluate(model)
        t_ldoi = perf_counter() - t0
        print(f"  ldoi: {format_score(ldoi_result)}  ({t_ldoi:.2f}s)")

        # --- CW1 ---
        t0 = perf_counter()
        pred1 = predict_cw1(
            primes,
            experiments,
            rules_safe=rules_safe,
            name_map=name_map,
            n_walkers=N_WALKERS,
            threads_per_block=THREADS_PER_BLOCK,
            maskfunction=maskfunction,
            set_update_prob=SET_UPDATE_PROB,
            next_name=next_name,
            shared_model=shared_cw,
        )
        max1, score1, pmax1, pscore1 = _score_predictions(evaluator, pred1)
        t_cw1 = perf_counter() - t0
        print(f"  cw1:  {_format_method_score(score1, max1, pscore1, pmax1, elapsed_s=t_cw1)}")

        # --- CW2 ---
        t0 = perf_counter()
        pred2 = predict_cw2(
            primes,
            experiments,
            complete_bnet_text=complete_bnet,
            n_walkers=N_WALKERS,
            threads_per_block=THREADS_PER_BLOCK,
            maskfunction=maskfunction,
            set_update_prob=SET_UPDATE_PROB,
            next_name=next_name,
        )
        max2, score2, pmax2, pscore2 = _score_predictions(evaluator, pred2)
        t_cw2 = perf_counter() - t0
        print(f"  cw2:  {_format_method_score(score2, max2, pscore2, pmax2, elapsed_s=t_cw2)}")

        # --- CW3 (reference) ---
        t0 = perf_counter()
        pred3 = predict_cw3(
            primes,
            experiments,
            rules_safe=rules_safe,
            name_map=name_map,
            drug_by_id=drug_by_id,
            cw1_cache=pred1,
            n_walkers=N_WALKERS,
            threads_per_block=THREADS_PER_BLOCK,
            maskfunction=maskfunction,
            set_update_prob=SET_UPDATE_PROB,
            next_name=next_name,
            shared_model=shared_cw,
        )
        max3, score3, pmax3, pscore3 = _score_predictions(evaluator, pred3)
        t_cw3 = perf_counter() - t0
        print(f"  cw3:  {_format_method_score(score3, max3, pscore3, pmax3, elapsed_s=t_cw3)}")

        pct1 = _pct(score1, max1)
        pct2 = _pct(score2, max2)
        pct3 = _pct(score3, max3)
        pct_ldoi = _pct(ldoi_result.score, ldoi_result.max_score)
        # Partial may be absent if multi_objective is not configured.
        p_ldoi = ldoi_result.partial_score
        pmax_ldoi = ldoi_result.partial_max_score
        pct_p1 = _pct(pscore1, pmax1) if pscore1 is not None and pmax1 else float("nan")
        pct_p2 = _pct(pscore2, pmax2) if pscore2 is not None and pmax2 else float("nan")
        pct_p3 = _pct(pscore3, pmax3) if pscore3 is not None and pmax3 else float("nan")
        pct_p_ldoi = (
            _pct(p_ldoi, pmax_ldoi)
            if p_ldoi is not None and pmax_ldoi
            else float("nan")
        )
        rows.append(
            {
                "seed": seed,
                "model": model_path.stem,
                "n_nodes": n_nodes,
                "n_exps": len(experiments),
                "max_score": max3,
                "score_cw1": score1,
                "score_cw2": score2,
                "score_cw3": score3,
                "score_ldoi": ldoi_result.score,
                "pct_cw1": pct1,
                "pct_cw2": pct2,
                "pct_cw3": pct3,
                "pct_ldoi": pct_ldoi,
                "partial_max": pmax3 if pmax3 is not None else "",
                "partial_cw1": pscore1 if pscore1 is not None else "",
                "partial_cw2": pscore2 if pscore2 is not None else "",
                "partial_cw3": pscore3 if pscore3 is not None else "",
                "partial_ldoi": p_ldoi if p_ldoi is not None else "",
                "pct_partial_cw1": pct_p1,
                "pct_partial_cw2": pct_p2,
                "pct_partial_cw3": pct_p3,
                "pct_partial_ldoi": pct_p_ldoi,
                "d3_1": score3 - score1,
                "d3_2": score3 - score2,
                "d3_ldoi": score3 - ldoi_result.score,
                "elapsed_cw1_s": t_cw1,
                "elapsed_cw2_s": t_cw2,
                "elapsed_cw3_s": t_cw3,
                "elapsed_ldoi_s": t_ldoi,
                "summary_score": float(summary_row["score"]),
                "summary_pct": float(summary_row["pct"]),
            }
        )
        print(
            f"  deltas (cw3 - x):  "
            f"d3_1={score3 - score1:+.3f}  "
            f"d3_2={score3 - score2:+.3f}  "
            f"d3_ldoi={score3 - ldoi_result.score:+.3f}"
        )

    out_csv = log_dir / f"cw_nav_scores_{stamp}.csv"
    fields = [
        "seed",
        "model",
        "n_nodes",
        "n_exps",
        "max_score",
        "score_cw1",
        "score_cw2",
        "score_cw3",
        "score_ldoi",
        "pct_cw1",
        "pct_cw2",
        "pct_cw3",
        "pct_ldoi",
        "partial_max",
        "partial_cw1",
        "partial_cw2",
        "partial_cw3",
        "partial_ldoi",
        "pct_partial_cw1",
        "pct_partial_cw2",
        "pct_partial_cw3",
        "pct_partial_ldoi",
        "d3_1",
        "d3_2",
        "d3_ldoi",
        "elapsed_cw1_s",
        "elapsed_cw2_s",
        "elapsed_cw3_s",
        "elapsed_ldoi_s",
        "summary_score",
        "summary_pct",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote CSV: {out_csv}")

    if PLOT and rows:
        fig_path = _write_scatter(
            log_dir / f"cw_nav_vs_cw3_{stamp}.png",
            rows,
            run_dir.name,
        )
        print(f"wrote scatter: {fig_path}")

    print("done.")
    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
