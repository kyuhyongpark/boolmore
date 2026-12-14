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
(time-tagged): console log, comparison CSV, and a 3-panel scatter.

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


def _timed_clamps_to_experiment(
    permanent: Sequence[tuple[str, int]] | None,
    delayed: Sequence[tuple[str, int]] | None,
    *,
    phase_steps: int,
) -> Any:
    """Build a CW experiment: permanent clamps + delayed nodes off then on."""
    import cubewalkers as cw

    lines: list[str] = []
    if permanent:
        for node, value in permanent:
            lines.append(f"{node},0,inf,{int(value)}")
    if delayed:
        for node, value in delayed:
            lines.append(f"{node},0,{int(phase_steps)},0")
            lines.append(f"{node},{int(phase_steps)},inf,{int(value)}")
    if not lines:
        return None
    return cw.Experiment("\n".join(lines))


def simulate_mean_nav_experiment(
    rules: str,
    *,
    n_time_steps: int,
    t_window: int,
    n_walkers: int,
    experiment: Any = None,
    threads_per_block: tuple[int, int] = DEFAULT_THREADS_PER_BLOCK,
    model_name: str | None = None,
    maskfunction: Callable[..., Any] | None = None,
    set_update_prob: float = 0.5,
) -> tuple[dict[str, float], dict[str, float]]:
    """Like ``simulate_mean_nav``, but accepts a pre-built CW experiment."""
    import cubewalkers as cw
    import cupy as cp

    if t_window > n_time_steps or t_window < 1:
        raise ValueError(f"T_WINDOW={t_window} must be in [1, T={n_time_steps}]")
    if maskfunction is None:
        maskfunction = cw.update_schemes.asynchronous_set

    model_kwargs: dict = {
        "n_time_steps": n_time_steps,
        "n_walkers": n_walkers,
    }
    if model_name is not None:
        model_kwargs["model_name"] = model_name

    t0 = perf_counter()
    model = cw.Model(rules, experiment=experiment, **model_kwargs)
    cp.cuda.Device().synchronize()
    t_setup = perf_counter() - t0

    t0 = perf_counter()
    model.simulate_ensemble(
        T_window=t_window,
        averages_only=True,
        maskfunction=maskfunction,
        threads_per_block=threads_per_block,
        set_update_prob=set_update_prob,
    )
    cp.cuda.Device().synchronize()
    t_simulate = perf_counter() - t0

    t0 = perf_counter()
    traj = model.trajectories  # (T_window, N)
    means = cp.asnumpy(traj.mean(axis=0)).astype(np.float64, copy=False)
    nav = {name: float(means[i]) for i, name in enumerate(model.varnames)}
    del traj, model
    cp.get_default_memory_pool().free_all_blocks()
    cp.cuda.Device().synchronize()
    t_reduce = perf_counter() - t0

    timings = {
        "t_setup": float(t_setup),
        "t_simulate": float(t_simulate),
        "t_reduce": float(t_reduce),
        "t_total": float(t_setup + t_simulate + t_reduce),
    }
    return nav, timings


def _simulate_clamped(
    rules_safe: str,
    name_map: Mapping[str, str],
    clamps: Sequence[tuple[str, int]],
    *,
    n_nodes: int,
    n_walkers: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    next_name: Callable[[str], str],
) -> dict[str, float]:
    t_steps, t_window = _horizon(n_nodes)
    nav_safe, _ = simulate_mean_nav(
        rules_safe,
        n_time_steps=t_steps,
        t_window=t_window,
        n_walkers=n_walkers,
        clamps=remap_clamps(clamps, name_map),
        threads_per_block=threads_per_block,
        model_name=next_name("cw1"),
        maskfunction=maskfunction,
        set_update_prob=set_update_prob,
    )
    return remap_nav_names(nav_safe, name_map)


def _simulate_delayed_drugs(
    rules_safe: str,
    name_map: Mapping[str, str],
    permanent: Sequence[tuple[str, int]],
    delayed: Sequence[tuple[str, int]],
    *,
    n_nodes: int,
    n_walkers: int,
    threads_per_block: tuple[int, int],
    maskfunction,
    set_update_prob: float,
    next_name: Callable[[str], str],
) -> dict[str, float]:
    phase_t, t_window = _horizon(n_nodes)
    permanent_safe = remap_clamps(permanent, name_map) or []
    delayed_safe = remap_clamps(delayed, name_map) or []
    experiment = _timed_clamps_to_experiment(
        permanent_safe, delayed_safe, phase_steps=phase_t
    )
    nav_safe, _ = simulate_mean_nav_experiment(
        rules_safe,
        n_time_steps=2 * phase_t,
        t_window=t_window,
        n_walkers=n_walkers,
        experiment=experiment,
        threads_per_block=threads_per_block,
        model_name=next_name("cw3"),
        maskfunction=maskfunction,
        set_update_prob=set_update_prob,
    )
    return remap_nav_names(nav_safe, name_map)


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
) -> dict[Assignment, NAVPrediction]:
    """Method 1: permanently clamp all fixes, simulate full network."""
    node_list = list(primes)
    n_nodes = len(node_list)
    cache: dict[Assignment, NAVPrediction] = {}
    for exp in experiments:
        fixes = exp.fixes
        if fixes in cache:
            continue
        clamps = [(n, int(v)) for n, v in fixes if n in primes]
        nav = _simulate_clamped(
            rules_safe,
            name_map,
            clamps,
            n_nodes=n_nodes,
            n_walkers=n_walkers,
            threads_per_block=threads_per_block,
            maskfunction=maskfunction,
            set_update_prob=set_update_prob,
            next_name=next_name,
        )
        cache[fixes] = NAVPrediction(
            fixes=fixes, average_values=_fill_nav(node_list, nav)
        )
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
) -> dict[Assignment, NAVPrediction]:
    """Method 3: delay drug clamps; reuse cw1 when no drugs.

    Scorer keys by ``fixes``, so each unique assignment gets one NAV. Drug
    nodes are the union of ``Drug treatment`` entries across experiments that
    share the same ``fixes``.
    """
    node_list = list(primes)
    n_nodes = len(node_list)

    ids_by_fixes: dict[Assignment, list[int]] = {}
    for exp in experiments:
        ids_by_fixes.setdefault(exp.fixes, []).append(exp.id)

    out: dict[Assignment, NAVPrediction] = {}
    for fixes, exp_ids in ids_by_fixes.items():
        drugs = _drugs_for_fixes(fixes, exp_ids, drug_by_id, primes)
        if not drugs:
            pred = cw1_cache.get(fixes)
            if pred is None:
                clamps = [(n, int(v)) for n, v in fixes if n in primes]
                nav = _simulate_clamped(
                    rules_safe,
                    name_map,
                    clamps,
                    n_nodes=n_nodes,
                    n_walkers=n_walkers,
                    threads_per_block=threads_per_block,
                    maskfunction=maskfunction,
                    set_update_prob=set_update_prob,
                    next_name=next_name,
                )
                pred = NAVPrediction(
                    fixes=fixes, average_values=_fill_nav(node_list, nav)
                )
            out[fixes] = pred
            continue

        drug_nodes = {n for n, _ in drugs}
        permanent = [
            (n, int(v)) for n, v in fixes if n not in drug_nodes and n in primes
        ]
        nav = _simulate_delayed_drugs(
            rules_safe,
            name_map,
            permanent,
            drugs,
            n_nodes=n_nodes,
            n_walkers=n_walkers,
            threads_per_block=threads_per_block,
            maskfunction=maskfunction,
            set_update_prob=set_update_prob,
            next_name=next_name,
        )
        out[fixes] = NAVPrediction(
            fixes=fixes, average_values=_fill_nav(node_list, nav)
        )
    return out


def _score_predictions(evaluator, predictions: dict[Assignment, NAVPrediction]) -> tuple[float, float]:
    item_scores = evaluator.score_fn(evaluator.experiments, predictions)
    return get_model_score(item_scores)


# ---------------------------------------------------------------------------
# Plotting / I/O
# ---------------------------------------------------------------------------


def _write_scatter(path: Path, rows: Sequence[dict], run_name: str) -> Path:
    panels = [
        ("pct_cw1", "cw1 (clamped)"),
        ("pct_cw2", "cw2 (LDOI+Primer-B)"),
        ("pct_ldoi", "LDOI"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), squeeze=False)
    y = [float(r["pct_cw3"]) for r in rows]
    for ax, (x_key, label) in zip(axes[0], panels):
        x = [float(r[x_key]) for r in rows]
        ax.scatter(x, y, s=36, c="#1f4e79", zorder=3, edgecolors="#333333", linewidths=0.4)
        lims = [0.0, 100.0]
        ax.plot(lims, lims, color="0.6", lw=1, ls="--", zorder=2)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"{label} pct")
        ax.set_ylabel("cw3 (delayed-drug) pct")
        ax.set_title(f"cw3 vs {label}")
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
        )
        max1, score1 = _score_predictions(evaluator, pred1)
        t_cw1 = perf_counter() - t0
        print(
            f"  cw1:  score: {round(score1, 2)} / {max1} "
            f"({_pct(score1, max1):.1f}%)  ({t_cw1:.2f}s)"
        )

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
        max2, score2 = _score_predictions(evaluator, pred2)
        t_cw2 = perf_counter() - t0
        print(
            f"  cw2:  score: {round(score2, 2)} / {max2} "
            f"({_pct(score2, max2):.1f}%)  ({t_cw2:.2f}s)"
        )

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
        )
        max3, score3 = _score_predictions(evaluator, pred3)
        t_cw3 = perf_counter() - t0
        print(
            f"  cw3:  score: {round(score3, 2)} / {max3} "
            f"({_pct(score3, max3):.1f}%)  ({t_cw3:.2f}s)"
        )

        pct1 = _pct(score1, max1)
        pct2 = _pct(score2, max2)
        pct3 = _pct(score3, max3)
        pct_ldoi = _pct(ldoi_result.score, ldoi_result.max_score)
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
