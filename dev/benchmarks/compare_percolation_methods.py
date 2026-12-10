#!/usr/bin/env python3
"""Compare PyBoolNet percolation vs LDOI → rewrite `.bnet` → Primer-B.

Arms
----
A. ``create_constants`` → ``percolate(remove_constants=True)``
B. ``logical_domain_of_influence`` → plug fixed ``0``/``1`` into complete
   BoolNet text (drop fixed targets) → ``bnet_text_to_primes``; strip any
   residual constant rules with ``find_constants`` (no PyBoolNet percolate)

Networks (default): CAD demo and RA ``243.bnet`` (breast-cancer parsimonious
is omitted — nearly all-AND and not a useful stress case).

Arm A correctness checks run in a child process with a per-network wall-clock
cutoff so a slow ``percolate`` cannot hang the session. Timed Arm A samples
run in-process after a successful check. On Arm A timeout, Arm B is still
timed and correctness is skipped for that seed.

Outputs under ``benchmarks/logs/<utc>/``:
  - Tee log
  - ``per_seed_timings.csv``
  - ``summary.csv``

CLI::

    python compare_percolation_methods.py
    python compare_percolation_methods.py --networks CAD
    python compare_percolation_methods.py --max-seeds 5 --n-repeats 3
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any

from pyboolnet.file_exchange import primes2bnet
from pyboolnet.prime_implicants import (
    create_constants,
    find_constants,
    percolate,
)

from boolmore.boolean_functions import assignment_to_dict
from boolmore.inference.ldoi import logical_domain_of_influence
from boolmore.io.bnet_primes import bnet_text_to_primes, canon_primes
from boolmore.io.load import load_primes
from boolmore.io.nav import import_NAV_exps
from boolmore.types import Assignment

# ``nav_helpers`` lives next to ``benchmarks/`` under ``dev/``.
_DEV = Path(__file__).resolve().parents[1]
if str(_DEV) not in sys.path:
    sys.path.insert(0, str(_DEV))
from nav_helpers import (  # noqa: E402
    decode_source_index,
    sample_source_indices,
    source_nodes_from_primes,
)

REPO = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
LOGS_ROOT = BENCH_DIR / "logs"

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BOOL_CONST_NAMES = frozenset({"true", "false"})

DEFAULT_N_WARMUP = 1
DEFAULT_N_REPEATS = 3
DEFAULT_RA_SEEDS = 8
DEFAULT_RA_SEED_RNG = 0


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class NetworkSpec:
    label: str
    bnet: Path
    data: Path | None
    pyboolnet_timeout_s: float


NETWORKS: dict[str, NetworkSpec] = {
    "CAD": NetworkSpec(
        "CAD",
        REPO / "demo" / "CAD.bnet",
        REPO / "demo" / "CAD_data.csv",
        _env_float("BOOLMORE_BENCH_PERC_TIMEOUT_CAD", 60.0),
    ),
    "RA_243": NetworkSpec(
        "RA_243",
        REPO / "case_study" / "RA" / "243.bnet",
        None,
        _env_float("BOOLMORE_BENCH_PERC_TIMEOUT_RA243", 30.0),
    ),
}


class Tee:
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


# ---------------------------------------------------------------------------
# Bnet rewrite helpers (copied small; do not import the RA investigation module)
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
    """Drop constant update rules; return ``(free_primes, constants)``."""
    consts = {n: int(v) for n, v in find_constants(primes).items()}
    if not consts:
        return primes, {}
    free = {n: p for n, p in primes.items() if n not in consts}
    return free, consts


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


def arm_a_pyboolnet(
    primes: dict, seed: dict[str, int]
) -> tuple[dict, dict[str, int]]:
    """Return ``(reduced_primes, fixed)`` via create_constants + percolate."""
    seeded = create_constants(primes, seed, copy=True)
    percolated = percolate(seeded, copy=True)
    fixed = {n: int(v) for n, v in find_constants(percolated).items()}
    reduced = percolate(seeded, remove_constants=True, copy=True)
    return reduced, fixed


def arm_b_ldoi_primer(
    primes: dict,
    seed: dict[str, int],
    complete_bnet_text: str,
) -> tuple[dict, dict[str, int], dict[str, float]]:
    """Return ``(reduced_primes, fixed, stage_timings_s)``.

    Stages: ``t_ldoi``, ``t_rewrite``, ``t_primer``, ``t_strip``, ``t_total``.
    """
    t_total0 = perf_counter()

    t0 = perf_counter()
    fixed = dict(logical_domain_of_influence(primes, seed))
    t_ldoi = perf_counter() - t0

    t0 = perf_counter()
    rules = _parse_bnet_rules(complete_bnet_text)
    free_rules: dict[str, str] = {}
    for name, expr in rules.items():
        if name in fixed:
            continue
        free_rules[name] = _substitute_fixed_in_expr(expr, fixed)
    plugged_text = _bnet_text_from_rules(free_rules) if free_rules else ""
    t_rewrite = perf_counter() - t0

    t0 = perf_counter()
    if free_rules:
        plugged_primes = bnet_text_to_primes(plugged_text)
    else:
        plugged_primes = {}
    t_primer = perf_counter() - t0

    t0 = perf_counter()
    reduced, extra = _strip_constant_primes(plugged_primes)
    for node, value in extra.items():
        fixed[node] = int(value)
    t_strip = perf_counter() - t0

    stages = {
        "t_ldoi": t_ldoi,
        "t_rewrite": t_rewrite,
        "t_primer": t_primer,
        "t_strip": t_strip,
        "t_total": perf_counter() - t_total0,
    }
    return reduced, fixed, stages


# ---------------------------------------------------------------------------
# Child-process Arm A (timeout)
# ---------------------------------------------------------------------------


def _arm_a_worker(primes: dict, seed: dict[str, int], conn) -> None:
    try:
        reduced, fixed = arm_a_pyboolnet(primes, seed)
        conn.send(("ok", canon_primes(reduced), fixed))
    except Exception as exc:  # noqa: BLE001 — surface any failure to parent
        conn.send(("error", repr(exc)))
    finally:
        conn.close()


def run_arm_a_once(
    primes: dict,
    seed: dict[str, int],
    timeout_s: float,
) -> tuple[float | None, dict | None, dict[str, int] | None, str | None]:
    """Run Arm A with a hard wall-clock cutoff.

    Returns ``(elapsed_s, reduced_or_None, fixed_or_None, status)``.
    ``status`` is ``None`` on success, ``"TIMEOUT"``, or an error string.
    """
    ctx = get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_arm_a_worker,
        args=(primes, seed, child_conn),
    )
    t0 = perf_counter()
    proc.start()
    child_conn.close()
    proc.join(timeout_s)
    elapsed = perf_counter() - t0

    if proc.is_alive():
        proc.terminate()
        proc.join(5.0)
        if proc.is_alive():
            proc.kill()
            proc.join(5.0)
        parent_conn.close()
        return None, None, None, "TIMEOUT"

    if parent_conn.poll():
        msg = parent_conn.recv()
        parent_conn.close()
        if msg[0] == "ok":
            return elapsed, msg[1], msg[2], None
        return None, None, None, str(msg[1])

    parent_conn.close()
    return None, None, None, f"no_result_exitcode={proc.exitcode}"


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def seeds_from_nav_data(
    spec: NetworkSpec,
    primes: dict,
    *,
    max_seeds: int | None,
) -> list[tuple[str, dict[str, int]]]:
    assert spec.data is not None
    experiments = import_NAV_exps(spec.data, node_names=list(primes))
    ids_by_fixes: dict[Assignment, list[int]] = defaultdict(list)
    for exp in experiments:
        ids_by_fixes[exp.fixes].append(exp.id)

    out: list[tuple[str, dict[str, int]]] = []
    for fixes in sorted(ids_by_fixes):
        seed = {n: int(v) for n, v in assignment_to_dict(fixes).items()}
        label = f"fixes_ids={ids_by_fixes[fixes]}"
        out.append((label, seed))
        if max_seeds is not None and len(out) >= max_seeds:
            break
    return out


def seeds_from_source_sample(
    primes: dict,
    *,
    n_seeds: int,
    rng_seed: int,
    max_seeds: int | None,
) -> list[tuple[str, dict[str, int]]]:
    sources = source_nodes_from_primes(primes)
    n = n_seeds if max_seeds is None else min(n_seeds, max_seeds)
    rng = random.Random(rng_seed)
    indices = sample_source_indices(len(sources), n, rng)
    out: list[tuple[str, dict[str, int]]] = []
    for idx in indices:
        seed = decode_source_index(idx, sources, {})
        out.append((f"source_idx={idx}", seed))
    return out


def collect_seeds(
    spec: NetworkSpec,
    primes: dict,
    *,
    max_seeds: int | None,
    ra_n_seeds: int,
    ra_rng_seed: int,
) -> list[tuple[str, dict[str, int]]]:
    if spec.data is not None:
        if not spec.data.is_file():
            raise FileNotFoundError(f"NAV data missing: {spec.data}")
        return seeds_from_nav_data(spec, primes, max_seeds=max_seeds)
    return seeds_from_source_sample(
        primes,
        n_seeds=ra_n_seeds,
        rng_seed=ra_rng_seed,
        max_seeds=max_seeds,
    )


# ---------------------------------------------------------------------------
# Correctness + timing
# ---------------------------------------------------------------------------


def summarize(times: list[float]) -> str:
    if not times:
        return "no samples"
    mean = statistics.mean(times)
    stdev = statistics.stdev(times) if len(times) > 1 else 0.0
    return (
        f"mean={mean:.6f}s  stdev={stdev:.6f}s  "
        f"min={min(times):.6f}s  max={max(times):.6f}s  "
        f"(n={len(times)})"
    )


def _stats(times: list[float]) -> dict[str, float | int]:
    if not times:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "stdev": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "n": len(times),
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "stdev": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min": min(times),
        "max": max(times),
    }


def check_correctness(
    primes: dict,
    seed: dict[str, int],
    complete_bnet_text: str,
    timeout_s: float,
) -> tuple[bool, str, dict | None, dict[str, int] | None]:
    """Return ``(ok, message, reduced_a_or_None, fixed_a_or_None)``."""
    elapsed, reduced_a, fixed_a, status = run_arm_a_once(
        primes, seed, timeout_s
    )
    if status is not None:
        return False, f"arm_a:{status}", None, None
    assert reduced_a is not None and fixed_a is not None

    reduced_b, fixed_b, _stages = arm_b_ldoi_primer(
        primes, seed, complete_bnet_text
    )
    reduced_b_c = canon_primes(reduced_b)

    if fixed_a != fixed_b:
        only_a = sorted(set(fixed_a) - set(fixed_b))
        only_b = sorted(set(fixed_b) - set(fixed_a))
        disagree = sorted(
            n
            for n in set(fixed_a) & set(fixed_b)
            if fixed_a[n] != fixed_b[n]
        )
        return (
            False,
            (
                f"fixed mismatch only_a={only_a[:8]} only_b={only_b[:8]} "
                f"disagree={disagree[:8]} (arm_a {elapsed:.3f}s)"
            ),
            reduced_a,
            fixed_a,
        )

    if set(reduced_a) != set(reduced_b_c):
        only_a = sorted(set(reduced_a) - set(reduced_b_c))
        only_b = sorted(set(reduced_b_c) - set(reduced_a))
        return (
            False,
            (
                f"free-node mismatch only_a={only_a[:8]} "
                f"only_b={only_b[:8]}"
            ),
            reduced_a,
            fixed_a,
        )

    if reduced_a != reduced_b_c:
        diffs = [
            n
            for n in sorted(reduced_a)
            if reduced_a.get(n) != reduced_b_c.get(n)
        ]
        return (
            False,
            f"canon_primes mismatch nodes={diffs[:10]}",
            reduced_a,
            fixed_a,
        )

    return True, "ok", reduced_a, fixed_a


def time_seed(
    primes: dict,
    seed: dict[str, int],
    complete_bnet_text: str,
    *,
    n_warmup: int,
    n_repeats: int,
) -> tuple[list[float], list[float], list[dict[str, float]]]:
    """Time both arms in-process (call only after a timeout-guarded check).

    Returns ``(times_a, times_b_total, stages_b)``.
    """
    for _ in range(n_warmup):
        arm_a_pyboolnet(primes, seed)
        arm_b_ldoi_primer(primes, seed, complete_bnet_text)

    times_a: list[float] = []
    times_b: list[float] = []
    stages_b: list[dict[str, float]] = []
    for _ in range(n_repeats):
        t0 = perf_counter()
        arm_a_pyboolnet(primes, seed)
        times_a.append(perf_counter() - t0)

        _reduced_b, _fixed_b, stages = arm_b_ldoi_primer(
            primes, seed, complete_bnet_text
        )
        times_b.append(stages["t_total"])
        stages_b.append(stages)

    return times_a, times_b, stages_b


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--networks",
        nargs="+",
        choices=sorted(NETWORKS),
        default=sorted(NETWORKS),
        help="Networks to benchmark (default: all)",
    )
    p.add_argument("--n-warmup", type=int, default=DEFAULT_N_WARMUP)
    p.add_argument("--n-repeats", type=int, default=DEFAULT_N_REPEATS)
    p.add_argument(
        "--max-seeds",
        type=int,
        default=None,
        help="Cap seeds per network (default: all unique / RA sample size)",
    )
    p.add_argument(
        "--ra-n-seeds",
        type=int,
        default=DEFAULT_RA_SEEDS,
        help="Number of sampled source assignments for RA_243",
    )
    p.add_argument(
        "--ra-rng-seed",
        type=int,
        default=DEFAULT_RA_SEED_RNG,
        help="RNG seed for RA source sampling",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    utc = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = LOGS_ROOT / utc
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"compare_percolation_methods_{utc}.log"
    log_file = log_path.open("w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"log dir: {out_dir}")
    print(f"log file: {log_path}")
    print(f"started (UTC): {datetime.now(timezone.utc).isoformat()}")
    print(
        f"warmup={args.n_warmup}  repeats={args.n_repeats}  "
        f"max_seeds={args.max_seeds}  networks={args.networks}"
    )
    print()

    per_seed_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for label in args.networks:
        spec = NETWORKS[label]
        print("=" * 72)
        print(f"network: {spec.label}")
        print(f"  bnet: {spec.bnet}")
        print(f"  data: {spec.data}")
        print(f"  pyboolnet timeout: {spec.pyboolnet_timeout_s:.1f}s")

        if not spec.bnet.is_file():
            print("  SKIP: bnet missing")
            print()
            continue

        primes = load_primes(spec.bnet)
        complete_bnet_text = primes2bnet(
            primes, fname_bnet=None, minimize=False, header=True
        )
        seeds = collect_seeds(
            spec,
            primes,
            max_seeds=args.max_seeds,
            ra_n_seeds=args.ra_n_seeds,
            ra_rng_seed=args.ra_rng_seed,
        )
        print(f"  nodes: {len(primes)}")
        print(f"  seeds: {len(seeds)}")
        print()

        n_ok = 0
        n_mismatch = 0
        n_timeout = 0
        all_times_a: list[float] = []
        all_times_b: list[float] = []
        all_stage_sums: dict[str, list[float]] = defaultdict(list)

        for seed_i, (seed_label, seed) in enumerate(seeds):
            print(f"-- seed {seed_i + 1}/{len(seeds)}: {seed_label} --")
            print(f"  |seed|={len(seed)}")

            ok, msg, _reduced_a, fixed_a = check_correctness(
                primes,
                seed,
                complete_bnet_text,
                spec.pyboolnet_timeout_s,
            )
            arm_a_timed_out = msg.endswith("TIMEOUT") or "TIMEOUT" in msg
            if not ok and not arm_a_timed_out:
                if msg.startswith("arm_a:"):
                    n_timeout += 1
                    print(f"  correctness: FAIL Arm A ({msg})")
                else:
                    n_mismatch += 1
                    print(f"  correctness: FAIL ({msg})")
                print("  timing: skipped")
                print()
                continue

            if arm_a_timed_out:
                n_timeout += 1
                # Still time Arm B; equality cannot be checked without Arm A.
                fixed_b_probe = dict(logical_domain_of_influence(primes, seed))
                n_fixed = len(fixed_b_probe)
                print(
                    f"  correctness: Arm A TIMEOUT under "
                    f"{spec.pyboolnet_timeout_s:.1f}s; "
                    f"timing Arm B only (n_ldoi_fixed={n_fixed})"
                )
                times_a = []
                for _ in range(args.n_warmup):
                    arm_b_ldoi_primer(primes, seed, complete_bnet_text)
                times_b = []
                stages_b: list[dict[str, float]] = []
                for _ in range(args.n_repeats):
                    _rb, _fb, stages = arm_b_ldoi_primer(
                        primes, seed, complete_bnet_text
                    )
                    times_b.append(stages["t_total"])
                    stages_b.append(stages)
            else:
                n_ok += 1
                n_fixed = len(fixed_a) if fixed_a is not None else -1
                print(f"  correctness: OK  n_fixed={n_fixed}")
                times_a, times_b, stages_b = time_seed(
                    primes,
                    seed,
                    complete_bnet_text,
                    n_warmup=args.n_warmup,
                    n_repeats=args.n_repeats,
                )

            if times_a:
                print(f"  Arm A (pyboolnet): {summarize(times_a)}")
            else:
                print("  Arm A (pyboolnet): skipped (timeout/unavailable)")
            print(f"  Arm B (ldoi+primer): {summarize(times_b)}")
            if times_a and times_b:
                speedup = statistics.mean(times_a) / statistics.mean(times_b)
                print(f"  speedup A/B mean: {speedup:.2f}x")
            if stages_b:
                mean_stages = {
                    k: statistics.mean(s[k] for s in stages_b)
                    for k in stages_b[0]
                }
                print(
                    "  Arm B stages mean: "
                    + "  ".join(
                        f"{k}={v:.6f}s" for k, v in mean_stages.items()
                    )
                )

            n_reps = max(len(times_a), len(times_b))
            for rep in range(n_reps):
                if rep < len(times_a):
                    per_seed_rows.append(
                        {
                            "network": spec.label,
                            "seed_index": seed_i,
                            "seed_label": seed_label,
                            "n_seed": len(seed),
                            "n_fixed": n_fixed,
                            "n_free": (
                                len(primes) - n_fixed if n_fixed >= 0 else -1
                            ),
                            "repeat": rep,
                            "arm": "A_pyboolnet",
                            "t_total": times_a[rep],
                            "t_ldoi": "",
                            "t_rewrite": "",
                            "t_primer": "",
                            "t_strip": "",
                        }
                    )
                if rep < len(times_b):
                    st = stages_b[rep]
                    per_seed_rows.append(
                        {
                            "network": spec.label,
                            "seed_index": seed_i,
                            "seed_label": seed_label,
                            "n_seed": len(seed),
                            "n_fixed": n_fixed,
                            "n_free": (
                                len(primes) - n_fixed if n_fixed >= 0 else -1
                            ),
                            "repeat": rep,
                            "arm": "B_ldoi_primer",
                            "t_total": times_b[rep],
                            "t_ldoi": st["t_ldoi"],
                            "t_rewrite": st["t_rewrite"],
                            "t_primer": st["t_primer"],
                            "t_strip": st["t_strip"],
                        }
                    )

            all_times_a.extend(times_a)
            all_times_b.extend(times_b)
            for st in stages_b:
                for k, v in st.items():
                    all_stage_sums[k].append(v)
            print()

        print(f"network summary: {spec.label}")
        print(
            f"  seeds ok={n_ok}  mismatch={n_mismatch}  "
            f"timeout/error={n_timeout}"
        )
        print(f"  Arm A pooled: {summarize(all_times_a)}")
        print(f"  Arm B pooled: {summarize(all_times_b)}")
        speedup_mean = (
            statistics.mean(all_times_a) / statistics.mean(all_times_b)
            if all_times_a and all_times_b
            else float("nan")
        )
        if all_times_a and all_times_b:
            print(f"  speedup A/B pooled mean: {speedup_mean:.2f}x")
        print()

        sa = _stats(all_times_a)
        sb = _stats(all_times_b)
        summary_rows.append(
            {
                "network": spec.label,
                "arm": "A_pyboolnet",
                "n_seeds_ok": n_ok,
                "n_mismatches": n_mismatch,
                "n_timeouts": n_timeout,
                "n_samples": sa["n"],
                "mean_s": sa["mean"],
                "median_s": sa["median"],
                "stdev_s": sa["stdev"],
                "min_s": sa["min"],
                "max_s": sa["max"],
                "speedup_A_over_B": speedup_mean,
            }
        )
        summary_rows.append(
            {
                "network": spec.label,
                "arm": "B_ldoi_primer",
                "n_seeds_ok": n_ok,
                "n_mismatches": n_mismatch,
                "n_timeouts": n_timeout,
                "n_samples": sb["n"],
                "mean_s": sb["mean"],
                "median_s": sb["median"],
                "stdev_s": sb["stdev"],
                "min_s": sb["min"],
                "max_s": sb["max"],
                "speedup_A_over_B": speedup_mean,
            }
        )

    # Persist CSVs
    per_seed_path = out_dir / "per_seed_timings.csv"
    summary_path = out_dir / "summary.csv"
    if per_seed_rows:
        fieldnames = list(per_seed_rows[0].keys())
        with per_seed_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_seed_rows)
        print(f"wrote {per_seed_path}")
    else:
        print("no per-seed timing rows to write")

    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with summary_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"wrote {summary_path}")

    print(f"finished (UTC): {datetime.now(timezone.utc).isoformat()}")
    sys.stdout = sys.__stdout__
    log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
