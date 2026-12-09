#!/usr/bin/env python3
"""Re-score a batch run per Cell line and scatter vs the whole-data score.

For each seed's best model in a batch run folder:

* score once on the full experiment set (whole score)
* for each Cell line, drop cross-line / dangling comparatives, recalculate
  provenance-triple weights on the remainder, and score again

Writes under ``analysis/models/logs/score_cell_line_batch/<batch_run_id>/``
(time-tagged):

* console log
* long CSV of every (seed, cell_line) score
* scatter overview — cell-line pct vs whole pct (one panel per cell line)

Edit the knobs below, then::

    python boolmore/analysis/models/score_cell_line_batch.py
"""

from __future__ import annotations

import csv
import math
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib

try:
    get_ipython()  # type: ignore[name-defined]
except NameError:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

from boolmore.evaluation.score import Evaluator, format_score
from boolmore.inference.asp_backend import ensure_asp_backend
from boolmore.io.load import load_model
from boolmore.io.nav import (
    cross_group_comparative_ids,
    experiment_group_by_id,
    experiment_ids_by_column,
    experiment_provenance_by_id,
    ids_with_partners_in_subset,
    reweight_by_provenance_triples,
)
from boolmore.io.paths import project_root
from boolmore.run_setup import build_evaluator

# --- edit these to analyze a different batch ---
RUN_DIR = "case_study/breast_cancer/runs/20261205T002101Z"
GROUP_COLUMN = "Cell line"
MAX_SEEDS: int | None = None  # None = all seeds in summary.csv
SEED_FILTER: set[int] | None = None  # e.g. {0, 4, 6}
PLOT = True
# ------------------------------------------------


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


def _build_cell_line_evaluators(
    evaluator: Evaluator,
    data_path: Path,
    group_column: str,
) -> tuple[dict[str, Evaluator], set[int], dict[str, list[int]], dict[str, list[int]]]:
    """Filter, drop cross-group comps, reweight, and build per-group evaluators."""
    id_to_group = experiment_group_by_id(data_path, group_column, id_col="id")
    by_group = experiment_ids_by_column(data_path, group_column, id_col="id")
    provenance_by_id = experiment_provenance_by_id(data_path, id_col="id")
    cross = cross_group_comparative_ids(evaluator.experiments, id_to_group)

    subset_evaluators: dict[str, Evaluator] = {}
    cleaned_ids: dict[str, list[int]] = {}
    for group, candidate_ids in sorted(by_group.items(), key=lambda item: item[0]):
        keep = ids_with_partners_in_subset(evaluator.experiments, candidate_ids)
        # Also exclude any id flagged as cross-group (covers both sides).
        keep = [exp_id for exp_id in keep if exp_id not in cross]
        cleaned_ids[group] = keep
        if not keep:
            continue
        keep_set = set(keep)
        exps = [exp for exp in evaluator.experiments if exp.id in keep_set]
        provenances = [provenance_by_id[exp.id] for exp in exps]
        reweighted = reweight_by_provenance_triples(exps, provenances)
        subset_evaluators[group] = evaluator.with_experiments(reweighted)

    return subset_evaluators, cross, cleaned_ids, by_group


def _write_scatter(
    path: Path,
    rows: Sequence[dict],
    cell_lines: Sequence[str],
    run_name: str,
) -> Path:
    n = len(cell_lines)
    ncols = min(3, max(1, n))
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 4.0 * nrows),
        squeeze=False,
    )
    by_line: dict[str, list[dict]] = {cl: [] for cl in cell_lines}
    for row in rows:
        by_line[row["cell_line"]].append(row)

    for idx, cell_line in enumerate(cell_lines):
        ax = axes[idx // ncols][idx % ncols]
        line_rows = by_line[cell_line]
        if not line_rows:
            ax.set_visible(False)
            continue
        x = [float(r["whole_pct"]) for r in line_rows]
        y = [float(r["pct"]) for r in line_rows]
        ax.scatter(x, y, s=36, c="#1f4e79", zorder=3, edgecolors="#333333", linewidths=0.4)
        lims = [0.0, 100.0]
        ax.plot(lims, lims, color="0.6", lw=1, ls="--", zorder=2)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("whole pct")
        ax.set_ylabel("cell-line pct")
        n_exps = line_rows[0]["n_exps"]
        max_score = line_rows[0]["max_score"]
        ax.set_title(f"{cell_line}  (n={n_exps}, max={max_score:.3g})")

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(
        f"Cell-line pct vs whole pct — {run_name}  (n_seeds={len({r['seed'] for r in rows})})",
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
    if not config_path.is_file():
        raise SystemExit(f"missing config: {config_path}")
    if not data_path.is_file():
        raise SystemExit(f"missing data: {data_path}")
    if not summary_path.is_file():
        raise SystemExit(f"missing summary: {summary_path}")

    log_dir = (
        Path(__file__).resolve().parent
        / "logs"
        / "score_cell_line_batch"
        / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"score_cell_line_batch_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"config:  {config_path}")
    print(f"data:    {data_path}")
    print(f"log:     {log_path}")
    print(f"group:   {GROUP_COLUMN}")

    ensure_asp_backend()
    print("building full evaluator …")
    evaluator = build_evaluator(config_path, verbose=True)
    if evaluator.run_type != "NAV":
        raise SystemExit(f"expected NAV run_type, got {evaluator.run_type!r}")

    subset_evaluators, cross, cleaned_ids, by_group = _build_cell_line_evaluators(
        evaluator, data_path, GROUP_COLUMN
    )
    print(f"cross-{GROUP_COLUMN} comparative ids dropped: {len(cross)}")
    if cross:
        print(f"  ids: {sorted(cross)}")
    for group, ids in cleaned_ids.items():
        max_w = (
            sum(exp.weight for exp in subset_evaluators[group].experiments)
            if group in subset_evaluators
            else 0.0
        )
        print(
            f"  {group}: candidates→kept {len(by_group[group])}→{len(ids)}"
            f"  reweighted max_score={max_w:.6g}"
        )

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

    cell_lines = [cl for cl in cleaned_ids if cl in subset_evaluators]
    rows: list[dict] = []

    for summary_row in summary_rows:
        seed = int(summary_row["seed"])
        best_rel = str(summary_row["best_model"])
        model_path = _best_model_path(run_dir, seed, best_rel)
        print(f"\n=== seed {seed:03d}  {model_path.name} ===")
        model = load_model(model_path, base=evaluator.base)

        t0 = perf_counter()
        whole = evaluator.evaluate(model)
        whole_elapsed = perf_counter() - t0
        whole_pct = _pct(whole.score, whole.max_score)
        print(f"  whole: {format_score(whole)}  ({whole_elapsed:.2f}s)")

        for cell_line in cell_lines:
            sub_ev = subset_evaluators[cell_line]
            t1 = perf_counter()
            result = sub_ev.evaluate(model)
            elapsed = perf_counter() - t1
            pct = _pct(result.score, result.max_score)
            print(
                f"  {cell_line}: {format_score(result)}  "
                f"n={len(sub_ev.experiments)}  ({elapsed:.2f}s)"
            )
            rows.append(
                {
                    "seed": seed,
                    "model": model_path.stem,
                    "cell_line": cell_line,
                    "n_exps": len(sub_ev.experiments),
                    "score": result.score,
                    "max_score": result.max_score,
                    "pct": pct,
                    "whole_score": whole.score,
                    "whole_max_score": whole.max_score,
                    "whole_pct": whole_pct,
                    "summary_score": float(summary_row["score"]),
                    "summary_pct": float(summary_row["pct"]),
                    "elapsed_s": elapsed,
                }
            )

    out_csv = log_dir / f"cell_line_scores_{stamp}.csv"
    fields = [
        "seed",
        "model",
        "cell_line",
        "n_exps",
        "score",
        "max_score",
        "pct",
        "whole_score",
        "whole_max_score",
        "whole_pct",
        "summary_score",
        "summary_pct",
        "elapsed_s",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote CSV: {out_csv}")

    if PLOT and rows:
        fig_path = _write_scatter(
            log_dir / f"cell_line_vs_whole_{stamp}.png",
            rows,
            cell_lines,
            run_dir.name,
        )
        print(f"wrote scatter: {fig_path}")

    print("done.")
    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
