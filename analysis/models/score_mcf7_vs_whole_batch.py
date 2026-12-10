#!/usr/bin/env python3
"""Score base + start + seed models: whole data vs MCF7, then scatter.

Sibling of ``score_cell_line_batch.py``. Instead of best-per-seed × all cell
lines, this walks:

* ``base.pkl`` / ``base.bnet`` at the run root
* every model under ``starts/``
* every model under every ``seed_*/``

and scores each once on the full experiment set and once on the MCF7-only
subset (cross-line / dangling comparatives dropped; provenance-triple weights
recalculated on the remainder).

Writes under ``analysis/models/logs/score_mcf7_vs_whole_batch/<batch_run_id>/``
(time-tagged):

* console log
* long CSV of every (source, model) score pair (``on_pareto`` flags the
  within-source two-score front for starts and seeds; base is always shown)
* scatter — MCF7 pct vs whole pct: base, start Pareto front ("1st iter"),
  and seed Pareto front ("MO front")

Edit the knobs below, then::

    python boolmore/analysis/models/score_mcf7_vs_whole_batch.py
"""

from __future__ import annotations

import csv
import re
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
from boolmore.genetic.pareto import score_dominates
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
RUN_DIR = "case_study/breast_cancer/runs/20261209T213513Z"
GROUP_COLUMN = "Cell line"
CELL_LINE = "MCF7"
MAX_MODELS: int | None = None  # None = all discovered models
SEED_FILTER: set[int] | None = None  # e.g. {0, 4, 6}; None = all seeds
INCLUDE_BASE = True
INCLUDE_STARTS = True
INCLUDE_SEEDS = True
PLOT = True
# ------------------------------------------------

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
            # Single-start layout: start.pkl / start.bnet at run root.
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


def _build_cell_line_evaluator(
    evaluator: Evaluator,
    data_path: Path,
    group_column: str,
    cell_line: str,
) -> tuple[Evaluator, set[int], list[int], list[int]]:
    """Filter to one cell line: drop cross-group comps, reweight, build evaluator."""
    id_to_group = experiment_group_by_id(data_path, group_column, id_col="id")
    by_group = experiment_ids_by_column(data_path, group_column, id_col="id")
    provenance_by_id = experiment_provenance_by_id(data_path, id_col="id")
    cross = cross_group_comparative_ids(evaluator.experiments, id_to_group)

    if cell_line not in by_group:
        available = ", ".join(sorted(by_group)) or "(none)"
        raise SystemExit(
            f"cell line {cell_line!r} not found in {group_column!r}; available: {available}"
        )

    candidate_ids = by_group[cell_line]
    keep = ids_with_partners_in_subset(evaluator.experiments, candidate_ids)
    keep = [exp_id for exp_id in keep if exp_id not in cross]
    if not keep:
        raise SystemExit(f"no experiments left for cell line {cell_line!r} after filtering")

    keep_set = set(keep)
    exps = [exp for exp in evaluator.experiments if exp.id in keep_set]
    provenances = [provenance_by_id[exp.id] for exp in exps]
    reweighted = reweight_by_provenance_triples(exps, provenances)
    return evaluator.with_experiments(reweighted), cross, keep, candidate_ids


def _pareto_front_mask(
    rows: Sequence[dict],
    *,
    whole_key: str = "whole_score",
    cell_key: str = "score",
) -> list[bool]:
    """Maximize both scores; True for non-dominated rows (ties kept)."""
    n = len(rows)
    if n == 0:
        return []
    wholes = [float(r[whole_key]) for r in rows]
    cells = [float(r[cell_key]) for r in rows]
    mask = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if score_dominates(wholes[j], cells[j], wholes[i], cells[i]):
                mask[i] = False
                break
    return mask


def _mark_source_pareto(rows: list[dict], source: str) -> set[int]:
    """Mark ``on_pareto`` for ``source`` rows on the whole×cell-line front."""
    idxs = [i for i, r in enumerate(rows) if r["source"] == source]
    mask = _pareto_front_mask([rows[i] for i in idxs])
    keep = {idxs[k] for k, ok in enumerate(mask) if ok}
    for i in idxs:
        rows[i]["on_pareto"] = i in keep
    return keep


def _mark_pareto_fronts(rows: list[dict]) -> list[dict]:
    """Set ``on_pareto`` within start and seed cohorts; base always shown."""
    for row in rows:
        row["on_pareto"] = row["source"] == "base"
    _mark_source_pareto(rows, "start")
    _mark_source_pareto(rows, "seed")
    return rows


def _write_scatter(
    path: Path,
    rows: Sequence[dict],
    cell_line: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 6.2))

    bases = [r for r in rows if r["source"] == "base"]
    starts = [r for r in rows if r["source"] == "start"]
    seeds = [r for r in rows if r["source"] == "seed"]
    start_front = [r for r in starts if r.get("on_pareto")]
    seed_front = [r for r in seeds if r.get("on_pareto")]

    if seed_front:
        ax.scatter(
            [float(r["whole_pct"]) for r in seed_front],
            [float(r["pct"]) for r in seed_front],
            s=40,
            c="#1f4e79",
            alpha=0.85,
            zorder=3,
            edgecolors="#333333",
            linewidths=0.4,
            label="MO front",
        )
    if start_front:
        ax.scatter(
            [float(r["whole_pct"]) for r in start_front],
            [float(r["pct"]) for r in start_front],
            s=70,
            c="#c45c26",
            marker="D",
            zorder=4,
            edgecolors="#333333",
            linewidths=0.45,
            label="1st iter",
        )
    if bases:
        ax.scatter(
            [float(r["whole_pct"]) for r in bases],
            [float(r["pct"]) for r in bases],
            s=110,
            c="#2a9d8f",
            marker="*",
            zorder=5,
            edgecolors="#333333",
            linewidths=0.5,
            label="base",
        )

    lims = [0.0, 100.0]
    ax.plot(lims, lims, color="0.6", lw=1, ls="--", zorder=2, label="y = x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("whole pct")
    ax.set_ylabel(f"{cell_line} pct")
    ax.set_title(f"{cell_line} vs whole")
    ax.grid(True, which="major", color="0.85", lw=0.8, zorder=1)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    run_dir = _resolve_run_dir(RUN_DIR)
    config_path = run_dir / "config.json"
    data_path = run_dir / "data.csv"
    if not config_path.is_file():
        raise SystemExit(f"missing config: {config_path}")
    if not data_path.is_file():
        raise SystemExit(f"missing data: {data_path}")

    log_dir = (
        Path(__file__).resolve().parent
        / "logs"
        / "score_mcf7_vs_whole_batch"
        / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"score_mcf7_vs_whole_batch_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"config:  {config_path}")
    print(f"data:    {data_path}")
    print(f"log:     {log_path}")
    print(f"group:   {GROUP_COLUMN}")
    print(f"line:    {CELL_LINE}")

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
    n_base = sum(1 for r in refs if r["source"] == "base")
    n_starts = sum(1 for r in refs if r["source"] == "start")
    n_seeds = sum(1 for r in refs if r["source"] == "seed")
    print(f"models:  {len(refs)}  (base={n_base}, starts={n_starts}, seeds={n_seeds})")

    ensure_asp_backend()
    print("building full evaluator …")
    evaluator = build_evaluator(config_path, verbose=True)
    if evaluator.run_type != "NAV":
        raise SystemExit(f"expected NAV run_type, got {evaluator.run_type!r}")

    print(f"building {CELL_LINE} evaluator …")
    cell_ev, cross, keep, candidates = _build_cell_line_evaluator(
        evaluator, data_path, GROUP_COLUMN, CELL_LINE
    )
    print(f"cross-{GROUP_COLUMN} comparative ids dropped: {len(cross)}")
    if cross:
        print(f"  ids: {sorted(cross)}")
    print(
        f"  {CELL_LINE}: candidates→kept {len(candidates)}→{len(keep)}"
        f"  reweighted max_score={sum(exp.weight for exp in cell_ev.experiments):.6g}"
    )

    rows: list[dict] = []
    for i, ref in enumerate(refs, start=1):
        path: Path = ref["path"]
        seed_label = "—" if ref["seed"] is None else f"{ref['seed']:03d}"
        print(f"\n=== [{i}/{len(refs)}] {ref['source']} seed={seed_label}  {path.name} ===")
        model = load_model(path, base=evaluator.base)

        t0 = perf_counter()
        whole = evaluator.evaluate(model)
        whole_elapsed = perf_counter() - t0
        whole_pct = _pct(whole.score, whole.max_score)
        print(f"  whole: {format_score(whole)}  ({whole_elapsed:.2f}s)")

        t1 = perf_counter()
        result = cell_ev.evaluate(model)
        elapsed = perf_counter() - t1
        pct = _pct(result.score, result.max_score)
        print(
            f"  {CELL_LINE}: {format_score(result)}  "
            f"n={len(cell_ev.experiments)}  ({elapsed:.2f}s)"
        )

        rows.append(
            {
                "source": ref["source"],
                "seed": "" if ref["seed"] is None else ref["seed"],
                "model": ref["model"],
                "path": str(path.relative_to(run_dir)),
                "cell_line": CELL_LINE,
                "n_exps": len(cell_ev.experiments),
                "score": result.score,
                "max_score": result.max_score,
                "pct": pct,
                "whole_score": whole.score,
                "whole_max_score": whole.max_score,
                "whole_pct": whole_pct,
                "elapsed_s": elapsed,
                "whole_elapsed_s": whole_elapsed,
            }
        )

    _mark_pareto_fronts(rows)
    n_starts = sum(1 for r in rows if r["source"] == "start")
    n_seeds = sum(1 for r in rows if r["source"] == "seed")
    n_start_front = sum(1 for r in rows if r["source"] == "start" and r["on_pareto"])
    n_seed_front = sum(1 for r in rows if r["source"] == "seed" and r["on_pareto"])
    print(
        f"\n1st-iter Pareto (maximize whole + {CELL_LINE}): "
        f"{n_start_front}/{n_starts}"
    )
    for row in rows:
        if row["source"] == "start" and row["on_pareto"]:
            print(
                f"  {row['model']}"
                f"  whole={row['whole_pct']:.2f}%  {CELL_LINE}={row['pct']:.2f}%"
            )
    print(
        f"MO front (maximize whole + {CELL_LINE}): {n_seed_front}/{n_seeds}"
    )
    for row in rows:
        if row["source"] == "seed" and row["on_pareto"]:
            seed_label = f"{int(row['seed']):03d}"
            print(
                f"  seed={seed_label}  {row['model']}"
                f"  whole={row['whole_pct']:.2f}%  {CELL_LINE}={row['pct']:.2f}%"
            )
    for row in rows:
        if row["source"] == "base":
            print(
                f"base  {row['model']}"
                f"  whole={row['whole_pct']:.2f}%  {CELL_LINE}={row['pct']:.2f}%"
            )

    out_csv = log_dir / f"mcf7_vs_whole_scores_{stamp}.csv"
    fields = [
        "source",
        "seed",
        "model",
        "path",
        "cell_line",
        "n_exps",
        "score",
        "max_score",
        "pct",
        "whole_score",
        "whole_max_score",
        "whole_pct",
        "on_pareto",
        "elapsed_s",
        "whole_elapsed_s",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote CSV: {out_csv}")

    if PLOT and rows:
        fig_path = _write_scatter(
            log_dir / f"mcf7_vs_whole_{stamp}.png",
            rows,
            CELL_LINE,
        )
        print(f"wrote scatter: {fig_path}")

    print("done.")
    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
