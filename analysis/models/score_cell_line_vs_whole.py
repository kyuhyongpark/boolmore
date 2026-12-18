#!/usr/bin/env python3
"""Score every batch model on whole data and each cell line, then scatter.

Unifies ``best_seed_cell_line_vs_whole.py`` and ``all_models_mcf7_vs_whole.py``.
Walks:

* ``base.pkl`` / ``base.bnet`` at the run root
* ``start.pkl`` / ``start.bnet``, or every model under ``starts/``
* every model under every ``seed_*/``

Start may be the same network as base; both are still plotted. For each model:

* score once on the full experiment set (whole score)
* for each Cell line, drop cross-line / dangling comparatives, recalculate
  provenance-triple weights on the remainder, and score again

Writes under
``analysis/models/logs/score_cell_line_vs_whole/<batch_run_id>/``
(time-tagged):

* console log
* long CSV of every (source, model, cell_line) score
* scatter overview — one panel per cell line: cell-line pct vs whole pct.
  All models are shown. Base, start, and seed models use distinct markers.
  The two-score Pareto front (maximize whole + that cell line) is ringed.

Whole and partial scores are cached under
``analysis/models/logs/score_cache/<batch_run_id>/`` and reused by other
analysis scripts. Ignore the cache with ``OVERWRITE_SCORES=1``.

Edit the knobs below, then::

    python boolmore/analysis/models/score_cell_line_vs_whole.py
    python boolmore/analysis/models/score_cell_line_vs_whole.py path/to/run_dir
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import math
import os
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
from matplotlib.lines import Line2D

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
RUN_DIR = "case_study/breast_cancer/runs/20261217T172552Z"
GROUP_COLUMN = "Cell line"
MAX_MODELS: int | None = None  # None = all discovered models
SEED_FILTER: set[int] | None = None  # e.g. {0, 4, 6}; None = all seeds
INCLUDE_BASE = True
INCLUDE_STARTS = True
INCLUDE_SEEDS = True
PLOT = True
# True / OVERWRITE_SCORES=1: ignore shared score_cache and re-score.
OVERWRITE_SCORES = os.environ.get("OVERWRITE_SCORES") == "1"
# ------------------------------------------------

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

_SEED_COLOR = "#1f4e79"
_START_COLOR = "#c45c26"
_BASE_COLOR = "#2a9d8f"
_PARETO_EDGE = "#111111"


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


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    base_digest: str | None = None

    if include_base:
        bases = _prefer_pkl(
            [p for p in (run_dir / "base.pkl", run_dir / "base.bnet") if p.is_file()]
        )
        for path in bases:
            base_digest = _file_digest(path)
            refs.append(
                {
                    "source": "base",
                    "seed": None,
                    "model": path.stem,
                    "path": path,
                    "matches_base": True,
                }
            )

    if include_starts:
        start_paths: list[Path] = []
        starts_dir = run_dir / "starts"
        if starts_dir.is_dir():
            start_paths = _prefer_pkl(
                [p for p in starts_dir.iterdir() if p.suffix in {".pkl", ".bnet"}]
            )
        else:
            start_paths = _prefer_pkl(
                [
                    p
                    for p in (run_dir / "start.pkl", run_dir / "start.bnet")
                    if p.is_file()
                ]
            )
        for path in start_paths:
            matches_base = (
                base_digest is not None and _file_digest(path) == base_digest
            )
            refs.append(
                {
                    "source": "start",
                    "seed": None,
                    "model": path.stem,
                    "path": path,
                    "matches_base": matches_base,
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
                        "matches_base": False,
                    }
                )

    return refs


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


def _mark_pareto_fronts(rows: list[dict]) -> None:
    """Set ``on_pareto`` per cell line on the whole × cell-line front."""
    by_line: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        by_line.setdefault(str(row["cell_line"]), []).append(i)
        row["on_pareto"] = False
    for idxs in by_line.values():
        mask = _pareto_front_mask([rows[i] for i in idxs])
        for i, ok in zip(idxs, mask, strict=True):
            rows[i]["on_pareto"] = ok


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _scatter_rows(
    ax,
    rows: Sequence[dict],
    *,
    source: str,
    **kwargs,
) -> None:
    selected = [r for r in rows if r["source"] == source]
    if not selected:
        return
    ax.scatter(
        [float(r["whole_pct"]) for r in selected],
        [float(r["pct"]) for r in selected],
        **kwargs,
    )


def _ring_pareto(ax, rows: Sequence[dict]) -> None:
    """Outline front members without changing their source markers."""
    sizes = {"seed": 70, "start": 78, "base": 210}
    for source, size in sizes.items():
        selected = [
            r for r in rows if r["source"] == source and _as_bool(r.get("on_pareto"))
        ]
        if not selected:
            continue
        ax.scatter(
            [float(r["whole_pct"]) for r in selected],
            [float(r["pct"]) for r in selected],
            s=size,
            facecolors="none",
            edgecolors=_PARETO_EDGE,
            linewidths=1.35,
            zorder=9,
            clip_on=False,
        )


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
        figsize=(4.4 * ncols, 4.2 * nrows),
        squeeze=False,
    )
    by_line: dict[str, list[dict]] = {cl: [] for cl in cell_lines}
    for row in rows:
        by_line[row["cell_line"]].append(row)

    n_models = len({(r["source"], r["seed"], r["model"], r["path"]) for r in rows})
    n_base = len({r["path"] for r in rows if r["source"] == "base"})
    n_starts = len({r["path"] for r in rows if r["source"] == "start"})
    n_seeds = len({r["path"] for r in rows if r["source"] == "seed"})

    for idx, cell_line in enumerate(cell_lines):
        ax = axes[idx // ncols][idx % ncols]
        line_rows = by_line[cell_line]
        if not line_rows:
            ax.set_visible(False)
            continue

        _scatter_rows(
            ax,
            line_rows,
            source="seed",
            s=32,
            c=_SEED_COLOR,
            alpha=0.75,
            zorder=3,
            edgecolors="#333333",
            linewidths=0.35,
        )

        _scatter_rows(
            ax,
            line_rows,
            source="base",
            s=140,
            c=_BASE_COLOR,
            marker="*",
            zorder=5,
            edgecolors="#333333",
            linewidths=0.5,
        )

        start_rows = [r for r in line_rows if r["source"] == "start"]
        if start_rows:
            ax.scatter(
                [float(r["whole_pct"]) for r in start_rows],
                [float(r["pct"]) for r in start_rows],
                s=36,
                marker="D",
                c=_START_COLOR,
                edgecolors="#333333",
                linewidths=0.4,
                alpha=0.75,
                zorder=6,
            )
        _ring_pareto(ax, line_rows)

        lims = [0.0, 100.0]
        ax.plot(lims, lims, color="0.6", lw=1, ls="--", zorder=2)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("whole pct")
        ax.set_ylabel("cell-line pct")
        ax.grid(True, which="major", color="0.88", lw=0.7, zorder=1)
        ax.set_axisbelow(True)
        n_exps = line_rows[0]["n_exps"]
        max_score = float(line_rows[0]["max_score"])
        n_front = sum(1 for r in line_rows if _as_bool(r["on_pareto"]))
        ax.set_title(
            f"{cell_line}  (n={n_exps}, max={max_score:.3g}, front={n_front})"
        )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=_SEED_COLOR,
            markeredgecolor="#333333",
            markeredgewidth=0.4,
            markersize=7,
            label="seed",
            alpha=0.7,
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=_START_COLOR,
            markeredgecolor="#333333",
            markeredgewidth=0.4,
            markersize=6,
            label="start",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=_BASE_COLOR,
            markeredgecolor="#333333",
            markeredgewidth=0.5,
            markersize=12,
            label="base",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor=_PARETO_EDGE,
            markeredgewidth=1.4,
            markersize=9,
            label="Pareto front",
        ),
        Line2D([0], [0], color="0.6", lw=1, ls="--", label="y = x"),
    ]

    placed_legend = False
    for idx in range(n, nrows * ncols):
        ax = axes[idx // ncols][idx % ncols]
        if not placed_legend:
            ax.set_axis_off()
            ax.legend(handles=legend_handles, loc="center", frameon=True, fontsize=9)
            placed_legend = True
        else:
            ax.set_visible(False)
    if not placed_legend:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=5,
            frameon=True,
            fontsize=9,
        )

    fig.suptitle(
        f"Cell-line pct vs whole pct — {run_name}  "
        f"(n_models={n_models}, base={n_base}, starts={n_starts}, seeds={n_seeds})",
        fontsize=12,
    )
    fig.tight_layout()
    if not placed_legend:
        fig.subplots_adjust(bottom=0.08)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    run_dir = _resolve_run_dir(sys.argv[1] if len(sys.argv) > 1 else RUN_DIR)
    config_path = run_dir / "config.json"
    data_path = run_dir / "data.csv"
    if not config_path.is_file():
        raise SystemExit(f"missing config: {config_path}")
    if not data_path.is_file():
        raise SystemExit(f"missing data: {data_path}")

    log_dir = (
        Path(__file__).resolve().parent
        / "logs"
        / "score_cell_line_vs_whole"
        / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"score_cell_line_vs_whole_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"config:  {config_path}")
    print(f"data:    {data_path}")
    print(f"log:     {log_path}")
    print(f"group:   {GROUP_COLUMN}")
    print(f"OVERWRITE_SCORES: {OVERWRITE_SCORES}")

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
    n_start_eq_base = sum(
        1 for r in refs if r["source"] == "start" and r["matches_base"]
    )
    print(f"models:  {len(refs)}  (base={n_base}, starts={n_starts}, seeds={n_seeds})")
    if n_start_eq_base:
        print(f"starts matching base: {n_start_eq_base}/{n_starts}")

    ensure_asp_backend()
    print("building full evaluator …")
    evaluator = build_evaluator(config_path, verbose=True)
    if evaluator.run_type != "NAV":
        raise SystemExit(f"expected NAV run_type, got {evaluator.run_type!r}")

    scores = score_cache.ScoreCache.open(
        run_dir=run_dir,
        data_path=data_path,
        config_path=config_path,
        nav_method=evaluator.nav_method,
        group_column=GROUP_COLUMN,
        overwrite=OVERWRITE_SCORES,
    )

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

    cell_lines = [cl for cl in cleaned_ids if cl in subset_evaluators]
    rows: list[dict] = []

    for i, ref in enumerate(refs, start=1):
        path: Path = ref["path"]
        seed_label = "—" if ref["seed"] is None else f"{ref['seed']:03d}"
        print(
            f"\n=== [{i}/{len(refs)}] {ref['source']} seed={seed_label}  {path.name} ==="
        )
        model = None
        cached_whole = scores.lookup_whole(path)
        if cached_whole is not None:
            whole_score = float(cached_whole["score"])
            whole_max = float(cached_whole["max_score"])
            whole_elapsed = 0.0
            print(
                f"  whole: cache hit  score: {whole_score:.4g} / {whole_max:.6g} "
                f"({_pct(whole_score, whole_max):.1f}%)"
            )
        else:
            model = load_model(path, base=evaluator.base)
            t0 = perf_counter()
            whole = evaluator.evaluate(model)
            whole_elapsed = perf_counter() - t0
            whole_score = float(whole.score)
            whole_max = float(whole.max_score)
            print(f"  whole: {format_score(whole)}  ({whole_elapsed:.2f}s)")
            scores.store_whole(
                path,
                score=whole_score,
                max_score=whole_max,
                n_exps=len(evaluator.experiments),
                source=str(ref["source"]),
                seed=ref["seed"],
                n_nodes=len(model.primes),
            )
        whole_pct = _pct(whole_score, whole_max)

        for cell_line in cell_lines:
            sub_ev = subset_evaluators[cell_line]
            cached = scores.lookup_partial(path, cell_line)
            if cached is not None:
                score = float(cached["score"])
                max_score = float(cached["max_score"])
                n_exps = int(cached["n_exps"])
                elapsed = 0.0
                print(
                    f"  {cell_line}: cache hit  score: {score:.4g} / "
                    f"{max_score:.6g} ({_pct(score, max_score):.1f}%)  n={n_exps}"
                )
            else:
                if model is None:
                    model = load_model(path, base=evaluator.base)
                t1 = perf_counter()
                result = sub_ev.evaluate(model)
                elapsed = perf_counter() - t1
                score = float(result.score)
                max_score = float(result.max_score)
                n_exps = len(sub_ev.experiments)
                print(
                    f"  {cell_line}: {format_score(result)}  "
                    f"n={n_exps}  ({elapsed:.2f}s)"
                )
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
            pct = _pct(score, max_score)
            rows.append(
                {
                    "source": ref["source"],
                    "seed": "" if ref["seed"] is None else ref["seed"],
                    "model": ref["model"],
                    "path": str(path.relative_to(run_dir)),
                    "matches_base": bool(ref["matches_base"]),
                    "cell_line": cell_line,
                    "n_exps": n_exps,
                    "score": score,
                    "max_score": max_score,
                    "pct": pct,
                    "whole_score": whole_score,
                    "whole_max_score": whole_max,
                    "whole_pct": whole_pct,
                    "elapsed_s": elapsed,
                    "whole_elapsed_s": whole_elapsed,
                }
            )

    _mark_pareto_fronts(rows)
    for cell_line in cell_lines:
        line_rows = [r for r in rows if r["cell_line"] == cell_line]
        n_front = sum(1 for r in line_rows if r["on_pareto"])
        print(
            f"\nPareto (maximize whole + {cell_line}): {n_front}/{len(line_rows)}"
        )
        for row in line_rows:
            if not row["on_pareto"]:
                continue
            seed_label = (
                "—" if row["seed"] == "" else f"{int(row['seed']):03d}"
            )
            print(
                f"  {row['source']} seed={seed_label}  {row['model']}"
                f"  whole={row['whole_pct']:.2f}%  {cell_line}={row['pct']:.2f}%"
            )

    out_csv = log_dir / f"cell_line_scores_{stamp}.csv"
    fields = [
        "source",
        "seed",
        "model",
        "path",
        "matches_base",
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
            log_dir / f"cell_line_vs_whole_{stamp}.png",
            rows,
            cell_lines,
            run_dir.name,
        )
        print(f"wrote scatter: {fig_path}")

    print(
        f"score cache: hits={scores.hits}  misses={scores.misses}  "
        f"path={scores.path}"
    )
    print("done.")
    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()
