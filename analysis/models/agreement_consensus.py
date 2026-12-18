#!/usr/bin/env python3
"""Batch consensus view of per-group agreement across seed models.

For every exported ``*_score.csv`` under each ``seed_NNN/`` in a batch run
folder, computes mean agreement on the absolute [0, 1] scale for three facets
(observed node, cell line, intervened node).

Stacks those vectors into a models × features signature, prints consensus
tables (median, spread), and writes under
``analysis/models/logs/agreement_consensus/<batch_run_id>/`` (time-tagged):

* console log
* long CSV of every (model, facet, group) agreement
* consensus CSV
* strip overview — agreement across models for observed / cell / intervened
* heatmap overview — model × group agreement for the same three facets

Higher ``n`` is used to weight signature distance; group ``n`` is typically
identical across models (shared data.csv).

Edit the knobs below, then::

    python boolmore/analysis/models/agreement_consensus.py
"""

from __future__ import annotations

import csv
import importlib.util
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

try:
    get_ipython()  # type: ignore[name-defined]
except NameError:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from boolmore.io.paths import project_root

# --- edit these to analyze a different batch ---
RUN_DIR = "case_study/breast_cancer/runs/20261217T172552Z"
DATA = None  # None → batch data.csv / analyze_score default
MIN_N = 10
TOP = 0  # 0 = all groups (pass min_n); N = cap tables / strip / heatmap columns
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


_SEED_DIR_RE = re.compile(r"^seed_(\d+)$")
_SCORE_NAME_RE = re.compile(r"^seed_(\d+)_(\d+)_gen(\d+)_score\.csv$")
_EPS = 1e-12

# Diverging [0, 1] palette: red (0) → white (0.5) → blue (1).
VALUE_CMAP = "RdBu"
VALUE_NORM = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)


def _value_scatter_kwargs(values: Sequence[float]) -> dict:
    return {
        "c": list(values),
        "cmap": VALUE_CMAP,
        "norm": VALUE_NORM,
        "edgecolors": "#333333",
        "linewidths": 0.55,
    }


def _load_analyze_score():
    """Import ``scripts/analyze_score.py`` without requiring package install."""
    path = project_root() / "scripts" / "analyze_score.py"
    spec = importlib.util.spec_from_file_location("analyze_score", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load analyze_score from {path}")
    mod = importlib.util.module_from_spec(spec)
    # Register before exec so dataclasses / annotations resolve cleanly.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ascore = _load_analyze_score()


@dataclass(frozen=True)
class ModelRef:
    seed: int
    score_path: Path
    seed_label: str  # e.g. seed_000
    label: str  # e.g. 000_9816


@dataclass
class FacetEntry:
    seed: int
    seed_label: str
    model_label: str
    facet: str
    group: str
    n: int
    mean_agreement: float


@dataclass
class ConsensusRow:
    facet: str
    group: str
    n: int  # rows in data (same across models when data is shared)
    n_models: int
    n_seeds: int
    median: float
    mean: float
    stdev: float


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


def _resolve_data(run_dir: Path) -> Path:
    batch = run_dir / "data.csv"
    if batch.is_file():
        return batch.resolve()
    if DATA:
        return ascore._resolve_path(DATA)
    return ascore._resolve_path("case_study/breast_cancer/data.csv")


def _model_label(seed: int, score_path: Path) -> str:
    m = _SCORE_NAME_RE.match(score_path.name)
    if m:
        return f"{int(m.group(1)):03d}_{m.group(2)}"
    name = score_path.name
    if name.endswith("_score.csv"):
        return name[: -len("_score.csv")]
    return score_path.stem


def find_model_scores(run_dir: Path) -> list[ModelRef]:
    """Collect every ``*_score.csv`` under each ``seed_NNN/``."""
    found: list[ModelRef] = []
    for child in sorted(run_dir.iterdir()):
        if not child.is_dir():
            continue
        m = _SEED_DIR_RE.match(child.name)
        if not m:
            continue
        scores = sorted(child.glob("*_score.csv"))
        if not scores:
            print(f"warning: no *_score.csv in {child.name}")
            continue
        seed = int(m.group(1))
        for score_path in scores:
            found.append(
                ModelRef(
                    seed=seed,
                    score_path=score_path,
                    seed_label=child.name,
                    label=_model_label(seed, score_path),
                )
            )
    found.sort(key=lambda s: (s.seed, s.label))
    return found


def _overall_means(rows: Sequence) -> tuple[float, float]:
    agrees = [r.agreement for r in rows]
    hiers = [
        r.hierarchy_agreement
        for r in rows
        if not math.isnan(r.hierarchy_agreement)
    ]
    return ascore._mean(agrees), ascore._mean(hiers)


def _facet_stats(rows: Sequence, mean_a: float, mean_h: float, min_n: int):
    """Return dict facet → list[GroupStats] (min_n applied)."""
    return {
        "observed": ascore._stats_for_key(
            rows,
            lambda r: r.observed or "no_obs",
            mean_a,
            mean_h,
            min_n=min_n,
        ),
        "cell_line": ascore._stats_for_key(
            rows, ascore._cell_group_label, mean_a, mean_h, min_n=min_n
        ),
        "intervened": ascore.intervention_node_stats(
            rows, mean_a, mean_h, min_n
        ),
    }


def collect_entries(
    models: Sequence[ModelRef],
    data_by_id: dict,
    min_n: int,
) -> tuple[list[FacetEntry], dict[str, float]]:
    """Load every model score; return long entries and per-model overall means."""
    entries: list[FacetEntry] = []
    overall_by_model: dict[str, float] = {}
    for ref in models:
        rows = ascore.load_score_rows(ref.score_path, data_by_id)
        if not rows:
            print(f"warning: empty score file {ref.score_path}")
            continue
        mean_a, mean_h = _overall_means(rows)
        overall_by_model[ref.label] = mean_a
        print(
            f"  {ref.label}: overall agree={ascore._fmt(mean_a)}  "
            f"rows={len(rows)}  file={ref.score_path.name}"
        )
        # mean_a / mean_h only feed analyze_score's unused delta fields;
        # we keep absolute mean_agreement on [0, 1].
        for facet, stats in _facet_stats(rows, mean_a, mean_h, min_n).items():
            for s in stats:
                entries.append(
                    FacetEntry(
                        seed=ref.seed,
                        seed_label=ref.seed_label,
                        model_label=ref.label,
                        facet=facet,
                        group=s.label,
                        n=s.n,
                        mean_agreement=s.mean_agreement,
                    )
                )
    return entries, overall_by_model


def consensus_table(entries: Sequence[FacetEntry], facet: str) -> list[ConsensusRow]:
    by_group: dict[str, list[FacetEntry]] = defaultdict(list)
    for e in entries:
        if e.facet == facet:
            by_group[e.group].append(e)

    rows: list[ConsensusRow] = []
    for group, members in by_group.items():
        vals = [m.mean_agreement for m in members]
        ns = {m.n for m in members}
        n_rep = members[0].n
        if len(ns) > 1:
            # Rare: different score row subsets; take median n.
            n_rep = int(statistics.median(m.n for m in members))
        med = statistics.median(vals)
        rows.append(
            ConsensusRow(
                facet=facet,
                group=group,
                n=n_rep,
                n_models=len(members),
                n_seeds=len({m.seed for m in members}),
                median=med,
                mean=statistics.fmean(vals),
                stdev=(
                    statistics.stdev(vals) if len(vals) >= 2 else float("nan")
                ),
            )
        )
    # Most heterogeneous across models first; break ties by median then name.
    rows.sort(
        key=lambda r: (
            -(0.0 if math.isnan(r.stdev) else r.stdev),
            -r.median,
            r.group,
        )
    )
    return rows


def _take_groups(rows: Sequence[ConsensusRow], top: int) -> list[ConsensusRow]:
    """Return all rows when ``top <= 0``, else the first ``top``."""
    if top <= 0:
        return list(rows)
    return list(rows[:top])


def print_consensus(title: str, rows: Sequence[ConsensusRow], top: int) -> None:
    print(f"\n=== {title} (ordered by σ across models) ===")
    print("σ = stdev of mean agreement across models")
    width = 28
    header = (
        f"{'group':<{width}} {'n':>5} {'models':>6} {'seeds':>5} {'median':>7} "
        f"{'mean':>7} {'σ':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in _take_groups(rows, top):
        label = r.group if len(r.group) <= width else r.group[: width - 3] + "..."
        print(
            f"{label:<{width}} {r.n:5d} {r.n_models:6d} {r.n_seeds:5d} "
            f"{ascore._fmt(r.median):>7} {ascore._fmt(r.mean):>7} "
            f"{ascore._fmt(r.stdev):>7}"
        )


def print_model_similarity(
    entries: Sequence[FacetEntry],
    facet: str,
    models: Sequence[ModelRef],
) -> None:
    """n-weighted pairwise correlation of agreement vectors; print mean off-diag r."""
    groups = sorted({e.group for e in entries if e.facet == facet})
    if len(groups) < 2 or len(models) < 2:
        return
    # Representative n per group (should be constant).
    n_by_group: dict[str, int] = {}
    for e in entries:
        if e.facet == facet and e.group not in n_by_group:
            n_by_group[e.group] = e.n
    weights = [math.log10(n_by_group[g] + 1.0) for g in groups]

    vectors: dict[str, list[float]] = {}
    lookup = {
        (e.model_label, e.group): e.mean_agreement
        for e in entries
        if e.facet == facet
    }
    for ref in models:
        vec = [lookup.get((ref.label, g), float("nan")) for g in groups]
        if any(math.isnan(x) for x in vec):
            continue
        vectors[ref.label] = vec

    model_ids = sorted(vectors)
    if len(model_ids) < 2:
        return

    def wcorr(a: list[float], b: list[float]) -> float:
        # Weighted Pearson with weights ∝ log10(n+1).
        wsum = sum(weights)
        if wsum <= 0:
            return float("nan")
        ma = sum(w * x for w, x in zip(weights, a)) / wsum
        mb = sum(w * x for w, x in zip(weights, b)) / wsum
        cov = sum(w * (x - ma) * (y - mb) for w, x, y in zip(weights, a, b))
        va = sum(w * (x - ma) ** 2 for w, x in zip(weights, a))
        vb = sum(w * (y - mb) ** 2 for w, y in zip(weights, b))
        if va <= _EPS or vb <= _EPS:
            return float("nan")
        return cov / math.sqrt(va * vb)

    rs: list[float] = []
    for i, si in enumerate(model_ids):
        for sj in model_ids[i + 1 :]:
            r = wcorr(vectors[si], vectors[sj])
            if not math.isnan(r):
                rs.append(r)
    if not rs:
        return
    print(
        f"\n=== {facet}: n-weighted agreement signature correlation across models ==="
    )
    print(
        f"pairwise r: median={ascore._fmt(statistics.median(rs))}  "
        f"mean={ascore._fmt(statistics.fmean(rs))}  "
        f"min={ascore._fmt(min(rs))}  max={ascore._fmt(max(rs))}  "
        f"(n_pairs={len(rs)}, dims={len(groups)})"
    )


def write_long_csv(path: Path, entries: Sequence[FacetEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "seed",
        "seed_label",
        "model_label",
        "facet",
        "group",
        "n",
        "mean_agreement",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for e in entries:
            w.writerow(
                {
                    "seed": e.seed,
                    "seed_label": e.seed_label,
                    "model_label": e.model_label,
                    "facet": e.facet,
                    "group": e.group,
                    "n": e.n,
                    "mean_agreement": e.mean_agreement,
                }
            )
    print(f"\nwrote long CSV: {path}")


def _short(text: str, max_len: int = 24) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _marker_sizes(ns: Sequence[int], *, lo: float = 18.0, hi: float = 90.0) -> list[float]:
    if not ns:
        return []
    n_min, n_max = min(ns), max(ns)
    if n_max <= n_min:
        return [0.5 * (lo + hi)] * len(ns)
    out = []
    for n in ns:
        t = math.log10(n + 1.0) - math.log10(n_min + 1.0)
        t /= math.log10(n_max + 1.0) - math.log10(n_min + 1.0)
        out.append(lo + t * (hi - lo))
    return out


def _cluster_leaf_order(rows: Sequence[Sequence[float]]) -> list[int]:
    """Leaf order that groups similar vectors.

    Uses average-linkage hierarchical clustering on Euclidean distance when
    SciPy is available; otherwise sorts by the first principal component.
    ``rows[i]`` is the feature vector for item i (NaNs treated as 0).
    """
    n = len(rows)
    if n <= 1:
        return list(range(n))

    try:
        import numpy as np
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import pdist
    except ImportError:
        np = None  # type: ignore[assignment]
        linkage = None  # type: ignore[assignment]

    if linkage is not None:
        arr = np.asarray(rows, dtype=float)
        arr = np.nan_to_num(arr, nan=0.0)
        if np.allclose(arr, arr[0:1]):
            return list(range(n))
        Z = linkage(pdist(arr, metric="euclidean"), method="average")
        return [int(i) for i in leaves_list(Z)]

    # Fallback: order by projection onto the first singular vector.
    try:
        import numpy as np
    except ImportError:
        return list(range(n))
    arr = np.asarray(rows, dtype=float)
    arr = np.nan_to_num(arr, nan=0.0)
    arr = arr - arr.mean(axis=0, keepdims=True)
    try:
        _, _, vt = np.linalg.svd(arr, full_matrices=False)
        scores = arr @ vt[0]
    except np.linalg.LinAlgError:
        return list(range(n))
    return [int(i) for i in np.argsort(scores)]


def _build_clustered_heatmaps(
    entries: Sequence[FacetEntry],
    by_facet: dict[str, list[ConsensusRow]],
    models: Sequence[ModelRef],
    *,
    top: int,
    facets: Sequence[tuple[str, str]],
) -> tuple[list[str], list[tuple[str, list[str], list[list[float]]] | None]]:
    """Cluster models jointly; cluster groups per facet; return labels + panels.

    Each panel is ``(title, groups, matrix)`` with rows in the shared model
    order and columns in that facet's group-cluster leaf order, or ``None``
    if that facet has no groups.
    """
    # Features: (facet, group, n) — membership for joint model clustering.
    features: list[tuple[str, str, int]] = []
    for facet, _title in facets:
        for r in _take_groups(by_facet[facet], top):
            features.append((facet, r.group, r.n))

    model_ids = [m.label for m in models]
    model_labels_all = [m.label for m in models]
    lookup = {(e.facet, e.model_label, e.group): e.mean_agreement for e in entries}

    # Keep models that have at least one finite value somewhere.
    keep: list[int] = []
    weighted_rows: list[list[float]] = []
    for i, mid in enumerate(model_ids):
        raw = [lookup.get((f, mid, g), float("nan")) for f, g, _n in features]
        if not any(not math.isnan(v) for v in raw):
            continue
        keep.append(i)
        # Weight by log10(n+1) so high-n groups drive the clustering more.
        weighted_rows.append(
            [
                (0.0 if math.isnan(v) else v) * math.log10(n + 1.0)
                for v, (_f, _g, n) in zip(raw, features)
            ]
        )

    if not keep:
        return [], [None] * len(facets)

    order_local = _cluster_leaf_order(weighted_rows)
    ordered_idx = [keep[j] for j in order_local]
    model_labels = [model_labels_all[i] for i in ordered_idx]
    ordered_models = [model_ids[i] for i in ordered_idx]

    panels: list[tuple[str, list[str], list[list[float]]] | None] = []
    for facet, title in facets:
        groups = [r.group for r in _take_groups(by_facet[facet], top)]
        if not groups:
            panels.append(None)
            continue
        # Cluster groups on their across-model agreement vectors (per facet).
        group_vectors = [
            [lookup.get((facet, mid, g), float("nan")) for mid in ordered_models]
            for g in groups
        ]
        group_order = _cluster_leaf_order(group_vectors)
        groups = [groups[j] for j in group_order]
        matrix = [
            [lookup.get((facet, mid, g), float("nan")) for g in groups]
            for mid in ordered_models
        ]
        panels.append((title, groups, matrix))
    return model_labels, panels


def write_overview_heatmap(
    path: Path,
    entries: Sequence[FacetEntry],
    by_facet: dict[str, list[ConsensusRow]],
    models: Sequence[ModelRef],
    *,
    top: int,
) -> Path:
    """Three facets as heatmap panels (observed / cell / intervened)."""
    facets = (
        ("observed", "Observed node"),
        ("cell_line", "Cell line"),
        ("intervened", "Intervened node"),
    )
    model_labels, panels = _build_clustered_heatmaps(
        entries, by_facet, models, top=top, facets=facets
    )

    fig_h = max(5.5, 0.18 * max(len(model_labels), 1) + 2.2)
    fig, axes = plt.subplots(1, 3, figsize=(16, fig_h), constrained_layout=True)
    last_im = None

    for ax, payload in zip(axes, panels):
        if payload is None:
            ax.set_title("(no groups)")
            ax.text(0.5, 0.5, "(no groups)", ha="center", va="center", transform=ax.transAxes)
            continue
        title, groups, matrix = payload
        last_im = ax.imshow(
            matrix,
            aspect="auto",
            cmap=VALUE_CMAP,
            norm=VALUE_NORM,
            interpolation="nearest",
        )
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(
            [_short(g, 14) for g in groups], rotation=55, ha="right", fontsize=6.5
        )
        ax.set_yticks(range(len(model_labels)))
        ax.set_title(title)

    # Model labels only on the leftmost drawn panel (shared row order).
    labeled = False
    for ax, payload in zip(axes, panels):
        if payload is None:
            ax.set_yticklabels([])
            continue
        if not labeled:
            ax.set_yticklabels(model_labels, fontsize=6.5)
            ax.set_ylabel("model (clustered)")
            labeled = True
        else:
            ax.set_yticklabels([])

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes, fraction=0.02, pad=0.02)
        cbar.set_label("mean agreement  (red = 0 / blue = 1)")

    fig.suptitle(
        "Batch signature heatmap: model × group agreement\n"
        "red = 0, white = 0.5, blue = 1; "
        "rows = models clustered on joint n-weighted agreement signature (shared); "
        "columns = groups clustered within each facet",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_overview_strip(
    path: Path,
    entries: Sequence[FacetEntry],
    by_facet: dict[str, list[ConsensusRow]],
    *,
    top: int,
) -> Path:
    """Three facets as strip panels (observed / cell / intervened)."""
    panels = (
        ("observed", "Observed node"),
        ("cell_line", "Cell line"),
        ("intervened", "Intervened node"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 7), constrained_layout=True)

    panel_data: list[tuple] = []
    for facet, title in panels:
        consensus = _take_groups(by_facet[facet], top)
        groups = [r.group for r in consensus]
        by_group: dict[str, list[FacetEntry]] = defaultdict(list)
        for e in entries:
            if e.facet == facet and e.group in {r.group for r in consensus}:
                by_group[e.group].append(e)
        panel_data.append((facet, title, consensus, groups, by_group))

    for ax, (_facet, title, consensus, groups, by_group) in zip(axes, panel_data):
        if not groups:
            ax.set_title(title)
            ax.text(0.5, 0.5, "(no groups)", ha="center", va="center", transform=ax.transAxes)
            continue
        y_pos = {g: len(groups) - 1 - i for i, g in enumerate(groups)}
        rng = random.Random(title)
        for g in groups:
            members = by_group[g]
            xs = [m.mean_agreement for m in members]
            ys = [y_pos[g] + rng.uniform(-0.15, 0.15) for _ in members]
            sizes = _marker_sizes([m.n for m in members])
            ax.scatter(
                xs,
                ys,
                s=sizes,
                alpha=0.85,
                zorder=2,
                **_value_scatter_kwargs(xs),
            )
            med = next(r.median for r in consensus if r.group == g)
            ax.plot(
                [med],
                [y_pos[g]],
                marker="|",
                markersize=12,
                markeredgewidth=1.8,
                color="#111",
                zorder=3,
            )

        ax.set_xlim(-0.05, 1.05)
        ax.set_yticks([y_pos[g] for g in groups])
        n_by_group = {r.group: r.n for r in consensus}
        ax.set_yticklabels(
            [f"{_short(g, 18)} (n={n_by_group[g]})" for g in groups],
            fontsize=7,
        )
        ax.set_xlabel("mean agreement")
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        "Batch signature: agreement across models\n"
        "color: red = 0, white = 0.5, blue = 1; black tick = median; "
        "size ∝ log(n); y-label shows group n; ordered by σ across models",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    run_dir = _resolve_run_dir(RUN_DIR)
    data_path = _resolve_data(run_dir)
    min_n = MIN_N
    top = TOP
    do_plot = PLOT

    log_dir = (
        Path(__file__).resolve().parent / "logs" / "agreement_consensus" / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"agreement_consensus_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"data:    {data_path}")
    print(f"log:     {log_path}")
    print(f"min_n={min_n}  top={top if top > 0 else 'all'}")

    models = find_model_scores(run_dir)
    if not models:
        raise SystemExit(f"no seed_*/ *_score.csv under {run_dir}")
    n_seeds = len({m.seed for m in models})
    print(f"models with scores: {len(models)}  seeds: {n_seeds}")

    data_by_id = ascore.load_data_by_id(data_path)
    print("loading per-model group agreements …")
    entries, overall_by_model = collect_entries(models, data_by_id, min_n)
    if not entries:
        raise SystemExit("no group entries collected")

    overalls = list(overall_by_model.values())
    print(
        f"\nper-model overall agreement: "
        f"median={ascore._fmt(statistics.median(overalls))}  "
        f"mean={ascore._fmt(statistics.fmean(overalls))}  "
        f"σ={ascore._fmt(statistics.stdev(overalls) if len(overalls) >= 2 else float('nan'))}"
    )

    facets = ("observed", "cell_line", "intervened")
    titles = {
        "observed": "by observed node",
        "cell_line": "by Cell line",
        "intervened": "by intervened node",
    }
    by_facet = {f: consensus_table(entries, f) for f in facets}
    for f in facets:
        print_consensus(titles[f], by_facet[f], top)
        print_model_similarity(entries, f, models)

    out_csv = log_dir / f"agreement_long_{stamp}.csv"
    write_long_csv(out_csv, entries)

    cons_path = log_dir / f"consensus_{stamp}.csv"
    with cons_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "facet",
            "group",
            "n",
            "n_models",
            "n_seeds",
            "median",
            "mean",
            "stdev",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for facet in facets:
            for r in by_facet[facet]:
                w.writerow({k: getattr(r, k) for k in fields})
    print(f"wrote consensus CSV: {cons_path}")

    if do_plot:
        overview = write_overview_strip(
            log_dir / f"agreement_strips_{stamp}.png",
            entries,
            by_facet,
            top=top,
        )
        print(f"wrote strip overview: {overview}")
        heat = write_overview_heatmap(
            log_dir / f"agreement_heatmaps_{stamp}.png",
            entries,
            by_facet,
            models,
            top=top,
        )
        print(f"wrote heatmap overview: {heat}")
        print(f"\noutputs in {log_dir}")


if __name__ == "__main__":
    main()
