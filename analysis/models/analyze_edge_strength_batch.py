#!/usr/bin/env python3
"""Batch consensus view of CANA per-edge strengths across seeds.

For each seed's best ``.bnet`` in a batch run folder, computes four CANA
edge metrics on the absolute [0, 1] scale (missing edges count as 0).

Metrics (per incoming edge of each node):

* ``activity`` — ``BooleanNode.activities()``
* ``normalized_activity`` — activity / sum(activities) on that node
* ``edge_effectiveness`` — ``BooleanNode.edge_effectiveness(bound="mean")``
* ``relative_edge_effectiveness`` — effectiveness / sum(effectiveness)

Requires CANA from the Python 3.14 branch::

    pip install --extra-index-url https://test.pypi.org/simple/ \\
      "cana @ git+https://github.com/CASCI-lab/CANA.git@chores/python314"

Writes under ``analysis/models/logs/analyze_edge_strength_batch/<batch_run_id>/``
(time-tagged):

* console log
* long CSV of every (seed, edge, metric) value
* consensus CSV
* strip overview — values across seeds (2×2 panels, one per metric)
* full heatmap — seed × all edges; EE-only cluster order shared across metrics
* edge-effectiveness heatmap — same order, with top curve of per-edge effective fraction
* pairwise scatter — all (seed, edge) points for four metric pairs (2×2)
* pairwise σ scatter — one point per edge, σ across seeds for four metric pairs
* pairwise mean scatter — one point per edge, mean across seeds for four metric pairs

Edit the knobs below, then::

    python boolmore/analysis/models/analyze_edge_strength_batch.py
"""

from __future__ import annotations

import csv
import math
import random
import re
import statistics
import sys
import warnings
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

try:
    from cana.boolean_network import BooleanNetwork
except ImportError as exc:  # pragma: no cover - environment setup
    raise SystemExit(
        "cana is required. Install with:\n"
        "  pip install --extra-index-url https://test.pypi.org/simple/ \\\n"
        '    "cana @ git+https://github.com/CASCI-lab/CANA.git@chores/python314"\n'
        f"Original error: {exc}"
    ) from exc

# --- edit these to analyze a different batch ---
RUN_DIR = "case_study/breast_cancer/runs/20261205T002101Z"
TOP = 40  # 0 = all edges; N = cap tables / strip / heatmap columns
PLOT = True
METRICS = (
    "activity",
    "normalized_activity",
    "edge_effectiveness",
    "relative_edge_effectiveness",
)
# ------------------------------------------------

METRIC_TITLES = {
    "activity": "Activity",
    "normalized_activity": "Normalized activity",
    "edge_effectiveness": "Edge effectiveness",
    "relative_edge_effectiveness": "Relative edge effectiveness",
}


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
_EPS = 1e-12

# Diverging (0, 1] palette: red (near 0) → white (0.5) → blue (1).
# Exact zeros are masked and drawn in ZERO_COLOR so they stand out.
VALUE_CMAP = "RdBu"
VALUE_NORM = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
ZERO_COLOR = "#2b2b2b"  # charcoal for value == 0 (incl. absent edges)


def _fmt(x: float) -> str:
    if math.isnan(x):
        return "n/a"
    return f"{x:.4f}"


def _value_scatter_kwargs(values: Sequence[float]) -> dict:
    return {
        "c": list(values),
        "cmap": VALUE_CMAP,
        "norm": VALUE_NORM,
        "edgecolors": "#333333",
        "linewidths": 0.55,
    }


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


@dataclass(frozen=True)
class SeedRef:
    seed: int
    bnet_path: Path
    label: str  # e.g. seed_000


@dataclass
class EdgeEntry:
    seed: int
    seed_label: str
    source: str
    target: str
    edge: str
    metric: str
    value: float
    present: int  # 1 if edge wired in this seed's model


@dataclass
class ConsensusRow:
    metric: str
    edge: str
    source: str
    target: str
    n_seeds: int
    n_present: int
    median: float
    mean: float
    stdev: float


def _load_summary_best_models(run_dir: Path) -> dict[int, str]:
    """Map seed int → best_model basename from ``summary.csv`` if present."""
    path = run_dir / "summary.csv"
    if not path.is_file():
        return {}
    out: dict[int, str] = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "best_model" not in reader.fieldnames:
            return {}
        for row in reader:
            try:
                seed = int(row["seed"])
            except (KeyError, ValueError):
                continue
            name = (row.get("best_model") or "").strip()
            if name:
                out[seed] = name
    return out


def find_seed_bnets(run_dir: Path) -> list[SeedRef]:
    """Pick one ``.bnet`` per ``seed_NNN/`` (summary → score stem → newest)."""
    from boolmore.batch_summary import best_exported_model

    summary_best = _load_summary_best_models(run_dir)
    found: list[SeedRef] = []
    for child in sorted(run_dir.iterdir()):
        if not child.is_dir():
            continue
        m = _SEED_DIR_RE.match(child.name)
        if not m:
            continue
        seed = int(m.group(1))
        bnet: Path | None = None

        # 1) summary.csv best_model
        name = summary_best.get(seed)
        if name:
            cand = child / Path(name).name
            if cand.is_file():
                bnet = cand
            else:
                print(f"warning: summary best_model missing: {cand}")

        # 2) same stem as lexicographically last *_score.csv
        if bnet is None:
            scores = sorted(child.glob("*_score.csv"))
            if scores:
                stem = scores[-1].name[: -len("_score.csv")]
                cand = child / f"{stem}.bnet"
                if cand.is_file():
                    bnet = cand

        # 3) newest seed_NNN_*_gen*.bnet
        if bnet is None:
            bnet = best_exported_model(child, seed)

        if bnet is None or not bnet.is_file():
            print(f"warning: no .bnet in {child.name}")
            continue
        found.append(SeedRef(seed=seed, bnet_path=bnet, label=child.name))
    found.sort(key=lambda s: s.seed)
    return found


def _share_normalize(values: Sequence[float]) -> list[float]:
    total = math.fsum(values)
    if total <= _EPS:
        return [0.0] * len(values)
    return [v / total for v in values]


def edge_metrics_for_network(
    bn: BooleanNetwork,
) -> dict[str, dict[tuple[str, str], float]]:
    """Return metric → {(source, target): value} for wired edges only."""
    out: dict[str, dict[tuple[str, str], float]] = {m: {} for m in METRICS}
    for node in bn.nodes:
        if node.k <= 0:
            continue
        try:
            sources = list(node.input_names())
        except Exception as exc:  # noqa: BLE001 - keep batch running
            print(f"warning: input_names failed for {node.name}: {exc}")
            continue
        if len(sources) != node.k:
            print(
                f"warning: {node.name}: len(input_names)={len(sources)} "
                f"!= k={node.k}; skipping"
            )
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            activities = list(node.activities())
            effectiveness = list(node.edge_effectiveness(bound="mean"))
        if len(activities) != node.k or len(effectiveness) != node.k:
            print(f"warning: metric length mismatch for {node.name}; skipping")
            continue
        norm_act = _share_normalize(activities)
        rel_eff = _share_normalize(effectiveness)
        target = node.name
        for src, a, na, e, re_ in zip(
            sources, activities, norm_act, effectiveness, rel_eff
        ):
            key = (src, target)
            out["activity"][key] = float(a)
            out["normalized_activity"][key] = float(na)
            out["edge_effectiveness"][key] = float(e)
            out["relative_edge_effectiveness"][key] = float(re_)
    return out


def collect_edge_values(
    seeds: Sequence[SeedRef],
) -> tuple[
    dict[int, dict[str, dict[tuple[str, str], float]]],
    set[tuple[str, str]],
]:
    """Load every seed; return per-seed metric maps and the edge union."""
    per_seed: dict[int, dict[str, dict[tuple[str, str], float]]] = {}
    union: set[tuple[str, str]] = set()
    for ref in seeds:
        print(f"  {ref.label}: loading {ref.bnet_path.name} …", flush=True)
        bn = BooleanNetwork.from_file(str(ref.bnet_path))
        metrics = edge_metrics_for_network(bn)
        per_seed[ref.seed] = metrics
        for metric_map in metrics.values():
            union.update(metric_map)
        n_wired = len(metrics["activity"])
        print(f"    nodes={bn.Nnodes}  wired_edges={n_wired}")
    return per_seed, union


def build_entries(
    seeds: Sequence[SeedRef],
    per_seed: dict[int, dict[str, dict[tuple[str, str], float]]],
    edge_union: set[tuple[str, str]],
) -> list[EdgeEntry]:
    """Fill missing edges with 0; return long absolute-value entries."""
    edges = sorted(edge_union)
    entries: list[EdgeEntry] = []
    for ref in seeds:
        for metric in METRICS:
            mmap = per_seed[ref.seed][metric]
            for src, tgt in edges:
                present = 1 if (src, tgt) in mmap else 0
                value = float(mmap.get((src, tgt), 0.0))
                entries.append(
                    EdgeEntry(
                        seed=ref.seed,
                        seed_label=ref.label,
                        source=src,
                        target=tgt,
                        edge=f"{src}->{tgt}",
                        metric=metric,
                        value=value,
                        present=present,
                    )
                )
    return entries


def consensus_table(
    entries: Sequence[EdgeEntry], metric: str
) -> list[ConsensusRow]:
    by_edge: dict[str, list[EdgeEntry]] = defaultdict(list)
    for e in entries:
        if e.metric == metric:
            by_edge[e.edge].append(e)

    rows: list[ConsensusRow] = []
    for edge, members in by_edge.items():
        vals = [m.value for m in members]
        med = statistics.median(vals)
        rows.append(
            ConsensusRow(
                metric=metric,
                edge=edge,
                source=members[0].source,
                target=members[0].target,
                n_seeds=len(members),
                n_present=sum(m.present for m in members),
                median=med,
                mean=statistics.fmean(vals),
                stdev=(
                    statistics.stdev(vals) if len(vals) >= 2 else float("nan")
                ),
            )
        )
    # Most heterogeneous across seeds first; break ties by median then name.
    rows.sort(
        key=lambda r: (
            -(0.0 if math.isnan(r.stdev) else r.stdev),
            -r.median,
            r.edge,
        )
    )
    return rows


def _take_edges(rows: Sequence[ConsensusRow], top: int) -> list[ConsensusRow]:
    if top <= 0:
        return list(rows)
    return list(rows[:top])


def print_consensus(title: str, rows: Sequence[ConsensusRow], top: int) -> None:
    print(f"\n=== {title} (ordered by σ across seeds) ===")
    print("σ = stdev across seeds; present = wired count")
    width = 36
    header = (
        f"{'edge':<{width}} {'pres':>5} {'seeds':>5} {'median':>7} "
        f"{'mean':>7} {'σ':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in _take_edges(rows, top):
        label = r.edge if len(r.edge) <= width else r.edge[: width - 3] + "..."
        print(
            f"{label:<{width}} {r.n_present:5d} {r.n_seeds:5d} "
            f"{_fmt(r.median):>7} {_fmt(r.mean):>7} {_fmt(r.stdev):>7}"
        )


def write_long_csv(path: Path, entries: Sequence[EdgeEntry]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "seed",
        "seed_label",
        "source",
        "target",
        "edge",
        "metric",
        "value",
        "present",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for e in entries:
            w.writerow({k: getattr(e, k) for k in fields})
    print(f"\nwrote long CSV: {path}")


def write_consensus_csv(
    path: Path, by_metric: dict[str, list[ConsensusRow]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "metric",
        "edge",
        "source",
        "target",
        "n_seeds",
        "n_present",
        "median",
        "mean",
        "stdev",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for metric in METRICS:
            for r in by_metric[metric]:
                w.writerow({k: getattr(r, k) for k in fields})
    print(f"wrote consensus CSV: {path}")


def _short(text: str, max_len: int = 24) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _cluster_leaf_order(rows: Sequence[Sequence[float]]) -> list[int]:
    """Leaf order that groups similar vectors (SciPy average linkage or SVD)."""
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


def _ee_shared_order(
    entries: Sequence[EdgeEntry],
    by_metric: dict[str, list[ConsensusRow]],
    seeds: Sequence[SeedRef],
) -> tuple[
    dict[tuple[str, int, str], float],
    list[int],
    list[str],
    list[str],
]:
    """Compute shared seed/edge order from edge effectiveness only.

    Pipeline:
      1. cluster seeds
      2. cluster edges (tie-break for equal means)
      3. sort edges by mean edge effectiveness
      4. cluster seeds again on the final edge order

    Returns ``(lookup, ordered_seeds, ordered_seed_labels, ordered_edges)``.
    """
    lookup = {(e.metric, e.seed, e.edge): e.value for e in entries}
    seed_ids = [s.seed for s in seeds]
    seed_labels_all = [s.label for s in seeds]
    edges = [r.edge for r in by_metric[METRICS[0]]]
    if not edges:
        raise SystemExit("no edges for heatmap ordering")

    def _ee(sid: int, edge: str) -> float:
        return lookup.get(("edge_effectiveness", sid, edge), 0.0)

    mean_eff = {
        edge: statistics.fmean(_ee(sid, edge) for sid in seed_ids)
        for edge in edges
    }
    mean_counts: dict[float, int] = defaultdict(int)
    for m in mean_eff.values():
        mean_counts[m] += 1
    n_tie_groups = sum(1 for c in mean_counts.values() if c > 1)
    n_tied_edges = sum(c for c in mean_counts.values() if c > 1)
    print(
        f"  edge mean-effectiveness ties: {n_tie_groups} groups, "
        f"{n_tied_edges}/{len(edges)} edges; "
        f"{'EE clustering used as tie-break' if n_tied_edges else 'no ties — mean order only'}"
    )

    seed_vectors = [[_ee(sid, edge) for edge in edges] for sid in seed_ids]
    seed_order = _cluster_leaf_order(seed_vectors)
    ordered_seeds = [seed_ids[j] for j in seed_order]

    if n_tied_edges:
        edge_vectors = [
            [_ee(sid, edge) for sid in ordered_seeds] for edge in edges
        ]
        edge_order = _cluster_leaf_order(edge_vectors)
        clustered_edges = [edges[j] for j in edge_order]
        ordered_edges = sorted(clustered_edges, key=lambda e: mean_eff[e])
    else:
        ordered_edges = sorted(edges, key=lambda e: mean_eff[e])

    seed_vectors_final = [
        [_ee(sid, edge) for edge in ordered_edges] for sid in seed_ids
    ]
    seed_order_final = _cluster_leaf_order(seed_vectors_final)
    ordered_seeds = [seed_ids[j] for j in seed_order_final]
    ordered_seed_labels = [seed_labels_all[j] for j in seed_order_final]
    return lookup, ordered_seeds, ordered_seed_labels, ordered_edges


def _zero_masked_cmap():
    cmap = plt.get_cmap(VALUE_CMAP).copy()
    cmap.set_bad(ZERO_COLOR)
    return cmap


def write_full_heatmaps(
    path: Path,
    entries: Sequence[EdgeEntry],
    by_metric: dict[str, list[ConsensusRow]],
    seeds: Sequence[SeedRef],
    *,
    order: tuple[
        dict[tuple[str, int, str], float],
        list[int],
        list[str],
        list[str],
    ]
    | None = None,
) -> Path:
    """2×2 heatmaps with all edges; shared order from edge effectiveness."""
    import numpy as np

    if order is None:
        order = _ee_shared_order(entries, by_metric, seeds)
    lookup, ordered_seeds, ordered_seed_labels, ordered_edges = order

    fig_h = max(8.0, 0.18 * max(len(ordered_seeds), 1) + 3.5)
    fig, axes = plt.subplots(2, 2, figsize=(16, fig_h), constrained_layout=True)
    axes_flat = list(axes.ravel())
    last_im = None
    zero_cmap = _zero_masked_cmap()

    for i, (ax, metric) in enumerate(zip(axes_flat, METRICS)):
        title = METRIC_TITLES.get(metric, metric)
        matrix = np.asarray(
            [
                [lookup.get((metric, sid, edge), 0.0) for edge in ordered_edges]
                for sid in ordered_seeds
            ],
            dtype=float,
        )
        masked = np.ma.masked_where(matrix <= _EPS, matrix)
        last_im = ax.imshow(
            masked, aspect="auto", cmap=zero_cmap, norm=VALUE_NORM
        )
        ax.set_xticks([])
        ax.set_yticks(range(len(ordered_seed_labels)))
        if i % 2 == 0:
            ax.set_yticklabels(ordered_seed_labels, fontsize=6.0)
            ax.set_ylabel("seed (EE cluster order)")
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{title}  ({len(ordered_edges)} edges)")
        ax.set_xlabel("edges (mean EE; EE cluster tie-break)")

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes_flat, fraction=0.02, pad=0.02)
        cbar.set_label("edge strength  (charcoal = 0; red→white→blue = (0,1])")

    fig.suptitle(
        "Batch edge-strength heatmap: all edges\n"
        "charcoal = exact 0 (incl. absent); red→white→blue = (0, 1]; "
        "shared order from edge effectiveness only "
        "(cluster seeds → cluster edges → sort by mean EE → cluster seeds); "
        "edge labels omitted",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_edge_effectiveness_heatmap(
    path: Path,
    entries: Sequence[EdgeEntry],
    by_metric: dict[str, list[ConsensusRow]],
    seeds: Sequence[SeedRef],
    *,
    order: tuple[
        dict[tuple[str, int, str], float],
        list[int],
        list[str],
        list[str],
    ]
    | None = None,
) -> Path:
    """Single edge-effectiveness heatmap with the same shared EE order.

    Top curve: for each edge, fraction of seeds with effectiveness > 0.
    """
    import numpy as np

    if order is None:
        order = _ee_shared_order(entries, by_metric, seeds)
    lookup, ordered_seeds, ordered_seed_labels, ordered_edges = order
    n_seeds = len(ordered_seeds)
    n_edges = len(ordered_edges)
    matrix = np.asarray(
        [
            [
                lookup.get(("edge_effectiveness", sid, edge), 0.0)
                for edge in ordered_edges
            ]
            for sid in ordered_seeds
        ],
        dtype=float,
    )
    # Per-edge fraction of seeds where the edge is effective (EE > 0).
    effective_frac = (matrix > _EPS).sum(axis=0) / max(n_seeds, 1)
    x = np.arange(n_edges, dtype=float)

    fig_h = max(6.0, 0.22 * max(n_seeds, 1) + 2.0)
    fig = plt.figure(figsize=(14, fig_h), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.22, 1.0], hspace=0.05)
    ax_band = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_band)

    ax_band.fill_between(x, effective_frac, 0.0, color="#9ecae1", alpha=0.35, lw=0)
    ax_band.plot(x, effective_frac, color="#08519c", lw=1.2)
    ax_band.set_ylim(-0.05, 1.05)
    ax_band.set_ylabel("fraction of seeds\nwith EE > 0", fontsize=8)
    ax_band.set_xticks([])
    ax_band.grid(True, axis="y", alpha=0.3)

    zero_cmap = _zero_masked_cmap()
    masked = np.ma.masked_where(matrix <= _EPS, matrix)
    im = ax.imshow(masked, aspect="auto", cmap=zero_cmap, norm=VALUE_NORM)
    ax.set_xlim(-0.5, n_edges - 0.5)
    ax.set_xticks([])
    ax.set_yticks(range(len(ordered_seed_labels)))
    ax.set_yticklabels(ordered_seed_labels, fontsize=6.5)
    ax.set_ylabel("seed")
    ax.set_xlabel("edge (sorted by mean effectiveness; clustered)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label("edge effectiveness  (charcoal = 0; red→white→blue = (0,1])")

    fig.suptitle(
        f"Edge effectiveness across seeds  ({n_edges} edges)\n"
        "Top: fraction of seeds where that edge has effectiveness > 0.  "
        "Bottom: per-seed values (charcoal = exact 0).",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_overview_strip(
    path: Path,
    entries: Sequence[EdgeEntry],
    by_metric: dict[str, list[ConsensusRow]],
    *,
    top: int,
) -> Path:
    """2×2 strip panels — one per metric (absolute values)."""
    metrics = list(METRICS)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
    axes_flat = list(axes.ravel())

    panel_data: list[tuple] = []
    for metric in metrics:
        consensus = _take_edges(by_metric[metric], top)
        edges = [r.edge for r in consensus]
        by_edge: dict[str, list[EdgeEntry]] = defaultdict(list)
        edge_set = set(edges)
        for e in entries:
            if e.metric == metric and e.edge in edge_set:
                by_edge[e.edge].append(e)
        panel_data.append(
            (metric, METRIC_TITLES.get(metric, metric), consensus, edges, by_edge)
        )

    for ax, (_metric, title, consensus, edges, by_edge) in zip(axes_flat, panel_data):
        if not edges:
            ax.set_title(title)
            ax.text(
                0.5, 0.5, "(no edges)", ha="center", va="center", transform=ax.transAxes
            )
            continue
        y_pos = {g: len(edges) - 1 - i for i, g in enumerate(edges)}
        rng = random.Random(title)
        for g in edges:
            members = by_edge[g]
            xs = [m.value for m in members]
            ys = [y_pos[g] + rng.uniform(-0.15, 0.15) for _ in members]
            ax.scatter(
                xs,
                ys,
                s=28,
                alpha=0.85,
                zorder=2,
                **_value_scatter_kwargs(xs),
            )
            med = next(r.median for r in consensus if r.edge == g)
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
        ax.set_yticks([y_pos[g] for g in edges])
        present_by = {r.edge: r.n_present for r in consensus}
        ax.set_yticklabels(
            [f"{_short(g, 22)} (p={present_by[g]})" for g in edges],
            fontsize=6.5,
        )
        ax.set_xlabel("edge strength")
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        "Batch edge strength across seeds\n"
        "color: red = 0, white = 0.5, blue = 1; black tick = median; "
        "missing edges = 0; p = seeds where edge is wired; "
        "ordered by σ across seeds",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


_METRIC_PAIRS: tuple[tuple[str, str], ...] = (
    ("activity", "normalized_activity"),
    ("edge_effectiveness", "relative_edge_effectiveness"),
    ("activity", "edge_effectiveness"),
    ("normalized_activity", "relative_edge_effectiveness"),
)


def write_metric_pair_scatters(
    path: Path,
    entries: Sequence[EdgeEntry],
) -> Path:
    """2×2 scatters of metric pairs over all (seed, edge) points."""
    # (seed, edge) → metric → value (absent edges already stored as 0).
    by_key: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    for e in entries:
        by_key[(e.seed, e.edge)][e.metric] = e.value

    fig, axes = plt.subplots(2, 2, figsize=(12, 12), constrained_layout=True)
    axes_flat = list(axes.ravel())

    for ax, (mx, my) in zip(axes_flat, _METRIC_PAIRS):
        xs: list[float] = []
        ys: list[float] = []
        for metrics in by_key.values():
            if mx not in metrics or my not in metrics:
                continue
            xs.append(metrics[mx])
            ys.append(metrics[my])

        ax.scatter(
            xs,
            ys,
            s=8,
            c="#1f4e79",
            alpha=0.30,
            linewidths=0,
            zorder=2,
        )
        ax.plot([0, 1], [0, 1], color="#888", lw=0.8, ls="--", zorder=0)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(METRIC_TITLES.get(mx, mx))
        ax.set_ylabel(METRIC_TITLES.get(my, my))
        ax.set_title(f"{METRIC_TITLES.get(mx, mx)} vs {METRIC_TITLES.get(my, my)}")
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Pairwise CANA edge strengths across all seeds × edges\n"
        "each point = one (seed, edge); absent edges count as 0; dashed = y = x",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_metric_stdev_pair_scatters(
    path: Path,
    by_metric: dict[str, list[ConsensusRow]],
) -> Path:
    """2×2 scatters of per-edge σ across seeds for the same metric pairs."""
    stdev_by_edge: dict[str, dict[str, float]] = defaultdict(dict)
    for metric, rows in by_metric.items():
        for r in rows:
            stdev_by_edge[r.edge][metric] = (
                0.0 if math.isnan(r.stdev) else float(r.stdev)
            )

    fig, axes = plt.subplots(2, 2, figsize=(12, 12), constrained_layout=True)
    axes_flat = list(axes.ravel())

    all_vals: list[float] = []
    panel_xy: list[tuple[str, str, list[float], list[float]]] = []
    for mx, my in _METRIC_PAIRS:
        xs: list[float] = []
        ys: list[float] = []
        for metrics in stdev_by_edge.values():
            if mx not in metrics or my not in metrics:
                continue
            xs.append(metrics[mx])
            ys.append(metrics[my])
        all_vals.extend(xs)
        all_vals.extend(ys)
        panel_xy.append((mx, my, xs, ys))

    vmax = max(all_vals) if all_vals else 1.0
    vmax = max(vmax * 1.05, 0.05)

    for ax, (mx, my, xs, ys) in zip(axes_flat, panel_xy):
        ax.scatter(
            xs,
            ys,
            s=14,
            c="#1f4e79",
            alpha=0.40,
            linewidths=0,
            zorder=2,
        )
        ax.plot([0, vmax], [0, vmax], color="#888", lw=0.8, ls="--", zorder=0)
        ax.set_xlim(-0.02 * vmax, vmax)
        ax.set_ylim(-0.02 * vmax, vmax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"σ({METRIC_TITLES.get(mx, mx)})")
        ax.set_ylabel(f"σ({METRIC_TITLES.get(my, my)})")
        ax.set_title(
            f"σ {METRIC_TITLES.get(mx, mx)} vs σ {METRIC_TITLES.get(my, my)}"
        )
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Pairwise edge-strength heterogeneity across seeds\n"
        "each point = one edge; axes = stdev of that metric over seeds "
        "(absent = 0); dashed = y = x",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_metric_mean_pair_scatters(
    path: Path,
    by_metric: dict[str, list[ConsensusRow]],
) -> Path:
    """2×2 scatters of per-edge mean across seeds for the same metric pairs."""
    mean_by_edge: dict[str, dict[str, float]] = defaultdict(dict)
    for metric, rows in by_metric.items():
        for r in rows:
            mean_by_edge[r.edge][metric] = float(r.mean)

    fig, axes = plt.subplots(2, 2, figsize=(12, 12), constrained_layout=True)
    axes_flat = list(axes.ravel())

    for ax, (mx, my) in zip(axes_flat, _METRIC_PAIRS):
        xs: list[float] = []
        ys: list[float] = []
        for metrics in mean_by_edge.values():
            if mx not in metrics or my not in metrics:
                continue
            xs.append(metrics[mx])
            ys.append(metrics[my])

        ax.scatter(
            xs,
            ys,
            s=14,
            c="#1f4e79",
            alpha=0.40,
            linewidths=0,
            zorder=2,
        )
        ax.plot([0, 1], [0, 1], color="#888", lw=0.8, ls="--", zorder=0)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"mean({METRIC_TITLES.get(mx, mx)})")
        ax.set_ylabel(f"mean({METRIC_TITLES.get(my, my)})")
        ax.set_title(
            f"mean {METRIC_TITLES.get(mx, mx)} vs mean {METRIC_TITLES.get(my, my)}"
        )
        ax.grid(True, alpha=0.25)

    fig.suptitle(
        "Pairwise edge-strength means across seeds\n"
        "each point = one edge; axes = mean of that metric over seeds "
        "(absent = 0); dashed = y = x",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    run_dir = _resolve_run_dir(RUN_DIR)
    top = TOP
    do_plot = PLOT

    log_dir = (
        Path(__file__).resolve().parent
        / "logs"
        / "analyze_edge_strength_batch"
        / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"analyze_edge_strength_batch_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"log:     {log_path}")
    print(f"top={top if top > 0 else 'all'}  metrics={list(METRICS)}")

    seeds = find_seed_bnets(run_dir)
    if not seeds:
        raise SystemExit(f"no seed_*/ .bnet under {run_dir}")
    print(f"seeds with models: {len(seeds)}")

    print("loading per-seed CANA edge strengths …")
    per_seed, edge_union = collect_edge_values(seeds)
    if not edge_union:
        raise SystemExit("no edges collected")
    print(f"edge union size: {len(edge_union)}")

    entries = build_entries(seeds, per_seed, edge_union)
    by_metric = {m: consensus_table(entries, m) for m in METRICS}
    for m in METRICS:
        print_consensus(METRIC_TITLES[m], by_metric[m], top)

    out_csv = log_dir / f"edge_strength_long_{stamp}.csv"
    write_long_csv(out_csv, entries)
    cons_path = log_dir / f"edge_strength_consensus_{stamp}.csv"
    write_consensus_csv(cons_path, by_metric)

    if do_plot:
        overview = write_overview_strip(
            log_dir / f"edge_strength_strips_{stamp}.png",
            entries,
            by_metric,
            top=top,
        )
        print(f"wrote strip overview: {overview}")
        ee_order = _ee_shared_order(entries, by_metric, seeds)
        heat_all = write_full_heatmaps(
            log_dir / f"edge_strength_heatmaps_all_{stamp}.png",
            entries,
            by_metric,
            seeds,
            order=ee_order,
        )
        print(f"wrote full heatmaps: {heat_all}")
        heat_ee = write_edge_effectiveness_heatmap(
            log_dir / f"edge_strength_heatmap_effectiveness_{stamp}.png",
            entries,
            by_metric,
            seeds,
            order=ee_order,
        )
        print(f"wrote edge-effectiveness heatmap: {heat_ee}")
        pairs = write_metric_pair_scatters(
            log_dir / f"edge_strength_metric_pairs_{stamp}.png",
            entries,
        )
        print(f"wrote metric-pair scatters: {pairs}")
        stdev_pairs = write_metric_stdev_pair_scatters(
            log_dir / f"edge_strength_metric_stdev_pairs_{stamp}.png",
            by_metric,
        )
        print(f"wrote metric-σ scatters: {stdev_pairs}")
        mean_pairs = write_metric_mean_pair_scatters(
            log_dir / f"edge_strength_metric_mean_pairs_{stamp}.png",
            by_metric,
        )
        print(f"wrote metric-mean scatters: {mean_pairs}")
        print(f"\noutputs in {log_dir}")


if __name__ == "__main__":
    main()
