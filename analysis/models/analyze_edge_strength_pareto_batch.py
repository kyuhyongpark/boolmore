#!/usr/bin/env python3
"""Edge-effectiveness heatmaps for global Pareto models and their seed cohorts.

Sibling of ``analyze_edge_strength_batch.py``. Instead of one best model per
seed, this:

1. Loads every exported ``.bnet`` under ``seed_*/`` (per-seed first fronts from
   ``export_same`` multi-objective runs).
2. Builds the **global** two-score Pareto front across those models
   (maximize ``score`` + ``partial_score`` from each seed's ``*_evals.csv``).
3. For the **global Pareto front** only, writes:
   * full edge-effectiveness heatmap
   * heatmap of volcano-pass edges
     (``|r| ≥ CORR_MIN`` and EE range ≥ ``EE_RANGE_MIN``)
   * EE vs specificity scatter (all edges)
   * EE vs specificity scatter (|r| ≥ ``CORR_MIN``)
   * volcano-ish scatter: ``r`` vs EE range (max−min); same color rule

Specificity per model::

    specificity = MCF7_pct − whole_pct

Heatmap row order is fixed: specific → general (top = high MCF7/partial,
bottom = high whole score). Edge columns (full and volcano-pass heatmaps):
cluster by EE profile across the fixed model order, then stable-sort by
signed Pearson ``r(EE, specificity)`` (anti → pro), so clustering only
breaks equal-``r`` ties. Constant-EE edges are treated as ``r = 0``.

Default batch::

    case_study/breast_cancer/runs/20261209T213513Z

Writes under
``analysis/models/logs/analyze_edge_strength_pareto_batch/<batch_run_id>/``
(time-tagged).

Edit the knobs below, then::

    python boolmore/analysis/models/analyze_edge_strength_pareto_batch.py
"""

from __future__ import annotations

import csv
import importlib.util
import math
import re
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from boolmore.genetic.pareto import score_dominates

# --- edit these to analyze a different batch ---
RUN_DIR = "case_study/breast_cancer/runs/20261209T213513Z"
PLOT = True
CORR_MIN = 0.75  # |r| floor for filtered scatter + volcano / subset heatmap
EE_RANGE_MIN = 0.4  # volcano + subset heatmap: EE range (max−min) ≥ this
# ------------------------------------------------

_SEED_DIR_RE = re.compile(r"^seed_(\d+)$")
_BNET_RE = re.compile(r"^seed_(\d+)_(\d+)_gen(\d+)\.bnet$")


def _load_batch_module():
    """Import sibling script helpers without requiring a package."""
    path = Path(__file__).resolve().with_name("analyze_edge_strength_batch.py")
    name = "analyze_edge_strength_batch"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load sibling module: {path}")
    mod = importlib.util.module_from_spec(spec)
    # dataclasses need the module registered before exec_module.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


batch = _load_batch_module()


@dataclass(frozen=True)
class ExportedModel:
    seed: int
    model_id: int
    generation: int
    bnet_path: Path
    score: float
    max_score: float
    partial_score: float
    partial_max_score: float
    on_global_front: bool = False

    @property
    def stem(self) -> str:
        return self.bnet_path.stem

    @property
    def seed_label(self) -> str:
        return f"seed_{self.seed:03d}"

    @property
    def whole_pct(self) -> float:
        if self.max_score <= 0:
            return float("nan")
        return 100.0 * self.score / self.max_score

    @property
    def mcf7_pct(self) -> float:
        if self.partial_max_score <= 0:
            return float("nan")
        return 100.0 * self.partial_score / self.partial_max_score

    @property
    def specificity(self) -> float:
        """MCF7 pct − whole pct; higher = more cell-line specific."""
        return self.mcf7_pct - self.whole_pct

    def row_label(self) -> str:
        mark = "*" if self.on_global_front else " "
        return f"{self.seed:03d}_{self.model_id}_g{self.generation}{mark}"


@dataclass(frozen=True)
class EdgeCorr:
    edge: str
    r: float
    abs_r: float
    mean_ee: float
    ee_range: float  # max(EE) − min(EE) across models
    ee_std: float
    n_models: int


def order_general_to_specific(
    models: Sequence[ExportedModel],
) -> list[ExportedModel]:
    """High whole score first (general); high MCF7 / partial last (specific)."""
    return sorted(models, key=lambda m: (-m.score, m.partial_score, m.model_id))


def order_specific_to_general(
    models: Sequence[ExportedModel],
) -> list[ExportedModel]:
    """Heatmap rows: specific at top, general at bottom."""
    return list(reversed(order_general_to_specific(models)))


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n != len(ys) or n < 2:
        return float("nan")
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    num = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.fsum((x - mx) ** 2 for x in xs)
    den_y = math.fsum((y - my) ** 2 for y in ys)
    if den_x <= batch._EPS or den_y <= batch._EPS:
        return float("nan")
    return num / math.sqrt(den_x * den_y)


class Tee(batch.Tee):
    pass


def _resolve_run_dir(raw: Path | str) -> Path:
    return batch._resolve_run_dir(raw)


def _load_seed_evals(seed_dir: Path) -> dict[int, dict[str, str]]:
    """Last eval row per model id from ``seed_NNN_evals.csv``."""
    path = seed_dir / f"{seed_dir.name}_evals.csv"
    if not path.is_file():
        return {}
    out: dict[int, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                mid = int(row["id"])
            except (KeyError, ValueError):
                continue
            out[mid] = row
    return out


def discover_exported_models(run_dir: Path) -> list[ExportedModel]:
    """All exported ``seed_*_*_gen*.bnet`` with final dual scores from evals."""
    found: list[ExportedModel] = []
    for child in sorted(run_dir.iterdir()):
        if not child.is_dir():
            continue
        m_dir = _SEED_DIR_RE.match(child.name)
        if not m_dir:
            continue
        seed = int(m_dir.group(1))
        evals = _load_seed_evals(child)
        if not evals:
            print(f"warning: no evals for {child.name}")
            continue
        for bnet in sorted(child.glob("*.bnet")):
            m = _BNET_RE.match(bnet.name)
            if not m:
                continue
            mid = int(m.group(2))
            gen = int(m.group(3))
            row = evals.get(mid)
            if row is None:
                print(f"warning: {bnet.name} id={mid} missing from evals; skip")
                continue
            try:
                score = float(row["score"])
                max_score = float(row["max_score"])
                partial = float(row["partial_score"])
                partial_max = float(row["partial_max_score"])
            except (KeyError, ValueError) as exc:
                print(f"warning: bad scores for {bnet.name}: {exc}; skip")
                continue
            found.append(
                ExportedModel(
                    seed=seed,
                    model_id=mid,
                    generation=gen,
                    bnet_path=bnet,
                    score=score,
                    max_score=max_score,
                    partial_score=partial,
                    partial_max_score=partial_max,
                )
            )
    found.sort(key=lambda m: (m.seed, -m.score, -m.partial_score, m.model_id))
    return found


def global_pareto_mask(models: Sequence[ExportedModel]) -> list[bool]:
    """Maximize score + partial_score; True for non-dominated models."""
    n = len(models)
    if n == 0:
        return []
    mask = [True] * n
    for i, a in enumerate(models):
        for j, b in enumerate(models):
            if i == j:
                continue
            if score_dominates(
                b.score, b.partial_score, a.score, a.partial_score
            ):
                mask[i] = False
                break
    return mask


def select_pareto_seed_cohort(
    models: Sequence[ExportedModel],
) -> tuple[list[ExportedModel], list[ExportedModel], list[int]]:
    """Global front models, then all exports from those models' seeds."""
    mask = global_pareto_mask(models)
    front = [
        ExportedModel(
            seed=m.seed,
            model_id=m.model_id,
            generation=m.generation,
            bnet_path=m.bnet_path,
            score=m.score,
            max_score=m.max_score,
            partial_score=m.partial_score,
            partial_max_score=m.partial_max_score,
            on_global_front=True,
        )
        for m, keep in zip(models, mask)
        if keep
    ]
    front_seeds = sorted({m.seed for m in front})
    front_ids = {(m.seed, m.model_id) for m in front}
    cohort: list[ExportedModel] = []
    for m in models:
        if m.seed not in front_seeds:
            continue
        cohort.append(
            ExportedModel(
                seed=m.seed,
                model_id=m.model_id,
                generation=m.generation,
                bnet_path=m.bnet_path,
                score=m.score,
                max_score=m.max_score,
                partial_score=m.partial_score,
                partial_max_score=m.partial_max_score,
                on_global_front=(m.seed, m.model_id) in front_ids,
            )
        )
    front = order_general_to_specific(front)
    cohort = order_general_to_specific(cohort)
    return front, cohort, front_seeds


def to_seed_refs(models: Sequence[ExportedModel]) -> list[batch.SeedRef]:
    """Map models to sibling SeedRefs (uid in ``seed`` field for row identity)."""
    refs: list[batch.SeedRef] = []
    for uid, m in enumerate(models):
        refs.append(
            batch.SeedRef(seed=uid, bnet_path=m.bnet_path, label=m.row_label())
        )
    return refs


def write_selection_csv(
    path: Path,
    all_models: Sequence[ExportedModel],
    front: Sequence[ExportedModel],
    cohort: Sequence[ExportedModel],
) -> None:
    front_keys = {(m.seed, m.model_id) for m in front}
    cohort_keys = {(m.seed, m.model_id) for m in cohort}
    fields = [
        "seed",
        "model_id",
        "generation",
        "model",
        "score",
        "max_score",
        "whole_pct",
        "partial_score",
        "partial_max_score",
        "mcf7_pct",
        "specificity",
        "on_global_front",
        "in_cohort",
        "path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in all_models:
            key = (m.seed, m.model_id)
            w.writerow(
                {
                    "seed": m.seed,
                    "model_id": m.model_id,
                    "generation": m.generation,
                    "model": m.stem,
                    "score": m.score,
                    "max_score": m.max_score,
                    "whole_pct": m.whole_pct,
                    "partial_score": m.partial_score,
                    "partial_max_score": m.partial_max_score,
                    "mcf7_pct": m.mcf7_pct,
                    "specificity": m.specificity,
                    "on_global_front": key in front_keys,
                    "in_cohort": key in cohort_keys,
                    "path": str(m.bnet_path),
                }
            )
    print(f"wrote selection CSV: {path}")


def _metrics_by_stem(
    models: Sequence[ExportedModel],
    per_uid: dict[int, dict[str, dict[tuple[str, str], float]]],
) -> dict[str, dict[str, dict[tuple[str, str], float]]]:
    """Remap collect_edge_values output from panel uids back to model stems."""
    out: dict[str, dict[str, dict[tuple[str, str], float]]] = {}
    for uid, model in enumerate(models):
        out[model.stem] = per_uid[uid]
    return out


def _panel_edge_union(
    models: Sequence[ExportedModel],
    metrics_by_stem: dict[str, dict[str, dict[tuple[str, str], float]]],
) -> set[tuple[str, str]]:
    union: set[tuple[str, str]] = set()
    for model in models:
        for metric_map in metrics_by_stem[model.stem].values():
            union.update(metric_map)
    return union


def edge_specificity_correlations(
    models: Sequence[ExportedModel],
    lookup: dict[tuple[str, int, str], float],
    edges: Sequence[str],
) -> list[EdgeCorr]:
    """Pearson r between each edge's EE profile and model specificity."""
    specs = [m.specificity for m in models]
    rows: list[EdgeCorr] = []
    for edge in edges:
        ees = [
            lookup.get(("edge_effectiveness", uid, edge), 0.0)
            for uid in range(len(models))
        ]
        r = _pearson(ees, specs)
        if math.isnan(r):
            continue
        ee_min = min(ees)
        ee_max = max(ees)
        rows.append(
            EdgeCorr(
                edge=edge,
                r=r,
                abs_r=abs(r),
                mean_ee=statistics.fmean(ees),
                ee_range=ee_max - ee_min,
                ee_std=statistics.pstdev(ees) if len(ees) > 1 else 0.0,
                n_models=len(models),
            )
        )
    rows.sort(key=lambda c: (-c.abs_r, -c.mean_ee, c.edge))
    return rows


def order_edges_cluster_then_r(
    edges: Sequence[str],
    *,
    lookup: dict[tuple[str, int, str], float],
    n_models: int,
    r_of,
) -> list[str]:
    """Cluster edges by EE profile, then stable-sort by ``r`` (anti → pro).

    Clustering is only a tie-break for equal ``r`` values.
    """
    edge_list = list(edges)
    if len(edge_list) <= 1:
        return edge_list

    def _ee_vec(edge: str) -> list[float]:
        return [
            lookup.get(("edge_effectiveness", uid, edge), 0.0)
            for uid in range(n_models)
        ]

    leaf = batch._cluster_leaf_order([_ee_vec(e) for e in edge_list])
    clustered = [edge_list[j] for j in leaf]
    # Stable sort: equal r keeps cluster-neighbor order.
    return sorted(clustered, key=lambda e: r_of(e))


def write_edge_corr_csv(path: Path, rows: Sequence[EdgeCorr]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "edge",
        "r",
        "abs_r",
        "mean_ee",
        "ee_range",
        "ee_std",
        "n_models",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: getattr(row, k) for k in fields})
    print(f"wrote edge-corr CSV: {path}")


def write_edge_effectiveness_heatmap(
    path: Path,
    *,
    title: str,
    order: tuple[
        dict[tuple[str, int, str], float],
        list[int],
        list[str],
        list[str],
    ],
    band: str = "effective_frac",
    band_values: Sequence[float] | None = None,
    xlabel: str = "edge (mean EE; cluster tie-break over fixed model order)",
    label_edges: bool = False,
    mark_r_sign_boundary: bool = False,
) -> Path:
    """Edge-effectiveness heatmap with fixed model rows (specific → general).

    If ``mark_r_sign_boundary`` and ``band_values`` are set, draws a thick
    vertical separator between anti-correlated (r < 0) and pro-correlated
    (r ≥ 0) edges (expects edges ordered anti → pro).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    lookup, ordered_uids, ordered_labels, ordered_edges = order
    n_models = len(ordered_uids)
    n_edges = len(ordered_edges)
    matrix = np.asarray(
        [
            [
                lookup.get(("edge_effectiveness", uid, edge), 0.0)
                for edge in ordered_edges
            ]
            for uid in ordered_uids
        ],
        dtype=float,
    )
    x = np.arange(n_edges, dtype=float)

    fig_w = max(14.0, 0.38 * n_edges + 4.0) if label_edges else 14.0
    fig_h = max(6.0, 0.22 * max(n_models, 1) + 2.0)
    if label_edges:
        fig_h += 2.8
    fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.22, 1.0], hspace=0.05)
    ax_band = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_band)

    rs: np.ndarray | None = None
    if band == "corr" and band_values is not None:
        rs = np.asarray(list(band_values), dtype=float)
        ax_band.fill_between(x, rs, 0.0, where=(rs >= 0), color="#08519c", alpha=0.35, lw=0)
        ax_band.fill_between(x, rs, 0.0, where=(rs < 0), color="#a50f15", alpha=0.35, lw=0)
        ax_band.plot(x, rs, color="#333333", lw=1.0)
        ax_band.axhline(0.0, color="#888888", lw=0.8, ls="--")
        ax_band.set_ylim(-1.05, 1.05)
        ax_band.set_ylabel("r(EE,\nspecificity)", fontsize=8)
        band_note = "Top: Pearson r(EE, specificity=MCF7%−whole%)."
    else:
        effective_frac = (matrix > batch._EPS).sum(axis=0) / max(n_models, 1)
        ax_band.fill_between(
            x, effective_frac, 0.0, color="#9ecae1", alpha=0.35, lw=0
        )
        ax_band.plot(x, effective_frac, color="#08519c", lw=1.2)
        ax_band.set_ylim(-0.05, 1.05)
        ax_band.set_ylabel("fraction of models\nwith EE > 0", fontsize=8)
        band_note = "Top: fraction of models with EE > 0."

    ax_band.grid(True, axis="y", alpha=0.3)

    zero_cmap = batch._zero_masked_cmap()
    masked = np.ma.masked_where(matrix <= batch._EPS, matrix)
    im = ax.imshow(masked, aspect="auto", cmap=zero_cmap, norm=batch.VALUE_NORM)
    ax.set_xlim(-0.5, n_edges - 0.5)
    ax.set_yticks(range(len(ordered_labels)))
    ax.set_yticklabels(ordered_labels, fontsize=6.5)
    # Rotated ylabel reads bottom → top; arrow matches that direction.
    ax.set_ylabel("model (general → specific)")
    if label_edges:
        ax.set_xticks(range(n_edges))
        ax.set_xticklabels(ordered_edges, rotation=90, fontsize=7, ha="center")
        ax.set_xlabel("")
        # sharex would otherwise mirror labels onto the band.
        ax_band.tick_params(axis="x", which="both", labelbottom=False, bottom=False)
    else:
        ax.set_xticks([])
        ax_band.set_xticks([])
        ax.set_xlabel(xlabel)
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label("edge effectiveness  (charcoal = 0; red→white→blue = (0,1])")

    if mark_r_sign_boundary and rs is not None and n_edges > 0:
        n_anti = int(np.sum(rs < 0.0))
        if 0 < n_anti < n_edges:
            x_sep = n_anti - 0.5
            for a in (ax_band, ax):
                a.axvline(x_sep, color="#111111", lw=2.2, zorder=6)
            # Side labels on the correlation band.
            y_lab = 0.92
            ax_band.text(
                (n_anti - 1) / 2.0,
                y_lab,
                f"anti  (n={n_anti})",
                transform=ax_band.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
                color="#a50f15",
                fontweight="bold",
                clip_on=False,
            )
            ax_band.text(
                n_anti + (n_edges - n_anti - 1) / 2.0,
                y_lab,
                f"pro  (n={n_edges - n_anti})",
                transform=ax_band.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
                color="#08519c",
                fontweight="bold",
                clip_on=False,
            )

    fig.suptitle(
        f"{title}  —  edge effectiveness  ({n_edges} edges)\n"
        "Rows (upward): general → specific.  "
        f"{band_note}  Bottom panel: per-model EE (charcoal = exact 0).",
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_ee_vs_specificity_scatter(
    path: Path,
    *,
    title: str,
    models: Sequence[ExportedModel],
    lookup: dict[tuple[str, int, str], float],
    edges: Sequence[str],
    corr_by_edge: dict[str, EdgeCorr],
    subtitle: str,
) -> Path:
    """Scatter of (specificity, EE) points for selected edges × models.

    Draws a thin OLS trend line per edge, colored by that edge's
    ``r(EE, specificity)``.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    specs = [m.specificity for m in models]
    xs: list[float] = []
    ys: list[float] = []
    cs: list[float] = []
    for uid, model in enumerate(models):
        spec = model.specificity
        for edge in edges:
            xs.append(spec)
            ys.append(lookup.get(("edge_effectiveness", uid, edge), 0.0))
            cs.append(corr_by_edge[edge].r if edge in corr_by_edge else 0.0)

    fig, ax = plt.subplots(figsize=(7.5, 6.2), constrained_layout=True)
    cmap = plt.get_cmap("RdBu")
    if len(models) >= 2 and edges:
        x_line = np.linspace(min(specs), max(specs), 40)
        sx = math.fsum((s - statistics.fmean(specs)) ** 2 for s in specs)
        for edge in edges:
            ys_e = [
                lookup.get(("edge_effectiveness", uid, edge), 0.0)
                for uid in range(len(models))
            ]
            r = corr_by_edge[edge].r if edge in corr_by_edge else 0.0
            color = cmap(0.5 * (r + 1.0))  # map [-1,1] → [0,1]
            if sx <= batch._EPS:
                # Constant specificity: horizontal at mean EE.
                y_mean = statistics.fmean(ys_e)
                ax.plot(
                    x_line,
                    np.full_like(x_line, y_mean),
                    color=color,
                    lw=0.55,
                    alpha=0.28,
                    zorder=1,
                    solid_capstyle="round",
                )
                continue
            # OLS: EE ~ a + b * specificity
            mx = statistics.fmean(specs)
            my = statistics.fmean(ys_e)
            cov = math.fsum(
                (s - mx) * (y - my) for s, y in zip(specs, ys_e)
            )
            b = cov / sx
            a = my - b * mx
            ax.plot(
                x_line,
                a + b * x_line,
                color=color,
                lw=0.55,
                alpha=0.28,
                zorder=1,
                solid_capstyle="round",
            )
    if xs:
        sc = ax.scatter(
            xs,
            ys,
            c=cs,
            cmap="RdBu",
            vmin=-1.0,
            vmax=1.0,
            s=14,
            alpha=0.45,
            linewidths=0,
            zorder=2,
        )
        cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label("r(EE, specificity) of that edge")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("specificity  (MCF7% − whole%)")
    ax.set_ylabel("edge effectiveness")
    ax.set_title(f"{title}\n{subtitle}", fontsize=11)
    ax.grid(True, alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_corr_vs_ee_range_volcano(
    path: Path,
    *,
    title: str,
    corr_rows: Sequence[EdgeCorr],
    corr_min: float,
    ee_range_min: float,
) -> Path:
    """Volcano-ish: x = r(EE, specificity), y = EE range across models.

    Colored edges need both ``|r| ≥ corr_min`` and ``ee_range ≥ ee_range_min``;
    others are gray (weak correlation and/or flat EE).
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 6.4), constrained_layout=True)
    if corr_rows:
        xs = [c.r for c in corr_rows]
        ys = [c.ee_range for c in corr_rows]
        colored = [
            c.abs_r >= corr_min and c.ee_range >= ee_range_min for c in corr_rows
        ]
        n_colored = sum(colored)
        ax.scatter(
            [x for x, s in zip(xs, colored) if not s],
            [y for y, s in zip(ys, colored) if not s],
            c="#bbbbbb",
            s=22,
            alpha=0.55,
            linewidths=0,
            zorder=2,
            label="below thresholds",
        )
        xs_s = [x for x, s in zip(xs, colored) if s]
        ys_s = [y for y, s in zip(ys, colored) if s]
        if xs_s:
            sc = ax.scatter(
                xs_s,
                ys_s,
                c=xs_s,
                cmap="RdBu",
                vmin=-1.0,
                vmax=1.0,
                s=36,
                alpha=0.85,
                linewidths=0.4,
                edgecolors="#333333",
                zorder=3,
                label=(
                    f"|r|≥{corr_min:g} & EE range≥{ee_range_min:g}  "
                    f"(n={n_colored})"
                ),
            )
            cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
            cbar.set_label("r(EE, specificity)")

        ax.axvline(0.0, color="#888888", lw=0.8, ls="--", zorder=1)
        ax.axvline(-corr_min, color="#a50f15", lw=0.7, ls=":", alpha=0.7, zorder=1)
        ax.axvline(corr_min, color="#08519c", lw=0.7, ls=":", alpha=0.7, zorder=1)
        ax.axhline(
            ee_range_min, color="#555555", lw=0.8, ls=":", alpha=0.8, zorder=1
        )
        ax.legend(loc="upper center", fontsize=8, framealpha=0.9)

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(bottom=-0.02)
    ax.set_xlabel("r(EE, specificity)")
    ax.set_ylabel("EE range  (max − min across models)")
    ax.set_title(
        f"{title}\n"
        f"volcano: correlation vs EE change  "
        f"(n={len(corr_rows)}; |r|≥{corr_min:g}, "
        f"EE range≥{ee_range_min:g})",
        fontsize=11,
    )
    ax.grid(True, alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_panel_figures(
    *,
    log_dir: Path,
    stamp: str,
    tag: str,
    title: str,
    models: Sequence[ExportedModel],
    metrics_by_stem: dict[str, dict[str, dict[tuple[str, str], float]]],
    corr_min: float,
    ee_range_min: float,
) -> None:
    """Write full EE heatmap + specificity-correlation / volcano figures."""
    if not models:
        print(f"skip panel {tag!r}: no models")
        return
    models = order_specific_to_general(models)
    refs = to_seed_refs(models)
    per_uid = {uid: metrics_by_stem[m.stem] for uid, m in enumerate(models)}
    edge_union = _panel_edge_union(models, metrics_by_stem)
    entries = batch.build_entries(refs, per_uid, edge_union)
    by_metric = {m: batch.consensus_table(entries, m) for m in batch.METRICS}
    print(
        f"\n--- panel {tag}: {title} "
        f"({len(models)} models, {len(edge_union)} edges) ---"
    )
    for m in models:
        print(
            f"  {m.row_label()}  whole%={m.whole_pct:.2f}  "
            f"MCF7%={m.mcf7_pct:.2f}  spec={m.specificity:.2f}"
        )

    lookup = {(e.metric, e.seed, e.edge): e.value for e in entries}
    uids = [s.seed for s in refs]
    labels = [s.label for s in refs]
    all_edges = [r.edge for r in by_metric[batch.METRICS[0]]]

    corr_rows = edge_specificity_correlations(models, lookup, all_edges)
    write_edge_corr_csv(
        log_dir / f"edge_specificity_corr_{tag}_{stamp}.csv", corr_rows
    )
    corr_by_edge = {c.edge: c for c in corr_rows}
    volcano_rows = [
        c
        for c in corr_rows
        if c.abs_r >= corr_min and c.ee_range >= ee_range_min
    ]
    print(
        f"  edges with finite r: {len(corr_rows)}/{len(all_edges)}; "
        f"CORR_MIN={corr_min:g}  EE_RANGE_MIN={ee_range_min:g}; "
        f"volcano-pass={len(volcano_rows)}"
    )
    if corr_rows:
        print(
            f"  strongest |r|: {corr_rows[0].edge}  "
            f"r={corr_rows[0].r:+.3f}"
        )

    def _r_of(edge: str) -> float:
        row = corr_by_edge.get(edge)
        return 0.0 if row is None else row.r

    # Cluster by EE profile, then stable-sort by r (anti → pro).
    all_edges_by_r = order_edges_cluster_then_r(
        all_edges,
        lookup=lookup,
        n_models=len(models),
        r_of=_r_of,
    )
    all_rs = [_r_of(e) for e in all_edges_by_r]
    n_r_ties = len(all_edges) - len({round(_r_of(e), 12) for e in all_edges})
    print(
        f"  edge order: cluster EE profiles → stable-sort by r; "
        f"approx equal-r edges for tie-break: {max(n_r_ties, 0)}"
    )
    heat_ee = write_edge_effectiveness_heatmap(
        log_dir / f"edge_strength_heatmap_effectiveness_{tag}_{stamp}.png",
        title=title,
        order=(lookup, uids, labels, all_edges_by_r),
        band="corr",
        band_values=all_rs,
        xlabel="edge (cluster EE, then r anti→pro; cluster breaks equal r)",
    )
    print(f"wrote full EE heatmap ({tag}): {heat_ee}")

    volcano_edge_names = [c.edge for c in volcano_rows]
    volcano_edges = order_edges_cluster_then_r(
        volcano_edge_names,
        lookup=lookup,
        n_models=len(models),
        r_of=_r_of,
    )
    volcano_rs = [_r_of(e) for e in volcano_edges]
    if volcano_edges:
        heat_corr = write_edge_effectiveness_heatmap(
            log_dir
            / f"edge_strength_heatmap_effectiveness_corr_{tag}_{stamp}.png",
            title=(
                f"{title}  |  volcano-pass "
                f"(|r|≥{corr_min:g}, EE range≥{ee_range_min:g}; "
                f"n={len(volcano_edges)})"
            ),
            order=(lookup, uids, labels, volcano_edges),
            band="corr",
            band_values=volcano_rs,
            xlabel="edge (cluster EE, then r anti→pro; cluster breaks equal r)",
            label_edges=True,
            mark_r_sign_boundary=True,
        )
        print(f"wrote volcano-pass EE heatmap ({tag}): {heat_corr}")
    else:
        print(f"warning: no volcano-pass edges for panel {tag}")

    sc_all = write_ee_vs_specificity_scatter(
        log_dir / f"edge_ee_vs_specificity_all_{tag}_{stamp}.png",
        title=title,
        models=models,
        lookup=lookup,
        edges=all_edges_by_r,
        corr_by_edge=corr_by_edge,
        subtitle=(
            f"all edges × models  (n_edges={len(all_edges)}, "
            f"n_points={len(all_edges) * len(models)}; "
            f"edges: cluster then r anti→pro)"
        ),
    )
    print(f"wrote all-edge EE vs specificity scatter ({tag}): {sc_all}")

    filtered = [c.edge for c in corr_rows if c.abs_r >= corr_min]
    sc_filt = write_ee_vs_specificity_scatter(
        log_dir / f"edge_ee_vs_specificity_corr_{tag}_{stamp}.png",
        title=title,
        models=models,
        lookup=lookup,
        edges=filtered,
        corr_by_edge=corr_by_edge,
        subtitle=(
            f"edges with |r| ≥ {corr_min:g}  "
            f"(n_edges={len(filtered)}, "
            f"n_points={len(filtered) * len(models)})"
        ),
    )
    print(f"wrote filtered EE vs specificity scatter ({tag}): {sc_filt}")

    print(
        f"  volcano color: |r|≥{corr_min:g} & EE range≥{ee_range_min:g} "
        f"→ n={len(volcano_rows)}"
    )
    volcano = write_corr_vs_ee_range_volcano(
        log_dir / f"edge_corr_vs_ee_range_volcano_{tag}_{stamp}.png",
        title=title,
        corr_rows=corr_rows,
        corr_min=corr_min,
        ee_range_min=ee_range_min,
    )
    print(f"wrote corr vs EE-range volcano ({tag}): {volcano}")


def main() -> None:
    run_dir = _resolve_run_dir(RUN_DIR)
    do_plot = PLOT

    log_dir = (
        Path(__file__).resolve().parent
        / "logs"
        / "analyze_edge_strength_pareto_batch"
        / run_dir.name
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"analyze_edge_strength_pareto_batch_{stamp}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"run_dir: {run_dir}")
    print(f"log:     {log_path}")
    print("specificity = MCF7% − whole%")
    print(
        "heatmap row order: specific → general  "
        "(top = MCF7/partial high, bottom = whole score high)"
    )
    print(
        "heatmap edges: cluster by EE profile, then stable-sort by "
        "r(EE, specificity) anti → pro (cluster = equal-r tie-break)"
    )
    print(
        f"filtered scatter: |r| ≥ {CORR_MIN}; "
        f"volcano + subset heatmap: |r|≥{CORR_MIN} & EE range≥{EE_RANGE_MIN}"
    )

    all_models = discover_exported_models(run_dir)
    if not all_models:
        raise SystemExit(f"no exported seed_*/ .bnet under {run_dir}")
    print(f"exported models: {len(all_models)}")

    front, cohort, front_seeds = select_pareto_seed_cohort(all_models)
    if not front:
        raise SystemExit("global Pareto front is empty")
    print(
        f"global Pareto front: {len(front)} models "
        f"across seeds {front_seeds}"
    )
    for m in front:
        print(
            f"  {m.seed_label}  {m.stem}  "
            f"whole%={m.whole_pct:.2f}  MCF7%={m.mcf7_pct:.2f}  "
            f"spec={m.specificity:.2f}"
        )
    print(
        f"cohort (all models in those seeds): {len(cohort)} "
        f"(* = on global front)"
    )
    for m in cohort:
        print(
            f"  {m.row_label()}  whole%={m.whole_pct:.2f}  "
            f"MCF7%={m.mcf7_pct:.2f}  spec={m.specificity:.2f}"
        )

    write_selection_csv(
        log_dir / f"pareto_selection_{stamp}.csv",
        all_models,
        front,
        cohort,
    )

    # Load CANA only for global-front models (plots are front-only).
    front_refs = to_seed_refs(front)
    print("loading per-model CANA edge strengths (front only) …")
    per_uid, edge_union = batch.collect_edge_values(front_refs)
    if not edge_union:
        raise SystemExit("no edges collected")
    print(f"front edge union size: {len(edge_union)}")
    metrics_by_stem = _metrics_by_stem(front, per_uid)

    if do_plot:
        write_panel_figures(
            log_dir=log_dir,
            stamp=stamp,
            tag="front",
            title=f"global Pareto front ({len(front)} models)",
            models=list(front),
            metrics_by_stem=metrics_by_stem,
            corr_min=CORR_MIN,
            ee_range_min=EE_RANGE_MIN,
        )

        print(f"\noutputs in {log_dir}")
        print(
            "front only: full EE heatmap + volcano-pass EE heatmap + "
            "EE-vs-specificity scatters (all, |r|≥CORR_MIN) + "
            "corr-vs-EE-range volcano"
        )

    log_file.close()
    sys.stdout = sys.__stdout__


if __name__ == "__main__":
    main()



