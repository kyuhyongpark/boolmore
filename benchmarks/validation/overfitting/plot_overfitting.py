#!/usr/bin/env python3
"""Plot overfitting train/validation boxplots and score tables from a run folder."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from scipy import stats

HERE = Path(__file__).resolve().parent
# Edit this path to choose which overfitting run to plot.
RUN_DIR = HERE / "runs" / "20261218T202832Z"

# Biology-style condition table: left-side row labels with +/- under each lane.
CONDITIONS = (
    ("real_x_real", "-", "-"),
    ("real_x_scramble_data", "-", "+"),
    ("scramble_x_real", "+", "-"),
    ("scramble_x_scramble", "+", "+"),
)
CONDITION_IDS = [name for name, _graph, _data in CONDITIONS]
CONDITION_MARKS = {
    name: {"Scramble graph": graph, "Scramble data": data}
    for name, graph, data in CONDITIONS
}
CONDITION_ROWS = ("Scramble graph", "Scramble data")
# Color by (scramble graph, scramble data): --, -+, +-, ++.
CONDITION_COLORS = {
    "real_x_real": "#0072B2",
    "real_x_scramble_data": "#E69F00",
    "scramble_x_real": "#009E73",
    "scramble_x_scramble": "#D55E00",
}
# Closer lane spacing, with extra side margin left of the first and right of the last box.
CONDITION_POSITIONS = (1.2, 1.95, 2.7, 3.45)
CONDITION_XLIM = (0.55, 4.05)
BOX_WIDTH = 0.4
# Keep per-seed dots clustered on the box, independent of seed count.
DOT_SPAN = 0.26
DOT_ALPHA = 0.55
BOX_FILL_ALPHA = 0.28
CONTROL_CONDITION = "real_x_real"
# Two-sided Wilcoxon signed-rank, paired by seed against real × real.
PVALUE_TEST = "wilcoxon_signed_rank"
TRAIN_TITLE = "Training score on real/scrambled 80%"
VALID_TITLE = "Validation score on held-out real 20%"


def load_scores(run_dir: Path) -> list[dict[str, str]]:
    """Load ``scores.csv`` from a run directory."""
    path = run_dir / "scores.csv"
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    if not path.is_file():
        raise FileNotFoundError(f"Could not find scores.csv in {run_dir}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No score rows in {path}")
    return rows


def _require_conditions(
    grouped: dict[str, list[tuple[int, float]]],
) -> dict[str, list[tuple[int, float]]]:
    """Sort grouped seed scores and require every plotted condition."""
    for condition in grouped:
        grouped[condition].sort(key=lambda item: item[0])
    missing = [name for name in CONDITION_IDS if name not in grouped]
    if missing:
        raise ValueError(f"scores.csv is missing conditions: {missing}")
    return grouped


def scores_by_condition(
    rows: Sequence[dict[str, str]],
    metric: str,
) -> dict[str, list[tuple[int, float]]]:
    """Group ``(seed, score)`` pairs by condition for one metric."""
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append((int(row["seed"]), float(row[metric])))
    return _require_conditions(grouped)


def percent_of_max(score: float, max_score: float) -> float:
    """Return ``score`` as a percentage of ``max_score``."""
    if max_score == 0:
        raise ValueError("Cannot convert a score to percent when max score is 0")
    return 100.0 * score / max_score


def percents_by_condition(
    rows: Sequence[dict[str, str]],
    score_metric: str,
    max_metric: str,
) -> dict[str, list[tuple[int, float]]]:
    """Group ``(seed, percent of max)`` pairs by condition."""
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(
            (
                int(row["seed"]),
                percent_of_max(float(row[score_metric]), float(row[max_metric])),
            )
        )
    return _require_conditions(grouped)


def write_metric_table(
    path: Path,
    grouped: dict[str, list[tuple[int, float]]],
) -> Path:
    """Write a condition × seed score table with a median column."""
    seeds = sorted({seed for values in grouped.values() for seed, _score in values})
    fieldnames = ["condition", *[f"seed_{seed}" for seed in seeds], "median"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for condition in CONDITION_IDS:
            values = [score for _seed, score in grouped[condition]]
            ordered = sorted(values)
            mid = len(ordered) // 2
            if len(ordered) % 2:
                median = ordered[mid]
            else:
                median = 0.5 * (ordered[mid - 1] + ordered[mid])
            row = {"condition": condition, "median": f"{median:.6g}"}
            by_seed = dict(grouped[condition])
            for seed in seeds:
                row[f"seed_{seed}"] = f"{by_seed[seed]:.6g}"
            writer.writerow(row)
    return path


def format_pvalue(pvalue: float) -> str:
    """Format a p-value for a bracket label."""
    if pvalue < 0.001:
        return f"p={pvalue:.1e}"
    return f"p={pvalue:.3g}"


def paired_condition_scores(
    grouped: dict[str, list[tuple[int, float]]],
    left: str,
    right: str,
) -> tuple[list[float], list[float]]:
    """Return score lists for two conditions, aligned on shared seeds."""
    left_by_seed = dict(grouped[left])
    right_by_seed = dict(grouped[right])
    seeds = sorted(set(left_by_seed) & set(right_by_seed))
    if not seeds:
        raise ValueError(f"No shared seeds between {left} and {right}")
    return (
        [left_by_seed[seed] for seed in seeds],
        [right_by_seed[seed] for seed in seeds],
    )


def compare_against_control(
    grouped: dict[str, list[tuple[int, float]]],
    *,
    metric: str,
) -> list[dict[str, str]]:
    """Paired Wilcoxon tests of each condition against ``real_x_real``."""
    rows: list[dict[str, str]] = []
    for condition in CONDITION_IDS:
        if condition == CONTROL_CONDITION:
            continue
        control_scores, other_scores = paired_condition_scores(
            grouped, CONTROL_CONDITION, condition
        )
        result = stats.wilcoxon(
            control_scores,
            other_scores,
            alternative="two-sided",
            method="auto",
        )
        pvalue = float(result.pvalue)
        rows.append(
            {
                "metric": metric,
                "control": CONTROL_CONDITION,
                "condition": condition,
                "n": str(len(control_scores)),
                "test": PVALUE_TEST,
                "statistic": f"{float(result.statistic):.6g}",
                "pvalue": f"{pvalue:.6g}",
                "label": format_pvalue(pvalue),
            }
        )
    return rows


def write_pvalue_table(path: Path, rows: Sequence[dict[str, str]]) -> Path:
    """Write paired p-values of each condition against real × real."""
    fieldnames = [
        "metric",
        "control",
        "condition",
        "n",
        "test",
        "statistic",
        "pvalue",
        "label",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def draw_boxplot(
    ax: plt.Axes,
    grouped: dict[str, list[tuple[int, float]]],
    *,
    title: str,
    ylabel: str | None,
) -> None:
    """Draw a four-condition box plot with per-seed dots behind the boxes."""
    data = [
        [score for _seed, score in grouped[condition]]
        for condition in CONDITION_IDS
    ]
    for position, condition in zip(CONDITION_POSITIONS, CONDITION_IDS, strict=True):
        values = grouped[condition]
        n = len(values)
        if n == 1:
            xs = [position]
        else:
            xs = [
                position + (i / (n - 1) - 0.5) * DOT_SPAN
                for i in range(n)
            ]
        ys = [score for _seed, score in values]
        ax.scatter(
            xs,
            ys,
            color=CONDITION_COLORS[condition],
            s=22,
            alpha=DOT_ALPHA,
            zorder=1,
        )
    artists = ax.boxplot(
        data,
        positions=CONDITION_POSITIONS,
        widths=BOX_WIDTH,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black", "linewidth": 1.5, "zorder": 3},
        boxprops={"zorder": 2},
        whiskerprops={"zorder": 2},
        capprops={"zorder": 2},
    )
    for index, condition in enumerate(CONDITION_IDS):
        color = CONDITION_COLORS[condition]
        artists["boxes"][index].set_facecolor(to_rgba(color, BOX_FILL_ALPHA))
        artists["boxes"][index].set_edgecolor(color)
        artists["boxes"][index].set_linewidth(1.4)
        artists["boxes"][index].set_zorder(2)
        for whisker in artists["whiskers"][2 * index : 2 * index + 2]:
            whisker.set_color(color)
            whisker.set_linewidth(1.2)
            whisker.set_zorder(2)
        for cap in artists["caps"][2 * index : 2 * index + 2]:
            cap.set_color(color)
            cap.set_linewidth(1.2)
            cap.set_zorder(2)
        artists["medians"][index].set_zorder(3)
    ax.set_title(title)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=2)
    ax.set_xlim(*CONDITION_XLIM)
    ax.set_xticks(CONDITION_POSITIONS)
    ax.tick_params(axis="x", labelbottom=False, length=0)


def annotate_control_brackets(
    ax: plt.Axes,
    comparisons: Sequence[dict[str, str]],
    *,
    set_ylim: bool = True,
    ylim: tuple[float, float] | None = None,
) -> float:
    """Draw nested brackets from real × real to each other condition."""
    positions = dict(zip(CONDITION_IDS, CONDITION_POSITIONS, strict=True))
    x_control = positions[CONTROL_CONDITION]
    ymin, ymax = ylim if ylim is not None else ax.get_ylim()
    span = ymax - ymin if ymax > ymin else 1.0
    bracket_height = 0.028 * span
    bracket_step = 0.11 * span
    y0 = ymax + 0.03 * span
    for index, row in enumerate(comparisons):
        x_other = positions[row["condition"]]
        y = y0 + index * bracket_step
        ax.plot(
            [x_control, x_control, x_other, x_other],
            [y, y + bracket_height, y + bracket_height, y],
            color="black",
            linewidth=1.0,
            clip_on=False,
        )
        ax.text(
            0.5 * (x_control + x_other),
            y + bracket_height,
            row["label"],
            ha="center",
            va="bottom",
            fontsize=8,
            clip_on=False,
        )
    top = y0 + (len(comparisons) - 1) * bracket_step + bracket_height + 0.12 * span
    if set_ylim:
        ax.set_ylim(ymin, top)
    return top


def annotate_condition_table(ax: plt.Axes, *, show_row_labels: bool = True) -> None:
    """Draw biology-style +/- condition labels under a condition axis."""
    ax.set_xlabel("")
    y0 = -0.10
    row_gap = 0.09
    label_x = 0.0
    if show_row_labels:
        # Align the row labels with the left edge of the y-axis title.
        fig = ax.figure
        fig.canvas.draw()
        ylabel_box = ax.yaxis.label.get_window_extent(fig.canvas.get_renderer())
        label_x = ax.transAxes.inverted().transform((ylabel_box.x0, ylabel_box.y0))[0]
    for row_index, row_name in enumerate(CONDITION_ROWS):
        y = y0 - row_index * row_gap
        if show_row_labels:
            ax.text(
                label_x,
                y,
                row_name,
                transform=ax.transAxes,
                ha="left",
                va="center",
                fontsize=9,
                clip_on=False,
            )
        for position, condition in zip(CONDITION_POSITIONS, CONDITION_IDS, strict=True):
            ax.text(
                position,
                y,
                CONDITION_MARKS[condition][row_name],
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                clip_on=False,
            )


def draw_score_panels(
    train_ax: plt.Axes,
    valid_ax: plt.Axes,
    train: dict[str, list[tuple[int, float]]],
    valid: dict[str, list[tuple[int, float]]],
    train_comparisons: Sequence[dict[str, str]],
    valid_comparisons: Sequence[dict[str, str]],
) -> None:
    """Draw training and validation box plots with control-comparison brackets."""
    draw_boxplot(
        train_ax,
        train,
        title=TRAIN_TITLE,
        ylabel="Training score (%)",
    )
    annotate_control_brackets(train_ax, train_comparisons)
    draw_boxplot(
        valid_ax,
        valid,
        title=VALID_TITLE,
        ylabel="Validation score (%)",
    )
    annotate_control_brackets(valid_ax, valid_comparisons)


def plot_boxplots(
    path: Path,
    train: dict[str, list[tuple[int, float]]],
    valid: dict[str, list[tuple[int, float]]],
    train_comparisons: Sequence[dict[str, str]],
    valid_comparisons: Sequence[dict[str, str]],
) -> Path:
    """Write stacked train/validation box plots that share the condition axis."""
    fig, (train_ax, valid_ax) = plt.subplots(
        2,
        1,
        figsize=(7.4, 8.4),
        sharex=True,
    )
    draw_score_panels(
        train_ax,
        valid_ax,
        train,
        valid,
        train_comparisons,
        valid_comparisons,
    )
    fig.subplots_adjust(left=0.18, right=0.98, top=0.94, bottom=0.12, hspace=0.22)
    annotate_condition_table(valid_ax)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return path


def plot_boxplots_side(
    path: Path,
    train: dict[str, list[tuple[int, float]]],
    valid: dict[str, list[tuple[int, float]]],
    train_comparisons: Sequence[dict[str, str]],
    valid_comparisons: Sequence[dict[str, str]],
) -> Path:
    """Write train/validation box plots as left and right subplots."""
    fig, (train_ax, valid_ax) = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.6),
        sharey=True,
    )
    draw_boxplot(
        train_ax,
        train,
        title=TRAIN_TITLE,
        ylabel="Score (%)",
    )
    draw_boxplot(
        valid_ax,
        valid,
        title=VALID_TITLE,
        ylabel=None,
    )
    valid_ax.tick_params(axis="y", labelleft=False, length=0)
    # Freeze the data range so bracket lines do not autoscale one panel at a time.
    train_ax.set_autoscaley_on(False)
    valid_ax.set_autoscaley_on(False)
    data_ylim = train_ax.get_ylim()
    train_top = annotate_control_brackets(
        train_ax, train_comparisons, set_ylim=False, ylim=data_ylim
    )
    valid_top = annotate_control_brackets(
        valid_ax, valid_comparisons, set_ylim=False, ylim=data_ylim
    )
    train_ax.set_ylim(data_ylim[0], max(train_top, valid_top))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.90, bottom=0.18, wspace=0.02)
    annotate_condition_table(train_ax)
    annotate_condition_table(valid_ax, show_row_labels=False)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return path


def plot_run(run_dir: Path) -> dict[str, Path]:
    """Write boxplots and score tables for one overfitting run directory."""
    run_dir = Path(run_dir)
    rows = load_scores(run_dir)
    out = run_dir

    train = scores_by_condition(rows, "train_score")
    valid = scores_by_condition(rows, "valid_score")
    train_pct = percents_by_condition(rows, "train_score", "train_max")
    valid_pct = percents_by_condition(rows, "valid_score", "valid_max")
    train_comparisons = compare_against_control(train_pct, metric="train_percent")
    valid_comparisons = compare_against_control(valid_pct, metric="valid_percent")
    outputs = {
        "plot": plot_boxplots(
            out / "score_boxplots.png",
            train_pct,
            valid_pct,
            train_comparisons,
            valid_comparisons,
        ),
        "plot_side": plot_boxplots_side(
            out / "score_boxplots_side.png",
            train_pct,
            valid_pct,
            train_comparisons,
            valid_comparisons,
        ),
        "train_table": write_metric_table(out / "train_scores.csv", train),
        "valid_table": write_metric_table(out / "valid_scores.csv", valid),
        "pvalues": write_pvalue_table(
            out / "pvalues_vs_real_x_real.csv",
            [*train_comparisons, *valid_comparisons],
        ),
    }
    return outputs


def main() -> None:
    """Plot the run directory set in ``RUN_DIR``."""
    outputs = plot_run(RUN_DIR)
    for path in outputs.values():
        print(path)
    print(outputs["pvalues"].read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
