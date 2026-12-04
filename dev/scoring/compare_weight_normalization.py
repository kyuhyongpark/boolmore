# %% [markdown]
# Imported vs provenance-triple weights
#
# For a GA batch run folder, take each seed's **best** exported model,
# predict once, then score twice on the same predictions:
#
# - **as_is** — CSV `Weight` column as stored in the run's `data.csv`
# - **normalized** — `weight_mode="provenance_triple"` (absolute → 1;
#   comparative rows share the remaining provenance budget evenly)
#
# Metrics per model:
#
# - **score** — hierarchy-adjusted total (`Σ item.score`)
# - **flat_score** — `Σ weight × agreement`
# - **agreement** — `Σ agreement` (unweighted; should match across modes)
#
# Max score (`Σ weight`) is printed (constant within each weight mode) but not
# plotted. Saves a 2×3 figure: value scatters on the first row, rank scatters
# on the second (rank 1 = best). Outputs under
# `dev/scoring/logs/compare_weight_normalization/<run_id>/`.

# %%
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from boolmore.evaluation.score import EvaluationItemScore, get_model_score
from boolmore.inference.asp_backend import ensure_asp_backend
from boolmore.io.load import load_json_config, load_model
from boolmore.io.nav import import_NAV_exps
from boolmore.io.paths import project_root
from boolmore.run_setup import _nav_column_kwargs, build_evaluator

# %% [markdown]
# ## Config

# %%
REPO = project_root()
RUN = REPO / "case_study/breast_cancer/runs/20261123T163416Z"
CONFIG = RUN / "config.json"

# Optional: limit work while iterating. `None` = every seed in summary.csv.
MAX_SEEDS: int | None = None
SEED_FILTER: set[int] | None = None  # e.g. {0, 4, 6}

OUT_DIR = (
    Path(__file__).resolve().parent
    / "logs"
    / "compare_weight_normalization"
    / RUN.name
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"run: {RUN}")
print(f"out: {OUT_DIR}")

# %% [markdown]
# ## Load run summary + experiments (both weight modes)

# %%
ensure_asp_backend()

summary = pd.read_csv(RUN / "summary.csv")
if SEED_FILTER is not None:
    summary = summary[summary["seed"].isin(SEED_FILTER)].copy()
if MAX_SEEDS is not None:
    summary = summary.head(MAX_SEEDS).copy()
summary = summary.sort_values("seed").reset_index(drop=True)
print(f"seeds to score: {len(summary)}")
print(summary[["seed", "score", "max_score", "pct", "best_model"]].to_string(index=False))

config = load_json_config(CONFIG)
evaluator = build_evaluator(config, verbose=True)
assert evaluator.run_type == "NAV"
exps_as_is = evaluator.experiments

# Import normalized weights from a temp copy so the run folder is untouched.
nav_kwargs = _nav_column_kwargs(config)
with tempfile.TemporaryDirectory() as tmp:
    tmp_data = Path(tmp) / "data.csv"
    shutil.copy2(RUN / "data.csv", tmp_data)
    exps_norm = import_NAV_exps(
        tmp_data,
        node_names=list(evaluator.base.primes),
        weight_mode="provenance_triple",
        **nav_kwargs,
    )

assert len(exps_as_is) == len(exps_norm)
assert [e.id for e in exps_as_is] == [e.id for e in exps_norm]

n_triples = len(
    {(exp.context, exp.intervention, exp.observed) for exp in exps_as_is}
)
provenance_header = (config.get("nav_columns") or {}).get("provenance", "Provenance")
data_df = pd.read_csv(RUN / "data.csv")
if provenance_header not in data_df.columns:
    raise KeyError(
        f"Provenance column {provenance_header!r} missing from {RUN / 'data.csv'}"
    )
n_provenance = int(data_df[provenance_header].nunique(dropna=False))

print(f"distinct provenance: {n_provenance}")
print(f"distinct (context, intervention, observed) triples: {n_triples}")
print(
    f"weight totals: as_is={sum(e.weight for e in exps_as_is):.4g}  "
    f"normalized={sum(e.weight for e in exps_norm):.4g}"
)

# %% [markdown]
# ## Helpers


# %%
def totals(items: list[EvaluationItemScore]) -> dict[str, float]:
    """Hierarchy score, flat score, and unweighted agreement sum."""
    max_score, score = get_model_score(items)
    flat_score = sum(item.weight * item.agreement for item in items)
    agreement = sum(item.agreement for item in items)
    return {
        "max_score": max_score,
        "score": score,
        "flat_score": flat_score,
        "agreement": agreement,
    }


def average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based average ranks; higher value → better (lower) rank."""
    order = np.argsort(-values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def score_both(model) -> tuple[list[EvaluationItemScore], list[EvaluationItemScore]]:
    """Predict once; score with as-is and normalized experiment weights."""
    predictions = evaluator.prediction_fn(model.primes, exps_as_is)
    items_as_is = evaluator.score_fn(exps_as_is, predictions)
    items_norm = evaluator.score_fn(exps_norm, predictions)
    return items_as_is, items_norm


# %% [markdown]
# ## Re-score each seed's best model

# %%
rows: list[dict] = []

for _, seed_row in summary.iterrows():
    seed = int(seed_row["seed"])
    best_rel = str(seed_row["best_model"])
    stem = Path(best_rel).stem
    seed_dir = RUN / f"seed_{seed:03d}"
    model_path = seed_dir / f"{stem}.pkl"
    if not model_path.exists():
        model_path = seed_dir / f"{stem}.bnet"

    print(f"\n=== seed {seed:03d}  {stem} ===")
    model = load_model(model_path)
    t0 = perf_counter()
    items_as_is, items_norm = score_both(model)
    elapsed = perf_counter() - t0

    tot_as_is = totals(items_as_is)
    tot_norm = totals(items_norm)
    as_is_pct = 100.0 * tot_as_is["score"] / tot_as_is["max_score"]
    as_is_flat_pct = 100.0 * tot_as_is["flat_score"] / tot_as_is["max_score"]
    norm_pct = 100.0 * tot_norm["score"] / tot_norm["max_score"]
    norm_flat_pct = 100.0 * tot_norm["flat_score"] / tot_norm["max_score"]
    print(
        f"  as_is:      score={tot_as_is['score']:.4f} ({as_is_pct:.2f}%)  "
        f"flat={tot_as_is['flat_score']:.4f} ({as_is_flat_pct:.2f}%)  "
        f"agree={tot_as_is['agreement']:.4f}"
    )
    print(
        f"  normalized: score={tot_norm['score']:.4f} ({norm_pct:.2f}%)  "
        f"flat={tot_norm['flat_score']:.4f} ({norm_flat_pct:.2f}%)  "
        f"agree={tot_norm['agreement']:.4f}"
    )
    print(f"  elapsed {elapsed:.2f}s")

    rows.append(
        {
            "seed": seed,
            "model": stem,
            "summary_score": float(seed_row["score"]),
            "as_is_score": tot_as_is["score"],
            "as_is_flat_score": tot_as_is["flat_score"],
            "as_is_agreement": tot_as_is["agreement"],
            "as_is_max_score": tot_as_is["max_score"],
            "as_is_pct": as_is_pct,
            "as_is_flat_pct": as_is_flat_pct,
            "norm_score": tot_norm["score"],
            "norm_flat_score": tot_norm["flat_score"],
            "norm_agreement": tot_norm["agreement"],
            "norm_max_score": tot_norm["max_score"],
            "norm_pct": norm_pct,
            "norm_flat_pct": norm_flat_pct,
            "elapsed_s": elapsed,
        }
    )

compare = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)

for metric in ("score", "flat_score", "agreement"):
    compare[f"rank_as_is_{metric}"] = average_ranks(
        compare[f"as_is_{metric}"].to_numpy(dtype=float)
    )
    compare[f"rank_norm_{metric}"] = average_ranks(
        compare[f"norm_{metric}"].to_numpy(dtype=float)
    )

compare_path = OUT_DIR / "seed_score_compare.csv"
compare.to_csv(compare_path, index=False)
print(f"\nwrote {compare_path}")

# %% [markdown]
# ## Summary

# %%
print("=== max score (Σ weight; constant across models) ===")
print(
    f"as_is={compare['as_is_max_score'].iloc[0]:.6g}  "
    f"normalized={compare['norm_max_score'].iloc[0]:.6g}"
)

print("\n=== per-seed totals ===")
print(
    compare[
        [
            "seed",
            "as_is_score",
            "as_is_pct",
            "norm_score",
            "norm_pct",
            "as_is_flat_score",
            "as_is_flat_pct",
            "norm_flat_score",
            "norm_flat_pct",
            "as_is_agreement",
            "norm_agreement",
        ]
    ]
    .round(4)
    .to_string(index=False)
)

print("\n=== aggregate ===")
print(
    f"hierarchy %: mean as_is={compare['as_is_pct'].mean():.2f}  "
    f"normalized={compare['norm_pct'].mean():.2f}  "
    f"mean Δpct={((compare['norm_pct'] - compare['as_is_pct']).mean()):+.2f}"
)
print(
    f"flat %:      mean as_is={compare['as_is_flat_pct'].mean():.2f}  "
    f"normalized={compare['norm_flat_pct'].mean():.2f}  "
    f"mean Δpct={((compare['norm_flat_pct'] - compare['as_is_flat_pct']).mean()):+.2f}"
)
for metric, label in [
    ("score", "hierarchy score"),
    ("flat_score", "flat score"),
    ("agreement", "agreement Σ"),
]:
    delta = compare[f"norm_{metric}"] - compare[f"as_is_{metric}"]
    rank_delta = compare[f"rank_norm_{metric}"] - compare[f"rank_as_is_{metric}"]
    print(
        f"{label}: mean Δ={delta.mean():+.4f}  "
        f"mean |Δrank|={rank_delta.abs().mean():.3f}"
    )

# %% [markdown]
# ## Plots
#
# Row 1: as-is vs normalized values. Row 2: corresponding ranks.

# %%
metrics = [
    ("score", "Hierarchy score"),
    ("flat_score", "Flat score"),
    ("agreement", "Agreement Σ"),
]

fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.0))

for col, (metric, title) in enumerate(metrics):
    x = compare[f"as_is_{metric}"].to_numpy(dtype=float)
    y = compare[f"norm_{metric}"].to_numpy(dtype=float)
    rx = compare[f"rank_as_is_{metric}"].to_numpy(dtype=float)
    ry = compare[f"rank_norm_{metric}"].to_numpy(dtype=float)

    ax = axes[0, col]
    ax.scatter(x, y, s=36, c="#1f4e79", zorder=3)
    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    pad = 0.02 * (hi - lo if hi > lo else 1.0)
    lims = [lo - pad, hi + pad]
    ax.plot(lims, lims, color="0.6", lw=1, ls="--", zorder=2)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("as-is (imported weights)")
    ax.set_ylabel("normalized (provenance triples)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")

    ax = axes[1, col]
    ax.scatter(rx, ry, s=36, c="#2a6f6f", zorder=3)
    n = len(compare)
    rlims = [0.5, n + 0.5]
    ax.plot(rlims, rlims, color="0.6", lw=1, ls="--", zorder=2)
    ax.set_xlim(rlims)
    ax.set_ylim(rlims)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel("as-is rank (1 = best)")
    ax.set_ylabel("normalized rank (1 = best)")
    ax.set_title(f"{title} rank")
    ax.set_aspect("equal", adjustable="box")

fig.suptitle(f"Weight normalization — {RUN.name}  (n={len(compare)})", fontsize=12)
fig.tight_layout()
fig_path = OUT_DIR / "compare_weight_normalization.png"
fig.savefig(fig_path, dpi=140)
plt.close(fig)
print(f"wrote {fig_path}")

# %% [markdown]
# ## Manifest

# %%
manifest = {
    "run": str(RUN),
    "config": str(CONFIG),
    "n_seeds": int(len(compare)),
    "seeds": compare["seed"].tolist(),
    "n_provenance": n_provenance,
    "n_triples": n_triples,
    "weight_total_as_is": float(sum(e.weight for e in exps_as_is)),
    "weight_total_normalized": float(sum(e.weight for e in exps_norm)),
    "max_score_as_is": float(compare["as_is_max_score"].iloc[0]),
    "max_score_normalized": float(compare["norm_max_score"].iloc[0]),
    "mean_delta_score": float(
        (compare["norm_score"] - compare["as_is_score"]).mean()
    ),
    "mean_delta_flat_score": float(
        (compare["norm_flat_score"] - compare["as_is_flat_score"]).mean()
    ),
    "mean_abs_delta_rank_score": float(
        (compare["rank_norm_score"] - compare["rank_as_is_score"]).abs().mean()
    ),
    "outputs": {
        "seed_score_compare": str(compare_path),
        "figure": str(fig_path),
    },
}
manifest_path = OUT_DIR / "manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"wrote {manifest_path}")
