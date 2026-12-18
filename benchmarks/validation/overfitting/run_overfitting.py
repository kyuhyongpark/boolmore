#!/usr/bin/env python3
"""Run the four overfitting conditions over seeded train/validation splits."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import shutil
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import scramble  # noqa: E402
from boolmore.batch_summary import collect_seed_summaries  # noqa: E402
from boolmore.io.load import load_json_config, load_model  # noqa: E402
from boolmore.run_setup import build_evaluator  # noqa: E402
from boolmore.runner import run_batch  # noqa: E402

ROOT = scramble.ROOT
DEFAULT_RUNS_ROOT = HERE / "runs"
DEFAULT_N_SEEDS = 30
DEFAULT_CORE = 4
CONDITIONS = (
    ("real_x_real", "real", "train_real"),
    ("real_x_scramble_data", "real", "train_scrambled"),
    ("scramble_x_real", "scramble", "train_real"),
    ("scramble_x_scramble", "scramble", "train_scrambled"),
)
SCORE_FIELDS = (
    "seed",
    "condition",
    "train_score",
    "train_max",
    "valid_score",
    "valid_max",
    "best_model",
)


def utc_stamp() -> str:
    """Return a UTC timestamp folder name."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, payload: dict) -> None:
    """Write indented JSON."""
    path.write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")


def copy_model_pair(src: Path, dest_stem: Path) -> None:
    """Copy or rewrite a model as ``.bnet`` and ``.pkl`` beside ``dest_stem``."""
    model = load_model(src)
    scramble.write_model(model, dest_stem, header=model.info())


def clamp_ga_parameters(parameters: dict) -> dict:
    """Keep ``keep`` / ``mix`` compatible with a possibly reduced ``per_iter``."""
    params = dict(parameters)
    per_iter = int(params["per_iter"])
    keep = int(params.get("keep", 1))
    mix = int(params.get("mix", 0))
    if keep > per_iter:
        keep = per_iter
    if mix > keep:
        mix = keep
    if mix > per_iter:
        mix = per_iter
    params["keep"] = keep
    params["mix"] = mix
    return params


def prepare_seed_assets(
    seed: int,
    seed_dir: Path,
    *,
    base_path: Path = scramble.DEFAULT_BASE,
    config_path: Path = scramble.DEFAULT_CONFIG,
    data_path: Path = scramble.DEFAULT_DATA,
    n_swaps: int | None = None,
) -> dict:
    """Write split CSVs, scrambled assets, and per-condition configs for one seed."""
    seed_dir.mkdir(parents=True, exist_ok=True)
    config = load_json_config(config_path)
    fieldnames, rows = scramble.read_csv_rows(data_path)

    split_rng = random.Random(seed)
    train_rows, valid_rows, split_stats = scramble.split_train_valid_rows(
        rows, split_rng
    )
    data_rng = random.Random(seed)
    train_scrambled_rows, data_stats = scramble.scramble_data_rows(
        train_rows, data_rng
    )

    train_real_path = seed_dir / "train_real.csv"
    train_scrambled_path = seed_dir / "train_scrambled.csv"
    valid_real_path = seed_dir / "valid_real.csv"
    scramble.write_csv_rows(train_real_path, fieldnames, train_rows)
    scramble.write_csv_rows(train_scrambled_path, fieldnames, train_scrambled_rows)
    scramble.write_csv_rows(valid_real_path, fieldnames, valid_rows)

    real_stem = seed_dir / "real_base"
    copy_model_pair(base_path, real_stem)

    scrambled_model, scrambled_constraints, swap_stats, _edges = scramble.scramble_model(
        seed=seed,
        base_path=base_path,
        config_path=config_path,
        n_swaps=n_swaps,
    )
    scrambled_stem = seed_dir / "scrambled_base"
    scramble.write_model(
        scrambled_model,
        scrambled_stem,
        header=(
            f"# scrambled breast-cancer base model seed={seed} "
            f"swaps={swap_stats['n_swaps']}"
        ),
    )

    real_config = copy.deepcopy(config)
    real_config["base"] = scramble.relative_to_root(real_stem.with_suffix(".pkl"))
    real_config["start"] = real_config["base"]
    real_config["data"] = scramble.relative_to_root(train_real_path)

    scrambled_config = copy.deepcopy(config)
    scrambled_config["base"] = scramble.relative_to_root(
        scrambled_stem.with_suffix(".pkl")
    )
    scrambled_config["start"] = scrambled_config["base"]
    scrambled_config["data"] = scramble.relative_to_root(train_scrambled_path)
    scrambled_config["constraints"] = scrambled_constraints

    write_json(seed_dir / "real_config.json", real_config)
    write_json(seed_dir / "scrambled_config.json", scrambled_config)

    data_paths = {
        "train_real": train_real_path,
        "train_scrambled": train_scrambled_path,
    }
    base_paths = {
        "real": real_stem.with_suffix(".pkl"),
        "scramble": scrambled_stem.with_suffix(".pkl"),
    }
    constraints = {
        "real": config["constraints"],
        "scramble": scrambled_constraints,
    }
    configs_dir = seed_dir / "configs"
    configs_dir.mkdir(exist_ok=True)
    condition_configs: dict[str, Path] = {}
    for name, graph_key, data_key in CONDITIONS:
        condition_config = copy.deepcopy(config)
        condition_config["base"] = scramble.relative_to_root(base_paths[graph_key])
        condition_config["start"] = condition_config["base"]
        condition_config["data"] = scramble.relative_to_root(data_paths[data_key])
        condition_config["constraints"] = copy.deepcopy(constraints[graph_key])
        config_out = configs_dir / f"{name}.json"
        write_json(config_out, condition_config)
        condition_configs[name] = config_out

    split_payload = {
        "seed": seed,
        "train_ids": [row["id"] for row in train_rows],
        "valid_ids": [row["id"] for row in valid_rows],
        **split_stats,
        **data_stats,
        **swap_stats,
    }
    write_json(seed_dir / "split.json", split_payload)
    return {
        "seed_dir": seed_dir,
        "valid_real": valid_real_path,
        "condition_configs": condition_configs,
        "split": split_payload,
    }


def score_best_on_validation(
    *,
    batch_dir: Path,
    seed: int,
    valid_path: Path,
) -> dict:
    """Score the batch best model on the held-out real validation CSV."""
    summaries = collect_seed_summaries(batch_dir, warn=False)
    if not summaries:
        raise RuntimeError(f"No seed summary found in {batch_dir}")
    summary = summaries[0]
    if not summary.best_model:
        raise RuntimeError(f"No best model exported in {batch_dir}")

    config = load_json_config(batch_dir / "config.json")
    config["data"] = str(valid_path.resolve())
    config["base"] = str((batch_dir / "base.pkl").resolve())
    evaluator = build_evaluator(config, verbose=False)

    base = load_model(batch_dir / "base.pkl")
    best_path = batch_dir / f"seed_{seed:03d}" / summary.best_model
    best_model = load_model(best_path, base=base)
    result = evaluator.evaluate(best_model, detail=False)
    return {
        "train_score": summary.score,
        "train_max": summary.max_score,
        "valid_score": result.score,
        "valid_max": result.max_score,
        "best_model": str(best_path.relative_to(batch_dir)),
    }


def write_scores_csv(path: Path, rows: Sequence[dict]) -> None:
    """Write the overfitting score table."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SCORE_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def run_overfitting(
    *,
    seeds: Sequence[int],
    core: int = DEFAULT_CORE,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    run_name: str | None = None,
    total_iter: int | None = None,
    per_iter: int | None = None,
    keep: int | None = None,
    mix: int | None = None,
    n_swaps: int | None = None,
    skip_ga: bool = False,
) -> Path:
    """Prepare per-seed assets and optionally run the four GA conditions."""
    runs_root.mkdir(parents=True, exist_ok=True)
    batch_name = run_name if run_name is not None else utc_stamp()
    run_dir = runs_root / batch_name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    source_config = load_json_config(scramble.DEFAULT_CONFIG)
    parameters = dict(source_config["parameters"])
    if total_iter is not None:
        parameters["total_iter"] = total_iter
    if per_iter is not None:
        parameters["per_iter"] = per_iter
    if keep is not None:
        parameters["keep"] = keep
    if mix is not None:
        parameters["mix"] = mix
    parameters = clamp_ga_parameters(parameters)

    meta = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "core": core,
        "parameters": parameters,
        "conditions": [name for name, _, _ in CONDITIONS],
        "skip_ga": skip_ga,
        "n_swaps": n_swaps,
    }
    write_json(run_dir / "run_meta.json", meta)

    score_rows: list[dict] = []
    for seed in seeds:
        seed_dir = run_dir / f"seed_{seed:03d}"
        assets = prepare_seed_assets(seed, seed_dir, n_swaps=n_swaps)
        if skip_ga:
            continue
        for condition, _graph, _data in CONDITIONS:
            print(f"\n=== seed={seed} condition={condition} ===\n")
            batch_dir = run_batch(
                assets["condition_configs"][condition],
                seeds=[seed],
                core=core,
                run_name=condition,
                runs_root=seed_dir,
                parameter_overrides=parameters,
            )
            scored = score_best_on_validation(
                batch_dir=batch_dir,
                seed=seed,
                valid_path=assets["valid_real"],
            )
            score_rows.append(
                {
                    "seed": seed,
                    "condition": condition,
                    **scored,
                }
            )
            write_scores_csv(run_dir / "scores.csv", score_rows)

    if score_rows:
        write_scores_csv(run_dir / "scores.csv", score_rows)
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(run_dir / "run_meta.json", meta)
    print(f"\nOutputs in {run_dir}")
    return run_dir


def parse_seeds(text: str) -> list[int]:
    """Parse a comma-separated seed list."""
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    """CLI parser for overfitting runs."""
    parser = argparse.ArgumentParser(
        description=(
            "Split breast-cancer NAV data, scramble each seed, and run the "
            "four real/scramble overfitting conditions."
        )
    )
    parser.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS)
    parser.add_argument(
        "--seeds",
        default=None,
        help="Comma-separated seeds; overrides --n-seeds.",
    )
    parser.add_argument("--core", type=int, default=DEFAULT_CORE)
    parser.add_argument("--total-iter", type=int, default=None)
    parser.add_argument("--per-iter", type=int, default=None)
    parser.add_argument("--keep", type=int, default=None)
    parser.add_argument("--mix", type=int, default=None)
    parser.add_argument("--swaps", type=int, default=None)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--skip-ga",
        action="store_true",
        help="Only write split/scramble assets, without running the GA.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the overfitting CLI."""
    args = build_parser().parse_args(argv)
    seeds = parse_seeds(args.seeds) if args.seeds else list(range(args.n_seeds))
    if not seeds:
        raise SystemExit("At least one seed is required.")
    run_overfitting(
        seeds=seeds,
        core=args.core,
        runs_root=args.runs_root,
        run_name=args.name,
        total_iter=args.total_iter,
        per_iter=args.per_iter,
        keep=args.keep,
        mix=args.mix,
        n_swaps=args.swaps,
        skip_ga=args.skip_ga,
    )


if __name__ == "__main__":
    main()
