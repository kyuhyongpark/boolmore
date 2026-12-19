"""Tests for overfitting train/validation splits and run layout."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from boolmore.io.paths import project_root

ROOT = project_root()
OVERFITTING_DIR = ROOT / "benchmarks" / "validation" / "overfitting"
sys.path.insert(0, str(OVERFITTING_DIR))

import plot_overfitting  # noqa: E402
import run_overfitting  # noqa: E402
import scramble  # noqa: E402


def _load_real_rows():
    _fields, rows = scramble.read_csv_rows(
        ROOT / "case_study" / "breast_cancer" / "data.csv"
    )
    return rows


def test_split_keeps_pairs_and_hits_target_sizes():
    rows = _load_real_rows()
    train, valid, stats = scramble.split_train_valid_rows(rows, random.Random(0))

    assert stats["n_train_pairs"] == 292
    assert stats["n_train_absolute"] == 142
    assert stats["n_train_rows"] == 726
    assert stats["n_valid_rows"] == 182
    assert len(train) == 726
    assert len(valid) == 182

    train_ids = {row["id"] for row in train}
    valid_ids = {row["id"] for row in valid}
    assert train_ids.isdisjoint(valid_ids)
    assert train_ids | valid_ids == {row["id"] for row in rows}

    for row in train + valid:
        if not scramble.is_comparative(row["Value"]):
            continue
        _relation, other_id = scramble.parse_comparative(row["Value"])
        partner_in_train = other_id in train_ids
        partner_in_valid = other_id in valid_ids
        assert partner_in_train ^ partner_in_valid
        if row["id"] in train_ids:
            assert partner_in_train
        else:
            assert partner_in_valid


def test_split_and_train_scramble_are_seeded_and_leave_validation_real():
    rows = _load_real_rows()
    train_a, valid_a, _ = scramble.split_train_valid_rows(rows, random.Random(3))
    train_b, valid_b, _ = scramble.split_train_valid_rows(rows, random.Random(3))
    train_c, _valid_c, _ = scramble.split_train_valid_rows(rows, random.Random(4))

    assert [row["id"] for row in train_a] == [row["id"] for row in train_b]
    assert [row["id"] for row in valid_a] == [row["id"] for row in valid_b]
    assert [row["id"] for row in train_a] != [row["id"] for row in train_c]

    scrambled_a, _ = scramble.scramble_data_rows(train_a, random.Random(3))
    scrambled_b, _ = scramble.scramble_data_rows(train_b, random.Random(3))
    assert scrambled_a == scrambled_b
    assert [row["Value"] for row in scrambled_a] != [row["Value"] for row in train_a]
    assert valid_a == [
        row for row in rows if row["id"] in {item["id"] for item in valid_a}
    ]


def test_prepare_seed_assets_writes_layout(tmp_path: Path):
    assets = run_overfitting.prepare_seed_assets(
        0, tmp_path, n_swaps=20
    )
    expected = [
        "split.json",
        "train_real.csv",
        "train_scrambled.csv",
        "valid_real.csv",
        "real_base.bnet",
        "real_base.pkl",
        "scrambled_base.bnet",
        "scrambled_base.pkl",
        "real_config.json",
        "scrambled_config.json",
    ]
    for name in expected:
        assert (tmp_path / name).is_file(), name

    split = json.loads((tmp_path / "split.json").read_text(encoding="utf-8"))
    assert split["n_train_rows"] == 726
    assert split["n_valid_rows"] == 182

    _fields, train_real = scramble.read_csv_rows(tmp_path / "train_real.csv")
    _fields, train_scrambled = scramble.read_csv_rows(
        tmp_path / "train_scrambled.csv"
    )
    _fields, valid_real = scramble.read_csv_rows(tmp_path / "valid_real.csv")
    assert len(train_real) == 726
    assert len(train_scrambled) == 726
    assert len(valid_real) == 182
    assert [row["id"] for row in train_real] == [
        row["id"] for row in train_scrambled
    ]
    assert [row["Value"] for row in train_real] != [
        row["Value"] for row in train_scrambled
    ]
    source_rows = {row["id"]: row["Value"] for row in _load_real_rows()}
    for row in valid_real:
        assert row["Value"] == source_rows[row["id"]]

    for condition, _graph, _data in run_overfitting.CONDITIONS:
        assert assets["condition_configs"][condition].is_file()


def test_clamp_ga_parameters_for_smoke_per_iter():
    clamped = run_overfitting.clamp_ga_parameters(
        {"total_iter": 10, "per_iter": 10, "keep": 20, "mix": 20}
    )
    assert clamped["keep"] == 10
    assert clamped["mix"] == 10


def test_plot_overfitting_writes_plots_and_tables(tmp_path: Path):
    run_dir = tmp_path / "demo_run"
    run_dir.mkdir()
    scores = run_dir / "scores.csv"
    scores.write_text(
        "seed,condition,train_score,train_max,valid_score,valid_max,best_model\n"
        "0,real_x_real,10,20,4,8,a.bnet\n"
        "0,real_x_scramble_data,9,20,3,8,a.bnet\n"
        "0,scramble_x_real,8,20,2,8,a.bnet\n"
        "0,scramble_x_scramble,7,20,1,8,a.bnet\n"
        "1,real_x_real,12,20,5,8,a.bnet\n"
        "1,real_x_scramble_data,11,20,4,8,a.bnet\n"
        "1,scramble_x_real,6,20,2,8,a.bnet\n"
        "1,scramble_x_scramble,5,20,1,8,a.bnet\n",
        encoding="utf-8",
    )
    outputs = plot_overfitting.plot_run(run_dir)
    for path in outputs.values():
        assert path.is_file()
    table = (run_dir / "train_scores.csv").read_text(encoding="utf-8")
    assert "real_x_real" in table
    assert "median" in table
    assert (run_dir / "score_boxplots.png").is_file()
    assert (run_dir / "score_boxplots_side.png").is_file()
    pvalues = (run_dir / "pvalues_vs_real_x_real.csv").read_text(encoding="utf-8")
    assert "wilcoxon_signed_rank" in pvalues
    assert "real_x_scramble_data" in pvalues
    assert "scramble_x_real" in pvalues
    assert "scramble_x_scramble" in pvalues
    assert plot_overfitting.format_pvalue(0.0625) == "p=0.0625"
    assert plot_overfitting.format_pvalue(0.00012) == "p=1.2e-04"
    assert plot_overfitting.percent_of_max(10, 20) == 50.0
    train_table = (run_dir / "train_scores.csv").read_text(encoding="utf-8")
    assert "10" in train_table
