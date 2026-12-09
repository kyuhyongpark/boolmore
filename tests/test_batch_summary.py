"""Tests for batch summary aggregation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from boolmore.batch_summary import (
    SUMMARY_CSV_NAME,
    best_exported_model,
    best_from_evals,
    collect_seed_summaries,
    elapsed_to_seconds,
    load_run_meta,
    parse_elapsed,
    seed_dirs,
    start_score_from_log,
    summarize_batch,
    write_batch_summary_csv,
    write_summary_csv,
)


def _write_evals(path: Path) -> None:
    path.write_text(
        "iteration,id,generation,score,max_score,is_upper_bound,"
        "n_prime_implicants,n_eff_edges,n_eff_self_edges,n_extra_edges,"
        "satisfies_constraints\n"
        "1,1,0,5.0,10.0,False,3,4,0,0,True\n"
        "1,1,0,5.0,10.0,False,3,4,0,0,True\n"
        "2,3,1,8.0,10.0,False,3,4,1,0,True\n"
        "2,4,1,7.0,10.0,False,3,4,0,0,True\n",
        encoding="utf-8",
    )


def test_elapsed_to_seconds_formats():
    assert elapsed_to_seconds(None) is None
    assert elapsed_to_seconds("not-a-delta") is None
    assert elapsed_to_seconds("0:01:02.5") == pytest.approx(62.5)
    assert elapsed_to_seconds("1 day, 0:00:01") == pytest.approx(86401.0)
    assert elapsed_to_seconds("2 days, 1:02:03") == pytest.approx(
        2 * 86400 + 3600 + 120 + 3
    )


def test_seed_dirs_parse_elapsed_and_meta(tmp_path: Path):
    (tmp_path / "seed_001").mkdir()
    (tmp_path / "seed_010").mkdir()
    (tmp_path / "notes").mkdir()
    assert seed_dirs(tmp_path) == [(1, tmp_path / "seed_001"), (10, tmp_path / "seed_010")]

    assert parse_elapsed(tmp_path / "missing.log") == {}
    log = tmp_path / "batch.log"
    log.write_text(
        "start\ndone seed=1 elapsed=0:00:12.3\nother\ndone seed=10 elapsed=0:01:00\n",
        encoding="utf-8",
    )
    assert parse_elapsed(log) == {1: "0:00:12.3", 10: "0:01:00"}

    assert load_run_meta(tmp_path) is None
    meta_path = tmp_path / "run_meta.json"
    meta_path.write_text(json.dumps({"schema": 1}), encoding="utf-8")
    assert load_run_meta(tmp_path) == {"schema": 1}


def test_best_from_evals_and_exported_model(tmp_path: Path):
    evals = tmp_path / "seed_001_evals.csv"
    _write_evals(evals)
    best = best_from_evals(evals)
    assert best["model_id"] == 3
    assert best["score"] == 8.0
    assert best["iterations"] == 2
    assert best["n_evaluated"] == 3

    seed_dir = tmp_path / "seed_001"
    seed_dir.mkdir()
    older = seed_dir / "seed_001_foo_gen1.bnet"
    newer = seed_dir / "seed_001_bar_gen2.bnet"
    older.write_text("targets,\tfactors\n", encoding="utf-8")
    newer.write_text("targets,\tfactors\n", encoding="utf-8")
    # Ensure mtime ordering is deterministic.
    older.touch()
    newer.touch()
    assert best_exported_model(seed_dir, 1) == newer
    assert best_exported_model(tmp_path / "empty", 1) is None


def test_start_score_and_collect_summaries(tmp_path: Path, capsys):
    seed_dir = tmp_path / "seed_002"
    seed_dir.mkdir()
    _write_evals(seed_dir / "seed_002_evals.csv")
    log = seed_dir / "seed_002_log.txt"
    log.write_text("# score: 3.5 / 10.0\nother\n", encoding="utf-8")
    (tmp_path / "batch.log").write_text(
        "done seed=2 elapsed=0:00:05\n", encoding="utf-8"
    )
    (tmp_path / "config.json").write_text(json.dumps({"run_type": "NAV"}), encoding="utf-8")
    (tmp_path / "run_meta.json").write_text(json.dumps({"core": 1}), encoding="utf-8")

    assert start_score_from_log(log) == (3.5, 10.0)
    assert start_score_from_log(tmp_path / "missing.txt") is None

    # Seed without evals is skipped with a warning.
    (tmp_path / "seed_009").mkdir()
    summaries = collect_seed_summaries(tmp_path)
    err = capsys.readouterr().err
    assert "missing evals for seed 9" in err
    assert len(summaries) == 1
    assert summaries[0].seed == 2
    assert summaries[0].score == 8.0
    assert summaries[0].elapsed == "0:00:05"

    summaries2, meta = summarize_batch(tmp_path)
    assert len(summaries2) == 1
    assert meta["config"]["run_type"] == "NAV"
    assert meta["run_meta"]["core"] == 1
    assert meta["start_score"] == (3.5, 10.0)

    out = write_batch_summary_csv(tmp_path)
    assert out == tmp_path / SUMMARY_CSV_NAME
    assert out.is_file()
    assert "seed,score" in out.read_text(encoding="utf-8").splitlines()[0]

    empty = tmp_path / "empty_run"
    empty.mkdir()
    assert write_batch_summary_csv(empty) is None
    write_summary_csv([], empty / "summary.csv")
    assert (empty / "summary.csv").is_file()
