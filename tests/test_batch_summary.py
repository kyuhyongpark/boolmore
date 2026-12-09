"""Tests for batch summary aggregation helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from boolmore.batch_summary import (
    SUMMARY_CSV_NAME,
    best_exported_model,
    best_from_evals,
    best_model_paths_from_batch,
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
    # Force distinct mtimes (touch alone can collide on fast FS / coarse clocks).
    os.utime(older, (1_000_000_000, 1_000_000_000))
    os.utime(newer, (1_000_000_100, 1_000_000_100))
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


def test_best_model_paths_from_batch(tmp_path: Path):
    for seed, score, name in (
        (0, 10.0, "seed_000_1_gen1.bnet"),
        (1, 30.0, "seed_001_2_gen2.bnet"),
        (2, 20.0, "seed_002_3_gen3.bnet"),
    ):
        seed_dir = tmp_path / f"seed_{seed:03d}"
        seed_dir.mkdir()
        (seed_dir / name).write_text("targets,\tfactors\n", encoding="utf-8")

    (tmp_path / SUMMARY_CSV_NAME).write_text(
        "seed,score,max_score,pct,generation,model_id,n_extra_edges,"
        "n_eff_self_edges,n_eff_edges,n_prime_implicants,iterations,"
        "n_evaluated,elapsed,best_model,evals_csv\n"
        "0,10.0,100.0,10.0,1,1,0,0,1,1,1,1,,seed_000_1_gen1.bnet,seed_000/e.csv\n"
        "1,30.0,100.0,30.0,2,2,0,0,1,1,1,1,,seed_001_2_gen2.bnet,seed_001/e.csv\n"
        "2,20.0,100.0,20.0,3,3,0,0,1,1,1,1,,seed_002_3_gen3.bnet,seed_002/e.csv\n",
        encoding="utf-8",
    )

    paths = best_model_paths_from_batch(tmp_path, top_n=2)
    assert [p.name for p in paths] == [
        "seed_001_2_gen2.bnet",
        "seed_002_3_gen3.bnet",
    ]
    assert all(p.is_file() for p in paths)

    with pytest.raises(ValueError, match="top_n"):
        best_model_paths_from_batch(tmp_path, top_n=0)

    missing = tmp_path / "seed_001" / "seed_001_2_gen2.bnet"
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="best model missing"):
        best_model_paths_from_batch(tmp_path, top_n=1)
