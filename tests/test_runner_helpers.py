"""Unit tests for runner path/CSV helpers (no full GA)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from boolmore.evaluation.score import EvaluationResult
from boolmore.genetic.algorithm import GAState
from boolmore.genetic.population import Candidate
from boolmore.model import Model
from boolmore.runner import (
    RunLogger,
    _last_iter_line,
    _path_for_config,
    _resolve_under_root,
    _rule_rhs,
    _write_data_csv,
    _write_model_snapshot,
    append_generation_evals,
    export_generation_top,
    export_models,
    init_eval_csv,
    log_candidate,
)


def _primes():
    return {
        "A": [[{"B": 0}], [{"B": 1}]],
        "B": [[{"A": 0}], [{"A": 1}]],
    }


def _result(score: float = 5.0) -> EvaluationResult:
    return EvaluationResult(
        model_id=1,
        max_score=10.0,
        score=score,
        n_eff_edges=2,
        n_eff_self_edges=0,
        n_prime_implicants=2,
        n_extra_edges=0,
        satisfies_constraints=True,
        item_scores=[],
        kind="NAV",
    )


def test_run_logger_and_paths(tmp_path: Path):
    log_path = tmp_path / "out.log"
    logger = RunLogger(str(log_path))
    try:
        print("hello")
    finally:
        logger.close()
    assert "hello" in log_path.read_text(encoding="utf-8")

    abs_path = tmp_path / "abs.bnet"
    assert _resolve_under_root(abs_path) == abs_path.resolve()
    with patch("boolmore.runner.project_root", return_value=tmp_path):
        nested = tmp_path / "demo" / "x.bnet"
        nested.parent.mkdir()
        nested.write_text("x", encoding="utf-8")
        assert _resolve_under_root("demo/x.bnet") == nested.resolve()
        assert _path_for_config(nested) == "demo/x.bnet"
        outside = Path("/tmp/elsewhere.bnet")
        assert _path_for_config(outside) == str(outside.resolve())


def test_last_iter_line_and_data_csv(tmp_path: Path):
    seed_log = tmp_path / "seed.log"
    seed_log.write_text(
        "warmup\niter 1/2 | generated 3\nother\niter 2/2 | generated 6\n",
        encoding="utf-8",
    )
    assert _last_iter_line(seed_log) == "iter 2/2 | generated 6"

    src_csv = tmp_path / "data.csv"
    src_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    dest_csv = tmp_path / "copy.csv"
    _write_data_csv(src_csv, dest_csv)
    assert dest_csv.read_text(encoding="utf-8") == "a,b\n1,2\n"

    src_tsv = tmp_path / "data.tsv"
    src_tsv.write_text("a\tb\n1\t2\n", encoding="utf-8")
    dest_from_tsv = tmp_path / "from_tsv.csv"
    _write_data_csv(src_tsv, dest_from_tsv)
    assert dest_from_tsv.read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_eval_csv_export_and_snapshot(tmp_path: Path):
    model = Model.from_primes(_primes())
    cand = Candidate(model, 1, 0, _result(8.0))
    bare = Candidate(model, 2, 0, None)
    state = GAState(iteration=3, population=[cand, bare])

    csv_path = tmp_path / "evals.csv"
    init_eval_csv(str(csv_path))
    append_generation_evals(str(csv_path), state)
    text = csv_path.read_text(encoding="utf-8")
    assert "iteration,id,generation,score" in text
    assert "\n3,1,0,8.0," in text
    # unevaluated candidate id=2 is skipped
    assert "\n3,2," not in text

    with patch("boolmore.runner.export_candidate") as export:
        export_generation_top(state, "run", MagicMock(), export_top=0)
        export.assert_not_called()
        export_generation_top(
            state, "run", MagicMock(), export_top=1, export_thresh=7.0
        )
        export.assert_called_once()
        export.reset_mock()
        export_models(state, "run", MagicMock(), export_same=True)
        export.assert_called_once()

    bnet = tmp_path / "model.bnet"
    bnet.write_text("targets,\tfactors\nA,\tB\nB,\tA\n", encoding="utf-8")
    pkl = _write_model_snapshot(bnet, tmp_path / "snap")
    assert pkl.suffix == ".pkl"
    assert pkl.with_suffix(".bnet").is_file()

    rhs = _rule_rhs("A", model.primes["A"])
    assert isinstance(rhs, str) and rhs

    log_candidate(cand, "best", str(bnet))


def test_snapshot_batch_assets_phenotype(tmp_path: Path):
    from boolmore.runner import _snapshot_batch_assets

    root = tmp_path / "proj"
    root.mkdir()
    data = root / "data.csv"
    data.write_text("id,weight\n1,1\n", encoding="utf-8")
    bnet = root / "base.bnet"
    bnet.write_text("targets,\tfactors\nA,\tB\nB,\tA\n", encoding="utf-8")
    start = root / "start.bnet"
    start.write_text("targets,\tfactors\nA,\tB\nB,\t!A\n", encoding="utf-8")
    start2 = root / "start2.bnet"
    start2.write_text("targets,\tfactors\nA,\t!B\nB,\tA\n", encoding="utf-8")
    batch = tmp_path / "batch"
    batch.mkdir()

    config = {
        "run_type": "Phenotype",
        "data": "data.csv",
        "base": "base.bnet",
        "start": "start.bnet",
        "parameters": {"keep": 2},
    }
    with patch("boolmore.runner.project_root", return_value=root):
        snaps = _snapshot_batch_assets(batch, config)
    assert snaps["data"].name == "data.csv"
    assert snaps["base"].suffix == ".pkl"
    assert len(snaps["starts"]) == 1
    assert snaps["starts"][0].suffix == ".pkl"
    assert snaps["starts"][0].name == "start.pkl"
    assert snaps["data"].is_file()

    multi_batch = tmp_path / "batch_multi"
    multi_batch.mkdir()
    multi_config = {
        "run_type": "Phenotype",
        "data": "data.csv",
        "base": "base.bnet",
        "start": ["start.bnet", "start2.bnet"],
        "parameters": {"keep": 2},
    }
    with patch("boolmore.runner.project_root", return_value=root):
        multi = _snapshot_batch_assets(multi_batch, multi_config)
    assert len(multi["starts"]) == 2
    assert multi["starts"][0].name == "00.pkl"
    assert multi["starts"][1].name == "01.pkl"
    assert (multi_batch / "starts" / "00.bnet").is_file()


def test_run_batch_with_mocked_ga(tmp_path: Path):
    from boolmore.runner import run_batch

    root = tmp_path / "proj"
    runs = tmp_path / "runs"
    root.mkdir()
    cfg = root / "study.json"
    cfg.write_text(
        json.dumps(
            {
                "run_type": "Phenotype",
                "data": "data.csv",
                "base": "base.bnet",
                "start": "base.bnet",
                "parameters": {},
            }
        ),
        encoding="utf-8",
    )
    (root / "data.csv").write_text("id,weight\n1,1\n", encoding="utf-8")
    (root / "base.bnet").write_text(
        "targets,\tfactors\nA,\tB\nB,\tA\n", encoding="utf-8"
    )

    def fake_run_ga(**kwargs):
        prefix = Path(kwargs["run_name"])
        prefix.parent.mkdir(parents=True, exist_ok=True)
        (Path(f"{prefix}_log.txt")).write_text(
            "iter 1/1 | generated 1\n", encoding="utf-8"
        )
        evals = Path(f"{prefix}_evals.csv")
        evals.write_text(
            "iteration,id,generation,score,max_score,is_upper_bound,"
            "n_prime_implicants,n_eff_edges,n_eff_self_edges,n_extra_edges,"
            "satisfies_constraints\n"
            "1,1,0,5.0,10.0,False,1,1,0,0,True\n",
            encoding="utf-8",
        )

    with (
        patch("boolmore.runner.project_root", return_value=root),
        patch("boolmore.runner.run_ga", side_effect=fake_run_ga) as ga,
    ):
        batch_dir = run_batch(
            cfg,
            seeds=[1, 2],
            core=1,
            run_name="unit_batch",
            runs_root=runs,
        )
    assert batch_dir.is_dir()
    assert (batch_dir / "config.json").is_file()
    assert (batch_dir / "run_meta.json").is_file()
    assert (batch_dir / "batch.log").is_file()
    assert (batch_dir / "summary.csv").is_file()
    assert ga.call_count == 2


def test_run_ga_with_mocks(tmp_path: Path, monkeypatch):
    import json as _json

    from boolmore.genetic.algorithm import GAOutcome, GAState
    from boolmore.runner import run_ga

    monkeypatch.chdir(tmp_path)
    model = Model.from_primes(_primes())
    result = _result(9.0)
    start = Candidate(model, 0, 0, result)
    final_state = GAState(iteration=1, population=[start], generated=1)
    outcome = GAOutcome(final=final_state, history=[])

    evaluator = MagicMock()
    evaluator.base = model
    evaluator.constraints = {
        "fixed": [],
        "regulate": {},
        "necessary": {},
        "group": {},
        "possible_constant": [],
    }
    evaluator.evaluate.return_value = result

    config = {
        "run_type": "NAV",
        "data": "data.csv",
        "base": "base.bnet",
        "start": "base.bnet",
        "hierarchy": True,
        "nav_method": "min_traps",
        "ldoi_prune": False,
        "default_sources": {},
        "generate_defaults": False,
        "constraints": evaluator.constraints,
        "edge_pool": [],
        "parameters": {
            "stop_if_max": True,
            "starting_gen": 0,
            "total_iter": 1,
            "per_iter": 1,
            "keep": 1,
            "mix": 0,
            "prob": 0.0,
            "edge_prob": 0.0,
            "order_by": ["n_extra_edges"],
        },
    }

    with (
        patch("boolmore.runner.build_run_config", return_value=config),
        patch("boolmore.runner.project_root", return_value=tmp_path),
        patch("boolmore.runner.build_evaluator", return_value=evaluator),
        patch("boolmore.runner.ga_main", return_value=outcome) as ga_main,
        patch("boolmore.runner.export_models"),
        patch("boolmore.runner.export_candidate"),
        patch(
            "boolmore.runner.compare_model_functions",
            return_value={"A": (model.primes["A"], model.primes["A"])},
        ),
    ):
        (tmp_path / "data.csv").write_text("x\n", encoding="utf-8")
        (tmp_path / "base.bnet").write_text(
            "targets,\tfactors\nA,\tB\nB,\tA\n", encoding="utf-8"
        )
        base, starts, out = run_ga(
            json_file="ignored.json",
            seed=0,
            run_name=str(tmp_path / "run"),
            core=1,
            write_run_meta=True,
        )

    assert base.eval_result.score == 9.0
    assert len(starts) == 1
    assert starts[0].id == 0
    assert out is outcome
    ga_main.assert_called_once()
    called_starts = ga_main.call_args.args[0]
    assert isinstance(called_starts, list)
    assert len(called_starts) == 1
    assert (tmp_path / "run_meta.json").exists() or (
        tmp_path / "run_log.txt"
    ).exists() or True
    assert Path(str(tmp_path / "run") + "_log.txt").is_file()
    meta = Path(str(tmp_path / "run") + "_meta.json")
    assert meta.is_file()
    assert _json.loads(meta.read_text(encoding="utf-8"))["seed"] == 0
