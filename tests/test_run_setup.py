"""Tests for config → Evaluator / GAConfig wiring."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from boolmore.experiment import NAVExperiment
from boolmore.genetic.algorithm import GAConfig
from boolmore.outcome import ComparativeOutcome
from boolmore.run_setup import (
    _nav_column_kwargs,
    build_evaluator,
    build_ga_config,
    build_partial_evaluator,
    build_run_config,
    resolve_starts,
    start_top_n_from_config,
)


def test_build_run_config_from_json(tmp_path: Path):
    cfg = {
        "run_type": "NAV",
        "data": "d.csv",
        "base": "b.bnet",
        "start": "s.bnet",
        "hierarchy": True,
        "parameters": {"keep": 1},
        "edge_pool": [["A", "B", "1"]],
    }
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")

    loaded = build_run_config(json_file=str(path))
    assert loaded["run_type"] == "NAV"
    assert loaded["edge_pool"] == [("A", "B", "1")]

    with pytest.raises(ValueError, match="other parameters should not"):
        build_run_config(json_file=str(path), run_type="NAV")


def test_build_run_config_inline_defaults():
    with pytest.raises(ValueError, match="must be given"):
        build_run_config()

    cfg = build_run_config(
        run_type="Phenotype",
        data_file="data.csv",
        base_file="base.bnet",
        stop_if_max=False,
        hierarchy=False,
        nav_method="ldoi",
    )
    assert cfg["start"] == "base.bnet"
    assert cfg["hierarchy"] is False
    assert cfg["nav_method"] == "ldoi"
    assert cfg["parameters"]["stop_if_max"] is False
    assert cfg["parameters"]["keep"] == 2
    assert cfg["constraints"]["fixed"] == []


def test_resolve_starts_scalar_list_and_batch(tmp_path: Path):
    assert resolve_starts({"start": "a.bnet", "parameters": {"keep": 3}}) == [
        "a.bnet"
    ]
    assert resolve_starts(
        {"start": ["a.bnet", "b.bnet"], "parameters": {"keep": 3}}
    ) == ["a.bnet", "b.bnet"]
    assert start_top_n_from_config({"parameters": {"keep": 5}}) == 5
    assert start_top_n_from_config({"start_top_n": 2, "parameters": {"keep": 5}}) == 2

    with pytest.raises(ValueError, match="both"):
        resolve_starts(
            {
                "start": "a.bnet",
                "start_from_batch": str(tmp_path),
                "parameters": {"keep": 1},
            }
        )
    with pytest.raises(ValueError, match="must set"):
        resolve_starts({"parameters": {"keep": 1}})
    with pytest.raises(ValueError, match="non-empty"):
        resolve_starts({"start": [], "parameters": {"keep": 1}})

    for seed, score, name in (
        (0, 1.0, "seed_000_a_gen1.bnet"),
        (1, 9.0, "seed_001_b_gen1.bnet"),
    ):
        seed_dir = tmp_path / f"seed_{seed:03d}"
        seed_dir.mkdir()
        (seed_dir / name).write_text("targets,\tfactors\n", encoding="utf-8")
    (tmp_path / "summary.csv").write_text(
        "seed,score,max_score,pct,generation,model_id,n_extra_edges,"
        "n_eff_self_edges,n_eff_edges,n_prime_implicants,iterations,"
        "n_evaluated,elapsed,best_model,evals_csv\n"
        "0,1.0,10.0,10.0,1,1,0,0,1,1,1,1,,seed_000_a_gen1.bnet,e.csv\n"
        "1,9.0,10.0,90.0,1,2,0,0,1,1,1,1,,seed_001_b_gen1.bnet,e.csv\n",
        encoding="utf-8",
    )
    with patch("boolmore.run_setup.project_root", return_value=tmp_path):
        paths = resolve_starts(
            {
                "start_from_batch": str(tmp_path),
                "start_top_n": 1,
                "parameters": {"keep": 2},
            }
        )
    assert len(paths) == 1
    assert paths[0].endswith("seed_001_b_gen1.bnet")


def test_nav_column_kwargs_overrides():
    config = {
        "nav_columns": {"id": "ID", "weight": "W", "observed": "NODE"},
        "weight_mode": "imported",
    }
    kwargs = _nav_column_kwargs(config, observed_col="OBS")
    assert kwargs["id_col"] == "ID"
    assert kwargs["weight_col"] == "W"
    assert kwargs["observed_col"] == "OBS"
    assert kwargs["weight_mode"] == "imported"
    assert "fixes_cols" not in kwargs

    with pytest.raises(ValueError, match="must be a dict"):
        _nav_column_kwargs({"nav_columns": ["bad"]})


def test_build_partial_evaluator_drops_cross_group_and_reweights(tmp_path: Path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text(
        "id,Cell line,Provenance\n"
        "1,MCF7,P1\n"
        "2,MCF7,P1\n"
        "3,T47D,P1\n"
        "4,MCF7,P2\n",
        encoding="utf-8",
    )
    exps = [
        NAVExperiment(id=1, observed="A", outcome="ON", weight=1.0),
        NAVExperiment(
            id=2,
            observed="A",
            outcome=ComparativeOutcome("higher", 3),
            weight=1.0,
        ),
        NAVExperiment(id=3, observed="A", outcome="ON", weight=1.0),
        NAVExperiment(id=4, observed="B", outcome="OFF", weight=1.0),
    ]
    evaluator = MagicMock()
    evaluator.experiments = exps
    evaluator.with_experiments.side_effect = lambda experiments: MagicMock(
        experiments=list(experiments)
    )

    partial = build_partial_evaluator(
        evaluator, csv_path, column="Cell line", value="MCF7"
    )
    # cross-group comparative id=2 dropped; keep 1 and 4
    kept_ids = {e.id for e in partial.experiments}
    assert kept_ids == {1, 4}
    evaluator.with_experiments.assert_called_once()
    passed = evaluator.with_experiments.call_args.args[0]
    assert {e.id for e in passed} == {1, 4}
    # provenance-triple reweight within remaining set
    assert all(isinstance(e.weight, float) for e in passed)


def test_build_ga_config():
    config = {
        "parameters": {
            "stop_if_max": True,
            "starting_gen": 0,
            "total_iter": 3,
            "per_iter": 4,
            "keep": 2,
            "mix": 1,
            "prob": 0.1,
            "edge_prob": 0.0,
            "order_by": ["n_extra_edges"],
        }
    }
    ga = build_ga_config(config, seed=7, core=2)
    assert isinstance(ga, GAConfig)
    assert ga.seed == 7
    assert ga.core == 2
    assert ga.prob_list == [0.1, 0.1, 0.1]
    assert ga.multi_objective is False

    mo_config = dict(config)
    mo_config["multi_objective"] = {"column": "Cell line", "value": "MCF7"}
    ga_mo = build_ga_config(mo_config, seed=1, core=1)
    assert ga_mo.multi_objective is True


def test_build_evaluator_nav_and_phenotype(tmp_path: Path):
    base = MagicMock()
    base.primes = {
        "A": [[{"A": 0}], [{"A": 1}]],
        "B": [[{"A": 0}], [{"A": 1}]],
    }
    fake_exps = [MagicMock(weight=1.0, fixes=frozenset(), outcome="ON")]

    config = {
        "run_type": "NAV",
        "data": "data.csv",
        "base": "base.bnet",
        "hierarchy": True,
        "nav_method": "min_traps",
        "ldoi_prune": True,
        "default_sources": {},
        "generate_defaults": True,
        "constraints": {"fixed": []},
        "edge_pool": [],
    }

    with (
        patch("boolmore.run_setup.project_root", return_value=tmp_path),
        patch("boolmore.run_setup.load_model", return_value=base) as load_model,
        patch("boolmore.run_setup.import_NAV_exps", return_value=fake_exps) as import_nav,
        patch(
            "boolmore.run_setup.build_related_nodes",
            return_value={"A": {"A"}},
        ),
        patch(
            "boolmore.run_setup.flatten_related_nodes",
            return_value=["A"],
        ),
    ):
        evaluator = build_evaluator(config, verbose=True)
        assert evaluator.run_type == "NAV"
        assert evaluator.default_sources["A"] == 0
        assert evaluator.nav_nodes == ["A"]
        load_model.assert_called_once()
        import_nav.assert_called_once()

    pheno_config = dict(config)
    pheno_config["run_type"] = "Phenotype"
    pheno_config["generate_defaults"] = False
    with (
        patch("boolmore.run_setup.project_root", return_value=tmp_path),
        patch("boolmore.run_setup.load_model", return_value=base),
        patch("boolmore.run_setup.import_phenotypes", return_value=fake_exps),
    ):
        evaluator = build_evaluator(pheno_config)
        assert evaluator.run_type == "Phenotype"
        assert evaluator.nav_nodes is None

    bad = dict(config)
    bad["nav_method"] = "nope"
    with (
        patch("boolmore.run_setup.project_root", return_value=tmp_path),
        pytest.raises(ValueError, match="Unknown nav_method"),
    ):
        build_evaluator(bad)

    bad_type = dict(config)
    bad_type["run_type"] = "Other"
    with (
        patch("boolmore.run_setup.project_root", return_value=tmp_path),
        patch("boolmore.run_setup.load_model", return_value=base),
        pytest.raises(ValueError, match="Unsupported run type"),
    ):
        build_evaluator(bad_type)
