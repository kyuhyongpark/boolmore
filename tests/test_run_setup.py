"""Tests for config → Evaluator / GAConfig wiring."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from boolmore.genetic.algorithm import GAConfig
from boolmore.run_setup import (
    _nav_column_kwargs,
    build_evaluator,
    build_ga_config,
    build_run_config,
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
