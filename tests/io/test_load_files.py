"""Tests for load_primes / load_json_config / load_model."""

from __future__ import annotations

import json
import pickle

import pytest

from boolmore.io.load import load_json_config, load_model, load_primes
from boolmore.model import Model


def test_load_primes_json_config_and_model(tmp_path):
    bnet = tmp_path / "tiny.bnet"
    bnet.write_text("targets,\tfactors\nA,\tB\nB,\tA\n", encoding="utf-8")
    primes = load_primes(bnet)
    assert set(primes) == {"A", "B"}

    pkl = tmp_path / "tiny.pkl"
    with open(pkl, "wb") as fp:
        pickle.dump(primes, fp)
    assert load_primes(pkl) == primes

    with pytest.raises(ValueError, match="Unsupported model file format"):
        load_primes(tmp_path / "tiny.txt")

    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "run_type": "NAV",
                "edge_pool": [["A", "B", "1"], ("B", "A", "1")],
            }
        ),
        encoding="utf-8",
    )
    cfg = load_json_config(cfg_path)
    assert cfg["edge_pool"] == [("A", "B", "1"), ("B", "A", "1")]

    model = load_model(bnet)
    assert isinstance(model, Model)
    assert set(model.primes) == {"A", "B"}

    base = Model.from_primes(primes)
    child = load_model(bnet, base=base, edge_pool=[])
    assert child.base is base
