"""Tests for breast-cancer overfitting scramble helpers."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

from boolmore.evaluation.constraint import check_model_constraints
from boolmore.io.load import import_NAV_exps, load_json_config, load_model
from boolmore.io.paths import project_root
from boolmore.outcome import ComparativeOutcome

ROOT = project_root()
OVERFITTING_DIR = ROOT / "benchmarks" / "validation" / "overfitting"
sys.path.insert(0, str(OVERFITTING_DIR))

import scramble  # noqa: E402


def _edge(regulator: str, target: str, sign: str = "1", constraint: str = "none"):
    return scramble.Edge(regulator, target, sign, constraint)


def test_entity_name_strips_level_suffix():
    assert scramble.entity_name("Proliferation_2") == "Proliferation"
    assert scramble.entity_name("AKT") == "AKT"
    assert scramble.same_entity("Proliferation_1", "Proliferation_2")
    assert not scramble.same_entity("Proliferation_1", "Proliferation_1")
    assert not scramble.same_entity("HER2_1", "HER3_1")


def test_endpoints_require_four_distinct_nodes():
    left = _edge("A", "B")
    assert not scramble.endpoints_distinct(left, _edge("A", "D"))
    assert not scramble.endpoints_distinct(left, _edge("C", "B"))
    assert not scramble.endpoints_distinct(left, _edge("B", "D"))
    assert not scramble.endpoints_distinct(left, _edge("C", "A"))
    assert scramble.endpoints_distinct(left, _edge("C", "D"))


def test_try_cross_wire_rejects_frozen_same_entity_and_duplicates():
    edges = [
        _edge("A", "B", "1", "regulate"),
        _edge("C", "D", "0", "necessary"),
        _edge("A", "D"),
        _edge("Proliferation_1", "Proliferation_2"),
        _edge("X", "X"),
    ]
    occupied = scramble.pair_index(edges)

    assert scramble.try_cross_wire(edges, 3, 1, occupied) is None
    assert scramble.try_cross_wire(edges, 4, 1, occupied) is None
    # A→B crossed with C→D would create A→D, which already exists.
    assert scramble.try_cross_wire(edges, 0, 1, occupied) is None

    legal = [
        _edge("A", "B", "1", "regulate"),
        _edge("C", "D", "0", "necessary"),
        _edge("E", "Proliferation_2"),
        _edge("Proliferation_1", "F"),
    ]
    occupied_legal = scramble.pair_index(legal)
    # E→Proliferation_2 crossed with Proliferation_1→F would create
    # Proliferation_1→Proliferation_2.
    assert scramble.try_cross_wire(legal, 2, 3, occupied_legal) is None

    swapped = scramble.try_cross_wire(legal, 0, 1, occupied_legal)
    assert swapped is not None
    new_left, new_right = swapped
    assert new_left == _edge("A", "D", "1", "regulate")
    assert new_right == _edge("C", "B", "0", "necessary")


def test_scramble_edges_preserves_invariants_and_is_seeded():
    edges = [
        _edge("A", "B", "1", "regulate"),
        _edge("C", "D", "0", "necessary"),
        _edge("E", "F", "1", "none"),
        _edge("G", "H", "0", "regulate"),
        _edge("S", "S", "1", "none"),
        _edge("Proliferation_1", "Proliferation_2", "1", "necessary"),
    ]
    first, stats_first = scramble.scramble_edges(edges, random.Random(7), 20)
    second, stats_second = scramble.scramble_edges(edges, random.Random(7), 20)
    third, _ = scramble.scramble_edges(edges, random.Random(8), 20)

    scramble.assert_graph_invariants(edges, first)
    assert first == second
    assert stats_first == stats_second
    assert first != third
    frozen = {
        ("S", "S"),
        ("Proliferation_1", "Proliferation_2"),
    }
    assert {edge.pair for edge in first if edge.frozen} == frozen


def test_rebuild_bnet_uses_signed_and_and_keeps_constants_and_sources():
    edges = [
        _edge("A", "B", "0"),
        _edge("C", "B", "1"),
        _edge("S", "S", "1"),
    ]
    text = scramble.rebuild_bnet(
        edges,
        node_order=["A", "B", "C", "Drug", "S"],
        constants={"A": "0", "C": "0", "Drug": "0"},
    )
    assert "A,\t0" in text
    assert "Drug,\t0" in text
    assert "S,\tS" in text
    assert "B,\t!A & C" in text or "B,\tC & !A" in text


def test_absolute_flip_and_comparative_pair_scramble():
    rows = [
        {"id": "1", "Value": "0", "Observed node": "AKT"},
        {"id": "2", "Value": "1", "Observed node": "AKT"},
        {"id": "3", "Value": "0.25", "Observed node": "AKT"},
        {"id": "4", "Value": "higher than 5", "Observed node": "ERK"},
        {"id": "5", "Value": "lower than 4", "Observed node": "ERK"},
        {"id": "6", "Value": "same as 7", "Observed node": "ERK"},
        {"id": "7", "Value": "same as 6", "Observed node": "ERK"},
        {"id": "8", "Value": "higher than 9", "Observed node": "ERK"},
        {"id": "9", "Value": "lower than 8", "Observed node": "ERK"},
    ]
    scrambled, stats = scramble.scramble_data_rows(rows, random.Random(1))
    again, stats_again = scramble.scramble_data_rows(rows, random.Random(1))

    assert scrambled == again
    assert stats == stats_again
    assert stats["n_absolute"] == 3
    assert stats["n_comparative_pairs"] == 3
    assert stats["n_comparative_hl_pairs"] == 2
    assert stats["n_comparative_same_pairs"] == 1
    assert stats["comparative_hl_ratio"] == pytest.approx(2 / 3)

    by_id = {row["id"]: row["Value"] for row in scrambled}
    for left, right in (("4", "5"), ("6", "7"), ("8", "9")):
        left_val = by_id[left]
        right_val = by_id[right]
        if left_val.startswith("same as"):
            assert right_val == f"same as {left}"
            assert left_val == f"same as {right}"
        elif left_val.startswith("higher than"):
            assert right_val == f"lower than {left}"
        else:
            assert left_val == f"lower than {right}"
            assert right_val == f"higher than {left}"

    assert scramble.flip_absolute("0") == "1"
    assert scramble.flip_absolute("1") == "0"
    assert scramble.flip_absolute("0.25") == "0.75"


def test_breast_cancer_smoke_scramble(tmp_path: Path):
    base = ROOT / "case_study" / "breast_cancer" / "parsimonious.bnet"
    config_path = ROOT / "case_study" / "breast_cancer" / "config.json"
    data_path = ROOT / "case_study" / "breast_cancer" / "data.csv"
    config = load_json_config(config_path)
    model = load_model(base)
    edges = scramble.edges_from_model(model, config["constraints"])

    assert sum(1 for edge in edges if edge.is_self_loop) == 39
    assert (
        sum(1 for edge in edges if edge.is_same_entity and not edge.is_self_loop) == 31
    )
    assert ("Proliferation_1", "Proliferation_2") in {edge.pair for edge in edges}

    meta = scramble.scramble_breast_cancer(
        seed=1,
        n_swaps=40,
        output_dir=tmp_path,
    )
    scrambled_model = load_model(tmp_path / "scrambled.bnet")
    scrambled_config = load_json_config(tmp_path / "scrambled_config.json")
    scrambled_edges = scramble.edges_from_model(
        scrambled_model, scrambled_config["constraints"]
    )

    scramble.assert_graph_invariants(edges, scrambled_edges)
    assert ("Proliferation_1", "Proliferation_2") in {
        edge.pair for edge in scrambled_edges
    }
    assert check_model_constraints(
        scrambled_model, scrambled_config["constraints"]
    )

    experiments = import_NAV_exps(
        tmp_path / "scrambled_data.csv",
        id_col="id",
        weight_col="Weight",
        observed_col="Observed node",
        outcome_col="Value",
        provenance_col="Provenance",
        context_cols=config["nav_columns"]["context"],
        intervention_cols=config["nav_columns"]["intervention"],
        node_names=scrambled_model.nodes,
        weight_mode="imported",
    )
    assert len(experiments) == 908
    comparative = [
        exp for exp in experiments if isinstance(exp.outcome, ComparativeOutcome)
    ]
    assert len(comparative) == 730
    assert meta["n_swaps"] == 40
    assert (tmp_path / "scrambled.pkl").is_file()
    assert (tmp_path / "scramble_meta.json").is_file()
