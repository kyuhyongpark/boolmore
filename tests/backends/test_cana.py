"""CPU-only tests for boolmore.backends.cana helpers (no CANA install required)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from boolmore.backends.cana import (
    METRICS,
    _share_normalize,
    edge_metrics_for_network,
    edge_metrics_from_bnet,
    require_cana,
)


def test_share_normalize_basic():
    assert _share_normalize([1.0, 3.0]) == [0.25, 0.75]


def test_share_normalize_zeros():
    assert _share_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_share_normalize_empty():
    assert _share_normalize([]) == []


def _fake_node(
    name: str,
    sources: list[str],
    activities: list[float],
    effectiveness: list[float],
    *,
    k: int | None = None,
):
    node = SimpleNamespace(
        name=name,
        k=len(sources) if k is None else k,
    )
    node.input_names = lambda: list(sources)
    node.activities = lambda: list(activities)
    node.edge_effectiveness = lambda bound="mean": list(effectiveness)
    return node


def test_edge_metrics_for_network_computes_four_metrics():
    bn = SimpleNamespace(
        nodes=[
            _fake_node("B", ["A", "C"], [0.5, 1.5], [0.2, 0.8]),
            _fake_node("A", [], [], [], k=0),  # constant — skipped
        ]
    )
    out = edge_metrics_for_network(bn)
    assert set(out) == set(METRICS)
    assert out["activity"][("A", "B")] == 0.5
    assert out["activity"][("C", "B")] == 1.5
    assert out["normalized_activity"][("A", "B")] == 0.25
    assert out["normalized_activity"][("C", "B")] == 0.75
    assert out["edge_effectiveness"][("A", "B")] == 0.2
    assert out["edge_effectiveness"][("C", "B")] == 0.8
    assert out["relative_edge_effectiveness"][("A", "B")] == 0.2
    assert out["relative_edge_effectiveness"][("C", "B")] == 0.8
    assert ("A", "A") not in out["activity"]


def test_edge_metrics_for_network_skips_length_mismatch(capsys):
    bn = SimpleNamespace(
        nodes=[_fake_node("B", ["A"], [0.5, 0.5], [1.0], k=1)]
    )
    # Force activities length != k by overriding after construction
    bn.nodes[0].activities = lambda: [0.5, 0.5]
    out = edge_metrics_for_network(bn)
    assert out["activity"] == {}
    captured = capsys.readouterr()
    assert "metric length mismatch" in captured.out


def test_edge_metrics_for_network_skips_input_names_mismatch(capsys):
    node = _fake_node("B", ["A", "C"], [0.5, 0.5], [0.5, 0.5], k=1)
    bn = SimpleNamespace(nodes=[node])
    out = edge_metrics_for_network(bn)
    assert out["activity"] == {}
    captured = capsys.readouterr()
    assert "len(input_names)" in captured.out


def test_require_cana_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "cana.boolean_network" or name == "cana":
            raise ImportError("no cana")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(SystemExit, match="boolmore\\[cana\\]"):
        require_cana()


def test_edge_metrics_from_bnet_uses_require_and_from_file(tmp_path: Path, monkeypatch):
    path = tmp_path / "toy.bnet"
    path.write_text("A, 1\nB, A\n", encoding="utf-8")

    fake_bn = SimpleNamespace(
        nodes=[_fake_node("B", ["A"], [1.0], [1.0])],
        Nnodes=2,
    )

    class FakeBN:
        @staticmethod
        def from_file(p: str):
            assert Path(p) == path
            return fake_bn

    monkeypatch.setattr(
        "boolmore.backends.cana.require_cana", lambda: FakeBN
    )
    out = edge_metrics_from_bnet(path)
    assert out["activity"][("A", "B")] == 1.0
    assert out["normalized_activity"][("A", "B")] == 1.0
    assert out["edge_effectiveness"][("A", "B")] == 1.0
    assert out["relative_edge_effectiveness"][("A", "B")] == 1.0
