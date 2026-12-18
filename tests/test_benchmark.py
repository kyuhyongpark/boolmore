"""Tests for artificial experiment helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from boolmore.benchmark import export_exps, generate_experiments, train_and_valid
from boolmore.inference.prediction import NAVPrediction


def _primes():
    return {
        "A": [[{"A": 0}], [{"A": 1}]],
        "B": [[{"B": 0}], [{"B": 1}]],
        "C": [[{"A": 0, "D": 0}], [{"A": 1}, {"D": 1}]],
        "D": [[{"B": 0}], [{"B": 1}]],
    }


def _hand_exps():
    return [
        (1, 1.0, (("A", 0), ("B", 1)), "C", "ON"),
        (2, 1.0, (("A", 1), ("B", 0)), "C", "OFF"),
        (3, 1.0, (("A", 0), ("B", 0)), "D", "Some"),
        (4, 1.0, (("A", 1), ("B", 1)), "D", "Some/ON"),
    ]


def _fake_predictions(primes, experiments, **kwargs):
    predictions = {}
    for exp in experiments:
        if exp.fixes in predictions:
            continue
        predictions[exp.fixes] = NAVPrediction(
            fixes=exp.fixes,
            average_values={"A": 0.0, "B": 1.0, "C": 0.2, "D": 0.8},
        )
    return predictions


def test_export_exps_and_train_valid(tmp_path: Path):
    primes = _primes()
    exps = _hand_exps()
    out = tmp_path / "manual.tsv"
    export_exps(primes, exps, str(out))
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("ID\tScore\tSource\tPerturbation")
    assert len(lines) == 5
    assert "A=0" in lines[1] and "B=1" in lines[1]

    train, valid, ids = train_and_valid(exps, ratio=0.5, seed=0)
    assert len(ids) == 2
    assert len(train) == 2
    assert len(valid) == 4
    for exp in valid:
        if exp[0] in ids:
            assert exp[1] == 1.0
        else:
            assert exp[1] == 0.0

    train2, valid2, ids2 = train_and_valid(exps, valid_ids=[1, 3])
    assert ids2 == [1, 3]
    assert {e[0] for e in train2} == {2, 4}
    assert len(valid2) == 4

    with pytest.raises(AssertionError):
        train_and_valid(exps, ratio=None, valid_ids=None)


def test_generate_experiments_with_mocked_predictions(tmp_path: Path):
    primes = _primes()
    with patch("boolmore.benchmark.get_NAV_prediction", side_effect=_fake_predictions) as pred:
        # Keep n_exps small: this network only yields a handful of
        # unique (fixes, observed) pairs before the generator loops forever.
        exps, fixes = generate_experiments(primes, n_exps=4, seed=1)
        assert len(exps) == 4
        assert {exp[4] for exp in exps} <= {
            "OFF",
            "OFF/Some",
            "Some",
            "Some/ON",
            "ON",
        }
        assert fixes

        out = tmp_path / "exps.tsv"
        exps2, _ = generate_experiments(
            primes, n_exps=3, seed=2, export=True, file_name=str(out)
        )
        assert out.is_file()
        assert len(exps2) == 3
        pred.assert_called()
