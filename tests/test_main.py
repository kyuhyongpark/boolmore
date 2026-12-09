"""CLI entrypoint tests for ``python -m boolmore``."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from boolmore.__main__ import _parse_seeds, main


def test_parse_seeds():
    assert _parse_seeds("0") == [0]
    assert _parse_seeds("1, 2,3") == [1, 2, 3]
    assert _parse_seeds(" , ") == []


def test_main_help_without_command():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_main_requires_seed():
    with pytest.raises(SystemExit, match="At least one seed"):
        main(["run", "cfg.json", "--seeds", " , "])


def test_main_batch_and_single_and_compat():
    with patch("boolmore.__main__.run_batch") as batch:
        main(["run", "demo/CAD_config.json", "--seeds", "1,2", "--core", "2", "--name", "x"])
        batch.assert_called_once_with(
            "demo/CAD_config.json",
            seeds=[1, 2],
            core=2,
            run_name="x",
            runs_root="runs",
        )

    with patch("boolmore.__main__.run_ga") as ga:
        main(["run", "cfg.json", "--single", "--seed", "9", "--name", "solo"])
        ga.assert_called_once_with(
            json_file="cfg.json",
            seed=9,
            core=1,
            run_name="solo",
        )

    # Backward-compatible: bare config path becomes ``run``.
    with patch("boolmore.__main__.run_batch") as batch:
        main(["cfg.json", "--seeds", "0"])
        batch.assert_called_once()
        assert batch.call_args.args[0] == "cfg.json"
