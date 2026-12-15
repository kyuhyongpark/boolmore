"""Tests for runtime provenance helpers."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from boolmore.io.paths import project_root
from boolmore.runtime_info import (
    SCHEMA_VERSION,
    collect_environment,
    collect_git_info,
    format_meta_oneline,
    write_json,
)


def test_collect_git_info_keys(tmp_path: Path):
    info = collect_git_info(project_root())
    assert set(info) >= {
        "commit",
        "commit_short",
        "branch",
        "dirty",
        "dirty_paths",
        "describe",
    }
    assert isinstance(info["dirty"], bool)
    assert isinstance(info["dirty_paths"], list)


def test_collect_git_info_handles_git_failure(tmp_path: Path):
    with patch("boolmore.runtime_info._git", return_value=None):
        info = collect_git_info(tmp_path)
    assert info["commit"] is None
    assert info["dirty"] is False
    assert info["dirty_paths"] == []


def test_collect_environment_has_expected_keys():
    env = collect_environment()
    assert "python" in env
    assert "uni_rr_cython" in env
    assert "ldoi_cython" in env
    assert "ldoi_closure_engine" in env
    assert "regulate_repair_mode" in env
    assert isinstance(env["uni_rr_cython"], bool)


def test_write_json_and_format_meta(tmp_path: Path):
    path = write_json(tmp_path / "nested" / "meta.json", {"schema": SCHEMA_VERSION, "a": 1})
    assert path.is_file()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == {"a": 1, "schema": 1}

    line = format_meta_oneline(
        git={"describe": "v0.1.2", "dirty": False},
        environment={
            "ldoi_closure_engine": "fast",
            "ldoi_cython": True,
            "uni_rr_cython": False,
            "regulate_repair_mode": "strict",
        },
    )
    assert "git=v0.1.2" in line
    assert "ldoi_cython=True" in line
    assert "uni_rr_cython=False" in line

    dirty_line = format_meta_oneline(
        git={"describe": None, "commit_short": "abc123", "dirty": True},
        environment={},
    )
    assert "git=abc123-dirty" in dirty_line
