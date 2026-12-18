"""CPU-only tests for boolmore.backends.cubewalkers helpers (no CUDA)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from boolmore.backends.cubewalkers import (
    align_walker_nav,
    bnet_rules_for_cubewalkers,
    bootstrap_se,
    c_safe_name_map,
    diff_from_boot,
    diff_summary,
    format_timings,
    make_model_namer,
    node_names_from_bnet_rules,
    remap_clamps,
    remap_nav_names,
    rewrite_bnet_rules_for_cubewalkers,
)


def test_bnet_rules_for_cubewalkers_drops_header(tmp_path: Path):
    path = tmp_path / "m.bnet"
    path.write_text(
        "targets, factors\n"
        "A, !B\n"
        "B, A\n",
        encoding="utf-8",
    )
    rules = bnet_rules_for_cubewalkers(path)
    assert "targets" not in rules.lower()
    assert "A, !B" in rules
    assert "B, A" in rules


def test_node_names_from_bnet_rules_skips_comments_and_header():
    rules = (
        "# comment\n"
        "targets, factors\n"
        "A, 1\n"
        "B, A\n"
    )
    assert node_names_from_bnet_rules(rules) == ["A", "B"]


def test_c_safe_name_map_keeps_valid_and_renames_invalid():
    mapping = c_safe_name_map(["A", "8-nitro-cGMP", "V-ATPase", "B"])
    assert mapping["A"] == "A"
    assert mapping["B"] == "B"
    assert mapping["8-nitro-cGMP"].startswith("n")
    assert mapping["V-ATPase"].startswith("n")
    assert len(set(mapping.values())) == 4


def test_c_safe_name_map_avoids_collision_with_existing_n_ids():
    mapping = c_safe_name_map(["n0", "bad-name"])
    assert mapping["n0"] == "n0"
    assert mapping["bad-name"] != "n0"
    assert mapping["bad-name"] == "n1"


def test_rewrite_bnet_rules_for_cubewalkers_rewrites_lhs_and_rhs():
    rules = "8-nitro-cGMP, V-ATPase & A\nV-ATPase, 1\nA, 0\n"
    rewritten, name_map = rewrite_bnet_rules_for_cubewalkers(rules)
    assert "8-nitro-cGMP" not in rewritten
    assert "V-ATPase" not in rewritten
    safe_nitro = name_map["8-nitro-cGMP"]
    safe_vatpase = name_map["V-ATPase"]
    assert f"{safe_nitro}, {safe_vatpase} & A" in rewritten
    assert f"{safe_vatpase}, 1" in rewritten
    assert "A, 0" in rewritten


def test_rewrite_bnet_rules_missing_name_map_raises():
    with pytest.raises(KeyError, match="missing from name_map"):
        rewrite_bnet_rules_for_cubewalkers("A, 1\n", name_map={})


def test_remap_clamps_and_nav_roundtrip():
    name_map = {"A": "A", "bad-node": "n0"}
    clamps = remap_clamps([("bad-node", 1), ("A", 0)], name_map)
    assert clamps == [("n0", 1), ("A", 0)]
    assert remap_clamps(None, name_map) is None
    assert remap_clamps([], name_map) is None

    nav = remap_nav_names({"n0": 0.25, "A": 0.75}, name_map)
    assert nav == {"bad-node": 0.25, "A": 0.75}


def test_make_model_namer_unique():
    namer = make_model_namer()
    assert namer("probe") != namer("probe")
    assert namer("x").startswith("x_")


def test_make_model_namer_sanitizes_cuda_identifiers():
    namer = make_model_namer()
    name = namer("traj_ER+HER2+_Alpelisib")
    assert "+" not in name
    assert name.startswith("traj_ER_HER2__Alpelisib_")
    assert name.replace("_", "").isalnum()


def test_align_walker_nav_reorders_rows():
    walker_nav = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    aligned = align_walker_nav(walker_nav, ["A", "B", "C"], ["C", "A"])
    np.testing.assert_array_equal(aligned, [[5.0, 6.0], [1.0, 2.0]])


def test_align_walker_nav_missing_node():
    with pytest.raises(KeyError, match="missing from cubewalkers varnames"):
        align_walker_nav(np.zeros((1, 2)), ["A"], ["B"])


def test_bootstrap_se_shapes_and_means():
    rng = np.random.default_rng(0)
    walker_nav = rng.random((4, 50))
    means, se, boot_means, t_boot = bootstrap_se(
        walker_nav, n_boot=20, chunk=7, seed=1
    )
    assert means.shape == (4,)
    assert se.shape == (4,)
    assert boot_means.shape == (4, 20)
    assert t_boot >= 0.0
    np.testing.assert_allclose(means, walker_nav.mean(axis=1))


def test_diff_from_boot_and_summary():
    means_a = np.array([0.1, 0.2])
    means_b = np.array([0.4, 0.5])
    boot_a = np.array([[0.1, 0.0], [0.2, 0.3]])
    boot_b = np.array([[0.4, 0.5], [0.5, 0.6]])
    diff, se = diff_from_boot(means_a, boot_a, means_b, boot_b)
    np.testing.assert_allclose(diff, [0.3, 0.3])
    assert se.shape == (2,)
    summary = diff_summary(diff, se)
    assert summary["vs_prev_mean_abs"] == pytest.approx(0.3)
    assert summary["vs_prev_max_abs"] == pytest.approx(0.3)


def test_diff_from_boot_shape_mismatch():
    with pytest.raises(ValueError, match="boot shape mismatch"):
        diff_from_boot(
            np.zeros(2),
            np.zeros((2, 3)),
            np.zeros(2),
            np.zeros((2, 4)),
        )


def test_format_timings():
    text = format_timings(
        {"t_setup": 1.0, "t_simulate": 2.5, "t_reduce": 0.25, "t_total": 3.75}
    )
    assert "setup=1.000s" in text
    assert "total=3.750s" in text
