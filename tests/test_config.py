"""Tests for pharmacophore.config."""

import pytest

from pharmacophore.config import AlignConfig, config_from_args


def test_alignconfig_defaults_match_plan():
    cfg = AlignConfig()
    assert cfg.num_conformers == 50  # noqa: PLR2004
    assert cfg.max_icp_iters == 50  # noqa: PLR2004
    assert cfg.excluded_threshold == 1.1  # noqa: PLR2004
    assert cfg.score_sigma == 1.25  # noqa: PLR2004
    assert cfg.icp_tol == 1e-3  # noqa: PLR2004
    assert cfg.input_path == "/root/data/targets.json"
    assert cfg.output_path == "/root/results/docked_poses.sdf"


def test_config_from_args_uses_defaults_when_no_overrides():
    cfg = config_from_args([])
    assert cfg.num_conformers == 50  # noqa: PLR2004
    assert cfg.excluded_threshold == 1.1  # noqa: PLR2004


def test_config_from_args_overrides_via_flags():
    cfg = config_from_args(
        [
            "--num-conformers", "100",
            "--max-icp-iters", "30",
            "--excluded-threshold", "0.9",
            "--input", "/tmp/in.json",
            "--output", "/tmp/out.sdf",
            "--seed", "42",
        ]
    )
    assert cfg.num_conformers == 100  # noqa: PLR2004
    assert cfg.max_icp_iters == 30  # noqa: PLR2004
    assert cfg.excluded_threshold == 0.9  # noqa: PLR2004
    assert cfg.input_path == "/tmp/in.json"
    assert cfg.output_path == "/tmp/out.sdf"
    assert cfg.seed == 42  # noqa: PLR2004


def test_config_from_args_rejects_nonpositive_conformers():
    with pytest.raises(SystemExit):
        config_from_args(["--num-conformers", "0"])
