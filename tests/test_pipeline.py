"""Tests for pharmacophore.pipeline."""

import json
import logging
import os
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from pharmacophore.config import AlignConfig
from pharmacophore.io_json import load_targets
from pharmacophore.pipeline import dock_target, run_all
from pharmacophore.writer import write_sdf


def _make_simple_target_json(tmp_path: Path, name: str = "t1") -> Path:
    """A target with a Donor site at the origin and an empty excluded list —
    alignment should be trivial and produce a high score.
    """
    data = {
        name: {
            "smiles": "NCCO",  # has N-H donor + O-H donor
            "interaction_sites": [
                {"family": "Donor", "x": 0.0, "y": 0.0, "z": 0.0, "weight": 1.0}
            ],
            "excluded_volumes": [],
        }
    }
    p = tmp_path / "targets.json"
    p.write_text(json.dumps(data))
    return p


def test_dock_target_returns_pose_for_simple_target(tmp_path: Path):
    p = _make_simple_target_json(tmp_path)
    target = load_targets(str(p))[0]
    cfg = AlignConfig(num_conformers=5, max_icp_iters=20)
    pose = dock_target(target, cfg, logging.getLogger("test"))
    assert pose is not None
    assert pose.target_name == "t1"
    assert pose.score > 0.0
    # Heavy-atom count preserved
    ref = Chem.MolFromSmiles("NCCO")
    assert pose.mol.GetNumAtoms() == ref.GetNumAtoms()  # noqa: PLR2004


def test_dock_target_returns_none_for_invalid_smiles(tmp_path: Path):
    data = {
        "t1": {
            "smiles": "NOT_A_VALID_SMILES@#",  # bad SMILES
            "interaction_sites": [],
            "excluded_volumes": [],
        }
    }
    p = tmp_path / "targets.json"
    p.write_text(json.dumps(data))
    target = load_targets(str(p))[0]
    cfg = AlignConfig(num_conformers=1)
    pose = dock_target(target, cfg, logging.getLogger("test"))
    assert pose is None


def test_run_all_processes_targets_in_order(tmp_path: Path):
    p = _make_simple_target_json(tmp_path, name="first")
    # Add a second valid target
    data = json.loads(p.read_text())
    data["second"] = {
        "smiles": "CCO",
        "interaction_sites": [
            {"family": "Donor", "x": 0.0, "y": 0.0, "z": 0.0, "weight": 1.0}
        ],
        "excluded_volumes": [],
    }
    p.write_text(json.dumps(data))

    out_sdf = tmp_path / "out.sdf"
    cfg = AlignConfig(
        num_conformers=3, max_icp_iters=10, output_path=str(out_sdf)
    )
    poses = run_all(load_targets(str(p)), cfg, logging.getLogger("test"))
    assert [pose.target_name for pose in poses] == ["first", "second"]


def test_run_all_writes_sdf_with_one_record_per_pose(tmp_path: Path):
    p = _make_simple_target_json(tmp_path, name="only")
    out_sdf = tmp_path / "out.sdf"
    cfg = AlignConfig(
        num_conformers=3, max_icp_iters=10, output_path=str(out_sdf)
    )
    poses = run_all(load_targets(str(p)), cfg, logging.getLogger("test"))
    assert len(poses) >= 1
    write_sdf(poses, str(out_sdf))
    assert out_sdf.exists()
    supplier = Chem.SDMolSupplier(str(out_sdf), removeHs=False)
    mols = [m for m in supplier if m is not None]
    assert len(mols) == len(poses)
    for mol, pose in zip(mols, poses, strict=True):
        assert mol.GetNumAtoms() == pose.mol.GetNumAtoms()


def test_dock_target_preserves_atom_count_in_pose_mol(tmp_path: Path):
    """The pose.mol must have the same heavy-atom count as the input SMILES,
    so the SDF record preserves the topology."""
    p = _make_simple_target_json(tmp_path)
    target = load_targets(str(p))[0]
    cfg = AlignConfig(num_conformers=3, max_icp_iters=10)
    pose = dock_target(target, cfg, logging.getLogger("test"))
    assert pose is not None
    ref = Chem.MolFromSmiles(target.smiles)
    assert pose.mol.GetNumAtoms() == ref.GetNumAtoms()
    assert pose.mol.GetNumBonds() == ref.GetNumBonds()
