"""Tests for pharmacophore.io_json and pharmacophore.writer."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from pharmacophore.config import AlignConfig
from pharmacophore.data_structures import ExcludedVolume, InteractionSite, Pose
from pharmacophore.io_json import load_targets
from pharmacophore.writer import write_sdf


def _make_targets_json(tmp_path: Path) -> Path:
    data = {
        "target_1": {
            "smiles": "CCO",
            "interaction_sites": [
                {
                    "family": "Donor",
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "weight": 1.0,
                }
            ],
            "excluded_volumes": [
                {"x": 1.0, "y": 0.0, "z": 0.0, "radius": 1.2}
            ],
        },
        "target_2": {
            "smiles": "CCN",
            "interaction_sites": [
                {
                    "family": "Acceptor",
                    "x": 2.0,
                    "y": 0.0,
                    "z": 0.0,
                    "weight": 1.5,
                }
            ],
            "excluded_volumes": [],
        },
    }
    p = tmp_path / "targets.json"
    p.write_text(json.dumps(data))
    return p


def test_load_targets_preserves_order(tmp_path: Path):
    p = _make_targets_json(tmp_path)
    targets = load_targets(str(p))
    assert [t.name for t in targets] == ["target_1", "target_2"]


def test_load_targets_parses_sites_and_excluded(tmp_path: Path):
    p = _make_targets_json(tmp_path)
    targets = load_targets(str(p))
    t1 = targets[0]
    assert t1.smiles == "CCO"
    assert len(t1.sites) == 1
    s = t1.sites[0]
    assert s.family == "Donor"
    assert s.weight == 1.0
    np.testing.assert_array_equal(s.position, [0.0, 0.0, 0.0])
    assert len(t1.excluded) == 1
    e = t1.excluded[0]
    assert e.radius == 1.2
    np.testing.assert_array_equal(e.center, [1.0, 0.0, 0.0])


def test_load_targets_empty_excluded(tmp_path: Path):
    p = _make_targets_json(tmp_path)
    targets = load_targets(str(p))
    assert targets[1].excluded == []


def test_load_targets_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_targets("/nonexistent/path/targets.json")


def test_write_sdf_writes_one_record_per_pose(tmp_path: Path):
    out = tmp_path / "out.sdf"
    cfg = AlignConfig(output_path=str(out))
    # Build a simple pose for ethanol
    mol1 = Chem.MolFromSmiles("CCO")
    mol1 = Chem.AddHs(mol1)
    from rdkit.Chem import AllChem
    AllChem.EmbedMolecule(mol1, randomSeed=1)
    mol1 = Chem.RemoveHs(mol1)
    pose1 = Pose(
        mol=mol1,
        target_name="target_1",
        R=np.eye(3),
        t=np.zeros(3),
        score=1.5,
        sites_matched=1,
    )
    mol2 = Chem.MolFromSmiles("CCN")
    mol2 = Chem.AddHs(mol2)
    AllChem.EmbedMolecule(mol2, randomSeed=2)
    mol2 = Chem.RemoveHs(mol2)
    pose2 = Pose(
        mol=mol2,
        target_name="target_2",
        R=np.eye(3),
        t=np.zeros(3),
        score=2.5,
        sites_matched=1,
    )
    write_sdf([pose1, pose2], str(out))
    supplier = Chem.SDMolSupplier(str(out), removeHs=False)
    mols = [m for m in supplier if m is not None]
    assert len(mols) == 2  # noqa: PLR2004
    assert mols[0].GetNumAtoms() == 3  # CCO has 3 heavy atoms
    assert mols[1].GetNumAtoms() == 3  # CCN has 3 heavy atoms
    # Sanity: the second pose has a different SMILES from the first
    assert Chem.MolToSmiles(mols[0]) != Chem.MolToSmiles(mols[1])


def test_write_sdf_preserves_atom_count_and_bond_topology(tmp_path: Path):
    out = tmp_path / "out.sdf"
    mol = Chem.MolFromSmiles("c1ccccc1C(=O)O")  # benzoic acid
    mol = Chem.AddHs(mol)
    from rdkit.Chem import AllChem
    AllChem.EmbedMolecule(mol, randomSeed=3)
    mol = Chem.RemoveHs(mol)
    ref = Chem.MolFromSmiles("c1ccccc1C(=O)O")
    pose = Pose(
        mol=mol,
        target_name="t",
        R=np.eye(3),
        t=np.zeros(3),
        score=1.0,
        sites_matched=1,
    )
    write_sdf([pose], str(out))
    supplier = Chem.SDMolSupplier(str(out), removeHs=False)
    written = next(iter(supplier))
    assert written is not None
    assert written.GetNumAtoms() == ref.GetNumAtoms()  # noqa: PLR2004
    assert written.GetNumBonds() == ref.GetNumBonds()  # noqa: PLR2004


def test_write_sdf_creates_parent_directory(tmp_path: Path):
    out = tmp_path / "subdir" / "out.sdf"
    mol = Chem.MolFromSmiles("CCO")
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=1)
    mol = Chem.RemoveHs(mol)
    pose = Pose(
        mol=mol,
        target_name="t",
        R=np.eye(3),
        t=np.zeros(3),
        score=1.0,
        sites_matched=1,
    )
    write_sdf([pose], str(out))
    assert out.exists()


def test_write_sdf_empty_poses_writes_empty_file(tmp_path: Path):
    out = tmp_path / "empty.sdf"
    write_sdf([], str(out))
    assert out.exists()
    assert out.stat().st_size == 0
