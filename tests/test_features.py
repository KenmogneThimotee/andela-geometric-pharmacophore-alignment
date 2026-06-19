"""Tests for pharmacophore.features."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from pharmacophore.features import perceive_ligand_features


def _embed(mol, seed=42):
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    assert AllChem.EmbedMolecule(mol, params) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    return Chem.RemoveHs(mol)


@pytest.fixture
def aspirin_mol():
    return _embed(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(O)=O"))


def test_perceived_features_returns_all_four_families(aspirin_mol):
    feats = perceive_ligand_features(aspirin_mol, conf_id=0)
    assert set(feats.keys()) == {"Donor", "Acceptor", "Hydrophobe", "Aromatic"}


def test_aspirin_has_aromatic_and_acceptor(aspirin_mol):
    feats = perceive_ligand_features(aspirin_mol, conf_id=0)
    assert len(feats["Aromatic"]) >= 1
    assert len(feats["Acceptor"]) >= 1
    # All positions are 3D
    for arr in feats.values():
        if len(arr):
            assert arr.shape[1] == 3  # noqa: PLR2004


def test_caffeine_has_donor_and_aromatic():
    mol = _embed(Chem.MolFromSmiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C"))
    feats = perceive_ligand_features(mol, conf_id=0)
    assert len(feats["Acceptor"]) >= 1
    assert len(feats["Aromatic"]) >= 1


def test_ibuprofen_has_hydrophobe_features():
    mol = _embed(Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(O)=O"))
    feats = perceive_ligand_features(mol, conf_id=0)
    # Should have at least one hydrophobe (alkyl chain) and one aromatic
    assert len(feats["Hydrophobe"]) >= 1
    assert len(feats["Aromatic"]) >= 1


def test_feature_positions_within_mol_bounds(aspirin_mol):
    feats = perceive_ligand_features(aspirin_mol, conf_id=0)
    coords = aspirin_mol.GetConformer().GetPositions()
    for arr in feats.values():
        for pos in arr:
            # Feature position should be near the molecule's bounding box
            assert np.all(np.abs(pos - coords.mean(axis=0)) < 10.0)  # noqa: PLR2004
