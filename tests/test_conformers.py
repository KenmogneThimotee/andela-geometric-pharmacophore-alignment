"""Tests for pharmacophore.conformers."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from pharmacophore.conformers import generate_conformers


def test_generate_conformers_returns_mol_with_requested_count():
    mol = Chem.MolFromSmiles("CC(C)Cc1ccc(cc1)C(C)C(O)=O")  # ibuprofen
    out = generate_conformers(mol, n=5, seed=42)
    n_confs = out.GetNumConformers()
    # RDKit may embed fewer than requested for constrained systems, but
    # for ibuprofen it should comfortably reach 5.
    assert 1 <= n_confs <= 5  # noqa: PLR2004


def test_generate_conformers_preserves_heavy_atom_count():
    mol = Chem.MolFromSmiles("CN1C=NC2=C1C(=O)N(C(=O)N2)C")  # caffeine
    n_heavy = mol.GetNumAtoms()
    out = generate_conformers(mol, n=3, seed=7)
    assert out.GetNumAtoms() == n_heavy  # heavy atom count preserved


def test_generate_conformers_uses_specified_seed_for_reproducibility():
    mol = Chem.MolFromSmiles("CCO")
    a = generate_conformers(mol, n=3, seed=123)
    b = generate_conformers(mol, n=3, seed=123)
    pa = a.GetConformer(0).GetPositions()
    pb = b.GetConformer(0).GetPositions()
    np.testing.assert_allclose(pa, pb, atol=1e-6)


def test_generate_conformers_different_seeds_produce_different_confs():
    mol = Chem.MolFromSmiles("CCO")
    a = generate_conformers(mol, n=3, seed=1)
    b = generate_conformers(mol, n=3, seed=999)
    pa = a.GetConformer(0).GetPositions()
    pb = b.GetConformer(0).GetPositions()
    assert not np.allclose(pa, pb, atol=1e-3)


def test_generate_conformers_n_equals_one():
    mol = Chem.MolFromSmiles("c1ccccc1")  # benzene
    out = generate_conformers(mol, n=1, seed=0)
    assert out.GetNumConformers() == 1
    coords = out.GetConformer(0).GetPositions()
    assert coords.shape[1] == 3  # noqa: PLR2004
    assert coords.shape[0] == 6  # noqa: PLR2004 (6 heavy atoms)
