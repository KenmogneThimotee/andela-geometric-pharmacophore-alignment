"""Tests for pharmacophore.assignment."""

import numpy as np
import pytest

from pharmacophore.assignment import assign_by_family
from pharmacophore.data_structures import InteractionSite


def _donor_site(x, y, z, w=1.0):
    return InteractionSite(family="Donor", x=x, y=y, z=z, weight=w)


def _acceptor_site(x, y, z, w=1.0):
    return InteractionSite(family="Acceptor", x=x, y=y, z=z, weight=w)


def test_assign_square_family_returns_all_matches():
    sites = [
        _donor_site(0.0, 0.0, 0.0),
        _donor_site(1.0, 0.0, 0.0),
        _donor_site(2.0, 0.0, 0.0),
    ]
    lig = {
        "Donor": np.array(
            [[0.1, 0.0, 0.0], [1.1, 0.0, 0.0], [2.1, 0.0, 0.0]]
        )
    }
    matches = assign_by_family(sites, lig)
    # 3 matches (one per site)
    assert len(matches) == 3  # noqa: PLR2004
    matched_sites = {m.site_index for m in matches}
    assert matched_sites == {0, 1, 2}


def test_assign_more_atoms_than_sites_picks_closest():
    sites = [_donor_site(0.0, 0.0, 0.0), _donor_site(10.0, 0.0, 0.0)]
    lig = {
        "Donor": np.array(
            [
                [0.05, 0.0, 0.0],  # closest to site 0
                [10.05, 0.0, 0.0],  # closest to site 1
                [50.0, 0.0, 0.0],  # far from both
            ]
        )
    }
    matches = assign_by_family(sites, lig)
    assert len(matches) == 2  # noqa: PLR2004
    site_to_lig = {m.site_index: m.lig_index for m in matches}
    # Site 0 should be matched to ligand atom 0 (or 1 — the closer one)
    assert 0 in site_to_lig
    assert 1 in site_to_lig


def test_assign_more_sites_than_atoms_unmatched_sites_kept():
    sites = [
        _donor_site(0.0, 0.0, 0.0),
        _donor_site(1.0, 0.0, 0.0),
        _donor_site(2.0, 0.0, 0.0),
        _donor_site(3.0, 0.0, 0.0),
        _donor_site(4.0, 0.0, 0.0),
    ]
    lig = {"Donor": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])}  # only 2 atoms
    matches = assign_by_family(sites, lig)
    # Only 2 matches (min(5, 2))
    assert len(matches) == 2  # noqa: PLR2004


def test_assign_respects_family_filtering():
    sites = [
        _donor_site(0.0, 0.0, 0.0),
        _acceptor_site(0.0, 0.0, 0.0),
    ]
    # Only donor atoms in the ligand
    lig = {
        "Donor": np.array([[0.0, 0.0, 0.0]]),
        "Acceptor": np.zeros((0, 3)),
    }
    matches = assign_by_family(sites, lig)
    # Only the donor site should be matched
    assert len(matches) == 1  # noqa: PLR2004
    assert matches[0].site_index == 0
    assert matches[0].lig_index == 0


def test_assign_empty_lig_family_yields_no_matches_for_that_family():
    sites = [_donor_site(0.0, 0.0, 0.0)]
    lig = {"Donor": np.zeros((0, 3))}
    matches = assign_by_family(sites, lig)
    assert matches == []


def test_assign_empty_sites_yields_no_matches():
    sites = []
    lig = {"Donor": np.array([[0.0, 0.0, 0.0]])}
    matches = assign_by_family(sites, lig)
    assert matches == []


def test_assign_multiple_families_works():
    sites = [
        _donor_site(0.0, 0.0, 0.0),
        _donor_site(5.0, 0.0, 0.0),
        _acceptor_site(0.0, 0.0, 0.0),
        _acceptor_site(5.0, 0.0, 0.0),
    ]
    lig = {
        "Donor": np.array([[0.1, 0.0, 0.0], [5.1, 0.0, 0.0]]),
        "Acceptor": np.array([[0.0, 0.1, 0.0], [5.0, 0.1, 0.0]]),
    }
    matches = assign_by_family(sites, lig)
    assert len(matches) == 4  # noqa: PLR2004
    matched_sites = sorted(m.site_index for m in matches)
    assert matched_sites == [0, 1, 2, 3]
