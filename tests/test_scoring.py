"""Tests for pharmacophore.scoring."""

import math

import numpy as np
import pytest

from pharmacophore.data_structures import ExcludedVolume, InteractionSite
from pharmacophore.scoring import has_clash, score_pose


def _site(family, x, y, z, w=1.0):
    return InteractionSite(family=family, x=x, y=y, z=z, weight=w)


def _ev(x, y, z, r=1.2):
    return ExcludedVolume(x=x, y=y, z=z, radius=r)


def test_score_zero_distance_yields_full_weight():
    site = _site("Donor", 0.0, 0.0, 0.0, w=2.0)
    lig = {"Donor": np.array([[0.0, 0.0, 0.0]])}
    total, contribs = score_pose(
        coords=np.array([[0.0, 0.0, 0.0]]), sites=[site], lig_features=lig
    )
    assert total == pytest.approx(2.0)
    np.testing.assert_allclose(contribs, [2.0])


def test_score_distance_equal_to_sigma_yields_weight_over_e():
    site = _site("Acceptor", 0.0, 0.0, 0.0, w=1.0)
    lig = {"Acceptor": np.array([[1.25, 0.0, 0.0]])}
    total, _ = score_pose(
        coords=np.array([[1.25, 0.0, 0.0]]), sites=[site], lig_features=lig
    )
    assert total == pytest.approx(1.0 / math.e, abs=1e-9)


def test_score_uses_nearest_atom_of_matching_family():
    site = _site("Donor", 0.0, 0.0, 0.0, w=1.0)
    # Two donor atoms, nearest at distance 0; farther at distance 10.
    lig = {"Donor": np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])}
    total, _ = score_pose(
        coords=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        sites=[site],
        lig_features=lig,
    )
    assert total == pytest.approx(1.0, abs=1e-9)


def test_score_family_mismatch_contributes_zero():
    site = _site("Donor", 0.0, 0.0, 0.0, w=1.0)
    # No Donor atoms in the ligand
    lig = {"Acceptor": np.array([[0.0, 0.0, 0.0]])}
    total, contribs = score_pose(
        coords=np.array([[0.0, 0.0, 0.0]]), sites=[site], lig_features=lig
    )
    assert total == 0.0
    np.testing.assert_allclose(contribs, [0.0])


def test_score_sum_over_multiple_sites():
    sites = [
        _site("Donor", 0.0, 0.0, 0.0, w=1.0),
        _site("Acceptor", 1.0, 0.0, 0.0, w=2.0),
    ]
    lig = {
        "Donor": np.array([[0.0, 0.0, 0.0]]),
        "Acceptor": np.array([[1.0, 0.0, 0.0]]),
    }
    total, _ = score_pose(
        coords=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        sites=sites,
        lig_features=lig,
    )
    assert total == pytest.approx(3.0)


def test_score_large_distance_contributes_near_zero():
    site = _site("Donor", 0.0, 0.0, 0.0, w=1.0)
    lig = {"Donor": np.array([[10.0, 0.0, 0.0]])}
    total, _ = score_pose(
        coords=np.array([[10.0, 0.0, 0.0]]), sites=[site], lig_features=lig
    )
    assert total == pytest.approx(0.0, abs=1e-9)


def test_has_clash_true_when_atom_inside_threshold():
    ev = _ev(0.0, 0.0, 0.0)
    coords = np.array([[0.5, 0.0, 0.0]])  # distance 0.5 < 1.1
    assert has_clash(coords, [ev], threshold=1.1) is True


def test_has_clash_false_when_atom_outside_threshold():
    ev = _ev(0.0, 0.0, 0.0)
    coords = np.array([[1.5, 0.0, 0.0]])  # distance 1.5 > 1.1
    assert has_clash(coords, [ev], threshold=1.1) is False


def test_has_clash_boundary_just_above_threshold_is_safe():
    ev = _ev(0.0, 0.0, 0.0)
    coords = np.array([[1.11, 0.0, 0.0]])
    assert has_clash(coords, [ev], threshold=1.1) is False


def test_has_clash_boundary_just_below_threshold_clashes():
    ev = _ev(0.0, 0.0, 0.0)
    coords = np.array([[1.09, 0.0, 0.0]])
    assert has_clash(coords, [ev], threshold=1.1) is True


def test_has_clash_with_multiple_excluded_volumes():
    ev1 = _ev(0.0, 0.0, 0.0)
    ev2 = _ev(10.0, 0.0, 0.0)
    coords = np.array([[9.5, 0.0, 0.0]])  # clashes with ev2 (d=0.5)
    assert has_clash(coords, [ev1, ev2], threshold=1.1) is True


def test_has_clash_no_excluded_volumes_is_false():
    coords = np.array([[0.0, 0.0, 0.0]])
    assert has_clash(coords, [], threshold=1.1) is False
