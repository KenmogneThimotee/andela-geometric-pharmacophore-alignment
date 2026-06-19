"""Tests for pharmacophore.icp."""

import numpy as np
import pytest

from pharmacophore.config import AlignConfig
from pharmacophore.data_structures import InteractionSite
from pharmacophore.icp import align_conformer_to_sites


def _donor(x, y, z, w=1.0):
    return InteractionSite(family="Donor", x=x, y=y, z=z, weight=w)


def _acceptor(x, y, z, w=1.0):
    return InteractionSite(family="Acceptor", x=x, y=y, z=z, weight=w)


def _cfg(**kw):
    return AlignConfig(**{**dict(num_conformers=1, max_icp_iters=50), **kw})


def test_icp_aligns_single_donor_pair():
    # Conformer has 1 donor atom at the origin; site is at (1, 0, 0).
    coords = np.array([[0.0, 0.0, 0.0]])
    sites = [_donor(1.0, 0.0, 0.0, w=1.0)]
    lig = {"Donor": np.array([[0.0, 0.0, 0.0]])}
    new_coords, R, t, score, contribs = align_conformer_to_sites(
        coords, sites, lig, _cfg()
    )
    # Donor atom should now be near (1, 0, 0)
    np.testing.assert_allclose(new_coords, [[1.0, 0.0, 0.0]], atol=1e-3)
    assert score == pytest.approx(1.0, abs=1e-3)
    assert contribs[0] == pytest.approx(1.0, abs=1e-3)
    # R is a valid rotation
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)


def test_icp_recovers_known_rotation():
    # Conformer: 4 donor atoms arranged as a non-symmetric tetrahedron-like
    # shape (avoids rotational degeneracy of squares).
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.3], [0.2, 1.1, -0.4], [-0.3, 0.5, 1.2]]
    )
    # Apply a known rotation + translation to map them to a tilted tetrahedron.
    theta = 0.5
    R_true = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    t_true = np.array([2.0, -1.0, 0.5])
    target_coords = (R_true @ coords.T).T + t_true
    # Sites placed at the target donor positions
    sites = [
        _donor(*target_coords[0]),
        _donor(*target_coords[1]),
        _donor(*target_coords[2]),
        _donor(*target_coords[3]),
    ]
    lig = {"Donor": coords.copy()}
    new_coords, R, t, score, contribs = align_conformer_to_sites(
        coords, sites, lig, _cfg()
    )
    # After alignment, donor atoms should be near the target positions
    for tgt, actual in zip(target_coords, new_coords, strict=True):
        np.testing.assert_allclose(actual, tgt, atol=1e-2)
    # Each site should have ~full score (d~0)
    for c in contribs:
        assert c == pytest.approx(1.0, abs=1e-2)


def test_icp_handles_no_matching_features():
    # No ligand features for the site's family
    coords = np.array([[0.0, 0.0, 0.0]])
    sites = [_donor(1.0, 0.0, 0.0, w=1.0)]
    lig = {"Donor": np.zeros((0, 3))}
    new_coords, R, t, score, contribs = align_conformer_to_sites(
        coords, sites, lig, _cfg()
    )
    # No alignment; coords should be unchanged
    np.testing.assert_allclose(new_coords, coords)
    # Score is zero (no matching features)
    assert score == 0.0
    assert contribs[0] == 0.0


def test_icp_handles_no_sites():
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sites: list = []
    lig = {"Donor": np.array([[0.0, 0.0, 0.0]])}
    new_coords, R, t, score, contribs = align_conformer_to_sites(
        coords, sites, lig, _cfg()
    )
    # No alignment possible
    np.testing.assert_allclose(new_coords, coords)
    assert score == 0.0
    assert len(contribs) == 0


def test_icp_respects_max_iters():
    # Sanity: even with very few iters, the function should return.
    coords = np.array([[0.0, 0.0, 0.0]])
    sites = [_donor(1.0, 0.0, 0.0)]
    lig = {"Donor": np.array([[0.0, 0.0, 0.0]])}
    new_coords, R, t, score, contribs = align_conformer_to_sites(
        coords, sites, lig, _cfg(max_icp_iters=2)
    )
    # Just check it returns without crashing
    assert new_coords.shape == coords.shape


def test_icp_with_multiple_families():
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    )
    sites = [
        _donor(0.0, 0.0, 0.0),
        _acceptor(1.0, 0.0, 0.0),
    ]
    lig = {
        "Donor": np.array([[0.0, 0.0, 0.0]]),
        "Acceptor": np.array([[1.0, 0.0, 0.0]]),
    }
    new_coords, R, t, score, contribs = align_conformer_to_sites(
        coords, sites, lig, _cfg()
    )
    # The donor atom (index 0 in coords) and acceptor atom (index 1)
    # should be aligned to their respective sites.
    np.testing.assert_allclose(new_coords[0], [0.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(new_coords[1], [1.0, 0.0, 0.0], atol=1e-3)
    assert score == pytest.approx(2.0, abs=1e-2)  # both sites at d~0
