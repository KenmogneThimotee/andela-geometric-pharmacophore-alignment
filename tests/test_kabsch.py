"""Tests for pharmacophore.kabsch."""

import numpy as np
import pytest

from pharmacophore.kabsch import kabsch


def test_identity_points_give_identity_rotation_zero_translation():
    P = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    Q = P.copy()
    R, t, rmsd = kabsch(P, Q)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(t, np.zeros(3), atol=1e-9)
    assert rmsd == pytest.approx(0.0, abs=1e-9)


def test_recovers_known_rotation_and_translation():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(5, 3))
    # Build a known rotation matrix
    theta = 0.7
    R_true = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    t_true = np.array([2.0, -3.0, 1.0])
    Q = (R_true @ P.T).T + t_true
    R, t, rmsd = kabsch(P, Q)
    np.testing.assert_allclose(R, R_true, atol=1e-9)
    np.testing.assert_allclose(t, t_true, atol=1e-9)
    assert rmsd == pytest.approx(0.0, abs=1e-9)


def test_single_point_translation_only():
    P = np.array([[1.0, 2.0, 3.0]])
    Q = np.array([[4.0, 6.0, 9.0]])
    R, t, rmsd = kabsch(P, Q)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(t, np.array([3.0, 4.0, 6.0]), atol=1e-9)
    assert rmsd == pytest.approx(0.0, abs=1e-9)


def test_two_points_produces_valid_rotation():
    P = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    # Two points define a 1D line; rotation is underdetermined but must be valid.
    R, t, rmsd = kabsch(P, P)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(t, np.zeros(3), atol=1e-9)
    assert rmsd == pytest.approx(0.0, abs=1e-9)
    # And det(R) must be +1
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)


def test_collinear_three_points_produces_valid_rotation_with_det_pos_one():
    P = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    Q = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 3.0, 0.0]])
    R, t, rmsd = kabsch(P, Q)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
    # After applying R to P + t, every point should map near Q (small residual)
    mapped = (R @ P.T).T + t
    np.testing.assert_allclose(mapped, Q, atol=1e-6)
    assert rmsd == pytest.approx(0.0, abs=1e-9)


def test_zero_points_raises():
    with pytest.raises(ValueError, match="at least 1"):
        kabsch(np.zeros((0, 3)), np.zeros((0, 3)))


def test_reflection_handled_via_sign_correction():
    """If the true relationship is a reflection, Kabsch must return a valid
    rotation (det=+1), not a reflection (det=-1)."""
    rng = np.random.default_rng(1)
    P = rng.normal(size=(6, 3))
    # Build a reflection across the x-y plane: diag(1, 1, -1); det = -1
    M = np.diag([1.0, 1.0, -1.0])
    Q = (M @ P.T).T
    R, _t, _rmsd = kabsch(P, Q)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
