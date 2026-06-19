"""Closed-form Kabsch rotation + translation between two 3D point sets.

Solves ``argmin_{R, t}  ||Q - (R @ P + t)||_F^2`` with ``R in SO(3)``.
Handles degenerate cases (1 or 2 points, collinear) by constructing a
frame from the principal axis.
"""

from __future__ import annotations

import numpy as np

_COLLINEAR_EPS = 1e-9
_REFERENCE_VECS = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))


def kabsch(
    P: np.ndarray, Q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute the rigid transform that aligns ``P`` to ``Q``.

    Returns
    -------
    R : (3, 3) ndarray
        Rotation matrix (det = +1).
    t : (3,) ndarray
        Translation such that ``R @ P_i + t`` is close to ``Q_i``.
    rmsd : float
        Root-mean-square distance between transformed P and Q.

    Raises
    ------
    ValueError
        If ``P`` (and ``Q``) have fewer than 1 row.
    """
    P = np.asarray(P, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if P.shape[0] != Q.shape[0]:
        raise ValueError(
            f"P and Q must have the same number of rows (got {P.shape[0]} vs {Q.shape[0]})"
        )
    if P.shape[0] < 1:
        raise ValueError("Kabsch needs at least 1 matched pair")

    p_centroid = P.mean(axis=0)
    q_centroid = Q.mean(axis=0)
    Pc = P - p_centroid
    Qc = Q - q_centroid

    if P.shape[0] == 1:
        R = np.eye(3)
        t = q_centroid - R @ p_centroid
        return R, t, 0.0

    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)

    # Sign correction: ensures det(R) = +1, not -1 (handles reflection)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T

    # Collinear / near-collinear: SVD leaves a tiny singular value; the
    # frame is underdetermined. Re-orthogonalize via cross-product frame.
    if P.shape[0] < 3 or S[-1] < _COLLINEAR_EPS * S[0]:
        R = _orthogonalize_from_axis(R, Pc)

    t = q_centroid - R @ p_centroid
    transformed = (R @ P.T).T + t
    rmsd = float(np.sqrt(np.mean(np.sum((Q - transformed) ** 2, axis=1))))
    return R, t, rmsd


def _orthogonalize_from_axis(R: np.ndarray, Pc: np.ndarray) -> np.ndarray:
    """Build a valid rotation by completing a frame around the principal axis
    of ``Pc`` (used when SVD is degenerate).
    """
    # The first column of R is the best-fit direction; keep it.
    axis = R[:, 0] / max(np.linalg.norm(R[:, 0]), 1e-12)
    for ref in _REFERENCE_VECS:
        proj = np.dot(ref, axis) * axis
        perp = ref - proj
        norm = np.linalg.norm(perp)
        if norm > 1e-6:
            second = perp / norm
            break
    else:  # pragma: no cover - axis aligned with both reference vectors
        second = np.array([0.0, 0.0, 1.0])
    third = np.cross(axis, second)
    R_new = np.column_stack([axis, second, third])
    # Final sign correction so det(R) = +1.
    if np.linalg.det(R_new) < 0:
        R_new[:, 2] *= -1
    return R_new
