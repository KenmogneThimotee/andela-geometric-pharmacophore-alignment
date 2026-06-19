"""Scoring and clash detection."""

from __future__ import annotations

import numpy as np

from pharmacophore.data_structures import ExcludedVolume, InteractionSite


def score_pose(
    coords: np.ndarray,
    sites: list[InteractionSite],
    lig_features: dict[str, np.ndarray],
    sigma: float = 1.25,
) -> tuple[float, np.ndarray]:
    """Compute the Gaussian pharmacophore score for a docked pose.

    Parameters
    ----------
    coords : (N, 3) ndarray
        Heavy-atom coordinates of the conformer (unused directly; included
        for API symmetry / future extensions). Only the feature positions
        from ``lig_features`` matter.
    sites : list[InteractionSite]
        Pharmacophore sites to score against.
    lig_features : dict
        Mapping of family name → (k, 3) feature positions for the conformer.
    sigma : float
        Gaussian width (default 1.25 Å per the task spec).

    Returns
    -------
    total : float
        Sum of ``w_i * exp(-(d_i/sigma)^2)`` across all sites, in
        ``[0, sum(weights)]``.
    contribs : (S,) ndarray
        Per-site contribution (S = number of sites).
    """
    contribs = np.empty(len(sites), dtype=float)
    total = 0.0
    for i, site in enumerate(sites):
        atoms = lig_features.get(site.family)
        if atoms is None or len(atoms) == 0:
            contribs[i] = 0.0
            continue
        d = float(np.min(np.linalg.norm(atoms - site.position, axis=1)))
        c = site.weight * np.exp(-((d / sigma) ** 2))
        contribs[i] = c
        total += c
    return float(total), contribs


def has_clash(
    coords: np.ndarray,
    excluded: list[ExcludedVolume],
    threshold: float = 1.1,
) -> bool:
    """Return True if any atom in ``coords`` is closer than ``threshold`` to
    any excluded-volume center.
    """
    if not excluded:
        return False
    coords = np.asarray(coords, dtype=float)
    centers = np.array([e.center for e in excluded], dtype=float)  # (E, 3)
    # Pairwise squared distances (N, E) — no sqrt.
    diff = coords[:, None, :] - centers[None, :, :]
    d2 = np.einsum("nki,nki->nk", diff, diff)
    return bool(d2.min() < threshold * threshold)
