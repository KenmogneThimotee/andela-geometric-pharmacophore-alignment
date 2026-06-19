"""Iterative Closest Point alignment with type-aware Hungarian assignment.

Seeds the alignment with a per-family centroid transform, then alternates
between (a) solving the type-aware matching and (b) computing the Kabsch
rigid transform that aligns the matched pairs.
"""

from __future__ import annotations

import numpy as np

from pharmacophore.assignment import assign_by_family
from pharmacophore.config import AlignConfig
from pharmacophore.data_structures import InteractionSite
from pharmacophore.features import TARGET_FAMILIES
from pharmacophore.kabsch import kabsch
from pharmacophore.scoring import score_pose


def align_conformer_to_sites(
    coords: np.ndarray,
    sites: list[InteractionSite],
    lig_features: dict[str, np.ndarray],
    cfg: AlignConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Align ``coords`` to the pharmacophore defined by ``sites``.

    Returns ``(new_coords, R_total, t_total, score, contribs)``.
    """
    coords = np.asarray(coords, dtype=float).copy()
    # Work on a local copy of features so we can transform them in lock-step
    # with the conformer (matches in the ICP loop must reference the *current*
    # feature positions, not the original ones).
    cur_features: dict[str, np.ndarray] = {
        f: arr.copy() for f, arr in lig_features.items() if len(arr) > 0
    }
    if not sites:
        R_total = np.eye(3)
        t_total = np.zeros(3)
        return coords, R_total, t_total, 0.0, np.array([])

    # 1. Initial transform: per-type centroid alignment.
    R_total, t_total = _per_type_centroid_seed(coords, sites, cur_features)
    coords, cur_features = _apply_transform(coords, cur_features, R_total, t_total)

    # 2. ICP loop.
    prev_rmsd = float("inf")
    for _it in range(cfg.max_icp_iters):
        matches = assign_by_family(sites, cur_features)
        if not matches:
            break
        P = np.array(
            [cur_features[sites[m.site_index].family][m.lig_index] for m in matches],
            dtype=float,
        )
        Q = np.array([sites[m.site_index].position for m in matches], dtype=float)

        R_step, t_step, rmsd = kabsch(P, Q)
        R_total = R_step @ R_total
        t_total = R_step @ t_total + t_step
        coords, cur_features = _apply_transform(
            coords, cur_features, R_step, t_step
        )

        if abs(prev_rmsd - rmsd) < cfg.icp_tol:
            break
        prev_rmsd = rmsd

    # 3. Score the final pose using all sites (including unmatched families).
    score, contribs = score_pose(coords, sites, cur_features, sigma=cfg.score_sigma)
    return coords, R_total, t_total, score, contribs


def _apply_transform(
    coords: np.ndarray,
    features: dict[str, np.ndarray],
    R: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    new_coords = (R @ coords.T).T + t
    new_features = {
        f: (R @ arr.T).T + t for f, arr in features.items()
    }
    return new_coords, new_features


def _per_type_centroid_seed(
    coords: np.ndarray,
    sites: list[InteractionSite],
    lig_features: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Build a seed rigid transform from per-family centroid pairs.

    For each family, take the centroid of ligand features of that family
    and the (weighted) centroid of sites of that family; then run Kabsch
    on the resulting 4-or-fewer point pairs. Families with no ligand
    features or no sites are skipped.
    """
    P_list: list[np.ndarray] = []
    Q_list: list[np.ndarray] = []
    for family in TARGET_FAMILIES:
        atoms = lig_features.get(family)
        family_sites = [s for s in sites if s.family == family]
        if atoms is None or len(atoms) == 0 or not family_sites:
            continue
        lig_centroid = atoms.mean(axis=0)
        weights = np.array([s.weight for s in family_sites], dtype=float)
        weights = weights / weights.sum() if weights.sum() > 0 else np.ones_like(weights) / len(weights)
        site_centroid = np.average(
            np.array([s.position for s in family_sites]), axis=0, weights=weights
        )
        P_list.append(lig_centroid)
        Q_list.append(site_centroid)

    if not P_list:
        return np.eye(3), np.zeros(3)

    P = np.array(P_list, dtype=float)
    Q = np.array(Q_list, dtype=float)
    if len(P) < 2:
        # Translation only.
        return np.eye(3), Q[0] - P[0]
    R, t, _rmsd = kabsch(P, Q)
    return R, t
