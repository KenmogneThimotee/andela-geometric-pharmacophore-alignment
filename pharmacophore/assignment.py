"""Type-aware bipartite matching between sites and ligand features.

For each family independently, builds a squared-distance cost matrix,
pads it to square, and runs ``scipy.optimize.linear_sum_assignment``.
Padding matches (cost >= BIG) are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from pharmacophore.data_structures import InteractionSite
from pharmacophore.features import TARGET_FAMILIES

# Padding cost: large enough that the solver never prefers it over a real
# match for nearby atoms, but small enough not to swamp the cost matrix.
# (3*sigma)^2 is the squared distance at which the Gaussian penalty is
# ~exp(-9) ~ 1e-4, i.e. effectively zero.
_BIG = (3.0 * 1.25) ** 2  # 14.0625


@dataclass(frozen=True)
class Match:
    site_index: int
    lig_index: int


def assign_by_family(
    sites: list[InteractionSite],
    lig_features: dict[str, np.ndarray],
) -> list[Match]:
    """For each pharmacophore family, run Hungarian assignment of sites to
    ligand features. Returns the union of matches (one per assigned pair).
    """
    if not sites:
        return []

    # Bucket sites by family, preserving global site index.
    by_family: dict[str, list[int]] = {f: [] for f in TARGET_FAMILIES}
    for i, site in enumerate(sites):
        by_family.setdefault(site.family, []).append(i)

    matches: list[Match] = []
    for family, site_indices in by_family.items():
        atoms = lig_features.get(family)
        if atoms is None or len(atoms) == 0 or not site_indices:
            continue

        sites_f = np.array([sites[i].position for i in site_indices], dtype=float)
        atoms_f = atoms

        m, n = len(sites_f), len(atoms_f)
        big = _BIG
        if m == n:
            cost = ((sites_f[:, None, :] - atoms_f[None, :, :]) ** 2).sum(-1)
        elif m < n:
            # Pad rows with BIG
            base = ((sites_f[:, None, :] - atoms_f[None, :, :]) ** 2).sum(-1)
            cost = np.full((n, n), big, dtype=float)
            cost[:m, :n] = base
        else:
            # m > n: pad columns with BIG
            base = ((sites_f[:, None, :] - atoms_f[None, :, :]) ** 2).sum(-1)
            cost = np.full((m, m), big, dtype=float)
            cost[:m, :n] = base

        row_idx, col_idx = linear_sum_assignment(cost)
        for r, c in zip(row_idx, col_idx, strict=True):
            if cost[r, c] >= big:
                continue
            matches.append(Match(site_index=site_indices[r], lig_index=int(c)))

    return matches
