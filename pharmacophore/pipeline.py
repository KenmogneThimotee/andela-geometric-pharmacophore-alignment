"""Top-level orchestration: dock one or all targets."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
from rdkit import Chem

from pharmacophore.config import AlignConfig
from pharmacophore.conformers import generate_conformers
from pharmacophore.data_structures import Pose, Target
from pharmacophore.features import perceive_ligand_features
from pharmacophore.icp import align_conformer_to_sites
from pharmacophore.scoring import has_clash, score_pose

log = logging.getLogger(__name__)


def _seed_transforms(
    coords: np.ndarray,
    target: Target,
    lig_feats: dict[str, np.ndarray],
    cfg: AlignConfig,
):
    """Yield multiple initial (coords, R, t) seeds for ICP.

    Each is a 3-tuple; the function first does the per-type-centroid
    alignment, then returns the centroid-aligned coords. We yield:
    1. Per-type centroid alignment (the natural seed)
    2. A few random rotations around the centroid to escape local minima
    """
    # First, the per-type-centroid seed.
    R_c, t_c = _per_type_centroid_seed(coords, target.sites, lig_feats)
    seeded = (R_c @ coords.T).T + t_c
    yield seeded, R_c, t_c
    # Then a handful of random rotations of the seeded coords.
    rng = np.random.default_rng(cfg.seed)
    n_random = 6
    for _ in range(n_random):
        axis = rng.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-12)
        angle = rng.uniform(0, 2 * np.pi)
        R_rand = _axis_angle_to_rotation(axis, angle)
        rotated = (R_rand @ seeded.T).T
        R_total = R_rand @ R_c
        yield rotated, R_total, t_c


def _axis_angle_to_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' rotation formula."""
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _align_from_seed(
    coords: np.ndarray,
    sites: list,
    lig_feats: dict[str, np.ndarray],
    cfg: AlignConfig,
    seeded_coords: np.ndarray,
    seed_R: np.ndarray,
    seed_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Run ICP starting from an already-seeded coord set.

    The ``seed_R`` and ``seed_t`` are the transform that takes ``coords`` to
    ``seeded_coords``; we apply it to the feature positions too so the
    Hungarian matches see the seeded geometry.
    """
    from pharmacophore.assignment import assign_by_family
    from pharmacophore.kabsch import kabsch

    cur = seeded_coords.copy()
    # Apply the seed transform to the feature positions so matches see
    # the same geometry as the seeded coords.
    cur_feats = {
        f: (seed_R @ arr.T).T + seed_t
        for f, arr in lig_feats.items()
        if len(arr) > 0
    }
    R_total = seed_R.copy()
    t_total = seed_t.copy()
    prev_rmsd = float("inf")
    for _ in range(cfg.max_icp_iters):
        matches = assign_by_family(sites, cur_feats)
        if not matches:
            break
        P = np.array(
            [cur_feats[sites[m.site_index].family][m.lig_index] for m in matches],
            dtype=float,
        )
        Q = np.array([sites[m.site_index].position for m in matches], dtype=float)
        R_step, t_step, rmsd = kabsch(P, Q)
        cur = (R_step @ cur.T).T + t_step
        cur_feats = {f: (R_step @ arr.T).T + t_step for f, arr in cur_feats.items()}
        R_total = R_step @ R_total
        t_total = R_step @ t_total + t_step
        if abs(prev_rmsd - rmsd) < cfg.icp_tol:
            break
        prev_rmsd = rmsd
    score, contribs = score_pose(cur, sites, cur_feats, sigma=cfg.score_sigma)
    return cur, R_total, t_total, score, contribs


def _per_type_centroid_seed(
    coords: np.ndarray,
    sites: list,
    lig_feats: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-family centroid -> Kabsch seed. Mirrors the implementation in
    ``icp.py`` so we can run the seed without invoking the full ICP.
    """
    from pharmacophore.features import TARGET_FAMILIES
    from pharmacophore.kabsch import kabsch

    P_list: list[np.ndarray] = []
    Q_list: list[np.ndarray] = []
    for family in TARGET_FAMILIES:
        atoms = lig_feats.get(family)
        family_sites = [s for s in sites if s.family == family]
        if atoms is None or len(atoms) == 0 or not family_sites:
            continue
        lig_centroid = atoms.mean(axis=0)
        weights = np.array([s.weight for s in family_sites], dtype=float)
        s_sum = weights.sum()
        if s_sum > 0:
            weights = weights / s_sum
        else:
            weights = np.ones_like(weights) / len(weights)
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
        return np.eye(3), Q[0] - P[0]
    R, t, _ = kabsch(P, Q)
    return R, t

log = logging.getLogger(__name__)

# Escalating conformer-count retries when the first attempt yields no
# non-clashing pose. The first attempt uses ``cfg.num_conformers``; each
# subsequent attempt doubles it. Seeds differ per attempt to encourage
# diversity.
_RETRY_SEED_OFFSETS: tuple[int, ...] = (0, 1, 2)
_RETRY_DOUBLINGS: tuple[int, ...] = (1, 2, 4)


def dock_target(
    target: Target,
    cfg: AlignConfig,
    log_: logging.Logger | None = None,
) -> Pose | None:
    """Dock a single target. Returns the best non-clashing pose, or None."""
    log_ = log_ or log

    mol = Chem.MolFromSmiles(target.smiles)
    if mol is None:
        log_.warning("Skipping %s: SMILES parse failed", target.name)
        return None

    best_pose: Pose | None = None

    for attempt_idx, (seed_off, doubling) in enumerate(
        zip(_RETRY_SEED_OFFSETS, _RETRY_DOUBLINGS, strict=True)
    ):
        seed = (cfg.seed + seed_off) & 0xFFFFFFFF
        n_confs = cfg.num_conformers * doubling
        try:
            mol_with_confs = generate_conformers(mol, n_confs, seed)
        except RuntimeError as e:
            log_.warning("Skipping %s: %s", target.name, e)
            return None

        n_attempt_confs = mol_with_confs.GetNumConformers()
        # Snapshot the conformer IDs at the start of the attempt. As we
        # accept poses, we'll mutate the mol (SetPositions, RemoveConformer)
        # which can change IDs.
        attempt_conf_ids = [c.GetId() for c in mol_with_confs.GetConformers()]
        log_.info(
            "%s: attempt %d — %d conformers (seed=%d, ids=%s)",
            target.name,
            attempt_idx + 1,
            n_attempt_confs,
            seed,
            attempt_conf_ids,
        )

        # Collect all valid (non-clashing) candidates first; only after
        # iterating every conformer do we materialize the best one onto
        # the mol. This avoids mutating the mol mid-iteration.

        # Collect all valid (non-clashing) candidates first; only after
        # iterating every conformer do we materialize the best one onto
        # the mol. This avoids mutating the mol mid-iteration.
        candidates: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for c in attempt_conf_ids:
            try:
                conf = mol_with_confs.GetConformer(c)
            except ValueError:
                log_.warning("conformer id %d missing in %s; skipping", c, target.name)
                continue
            coords = conf.GetPositions()
            lig_feats = perceive_ligand_features(mol_with_confs, conf_id=c)
            # Try multiple initial seeds per conformer; ICP can converge
            # to a clash, so diversifying seeds helps find a valid pose.
            for seed_coords, seed_R, seed_t in _seed_transforms(coords, target, lig_feats, cfg):
                new_coords, R, t, score, _contribs = _align_from_seed(
                    coords, target.sites, lig_feats, cfg, seed_coords, seed_R, seed_t
                )
                if has_clash(new_coords, target.excluded, cfg.excluded_threshold):
                    continue
                candidates.append((score, c, R, t, new_coords))

        if not candidates:
            continue

        # Pick the best candidate across all attempts so far.
        best_in_attempt = max(candidates, key=lambda x: x[0])
        if best_pose is None or best_in_attempt[0] > best_pose.score:
            score, cid, R, t, new_coords = best_in_attempt
            target_conf = mol_with_confs.GetConformer(cid)
            target_conf.SetPositions(new_coords)
            other_ids = [c for c in attempt_conf_ids if c != cid]
            for other_cid in sorted(other_ids, reverse=True):
                mol_with_confs.RemoveConformer(other_cid)
            best_pose = Pose(
                mol=mol_with_confs,
                target_name=target.name,
                R=R,
                t=t,
                score=score,
                sites_matched=0,  # recomputed in next pass if needed
            )

        if best_pose is not None:
            return best_pose

    log_.warning(
        "Skipping %s: no non-clashing pose after %d attempts",
        target.name,
        len(_RETRY_DOUBLINGS),
    )
    return None


def run_all(
    targets: Iterable[Target],
    cfg: AlignConfig,
    log_: logging.Logger | None = None,
) -> list[Pose]:
    """Dock every target in order. Returns poses in input order; missing
    targets are silently skipped (logged).
    """
    log_ = log_ or log
    poses: list[Pose] = []
    for target in targets:
        pose = dock_target(target, cfg, log_)
        if pose is not None:
            log_.info("%s: docked, score=%.4f", pose.target_name, pose.score)
            poses.append(pose)
    return poses
