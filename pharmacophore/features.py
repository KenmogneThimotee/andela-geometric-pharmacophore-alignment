"""Perceive RDKit pharmacophore features and map to target families."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures

# Maps RDKit BaseFeatures.fdef families to the four target families.
FAMILY_MAP: dict[str, str] = {
    "Donor": "Donor",
    "Acceptor": "Acceptor",
    "Aromatic": "Aromatic",
    "Hydrophobe": "Hydrophobe",
    "LumpedHydrophobe": "Hydrophobe",
}

TARGET_FAMILIES: tuple[str, ...] = ("Donor", "Acceptor", "Hydrophobe", "Aromatic")


@lru_cache(maxsize=1)
def _factory() -> ChemicalFeatures.BuildFeatureFactory:
    fdef_path = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    return ChemicalFeatures.BuildFeatureFactory(fdef_path)


def perceive_ligand_features(
    mol, conf_id: int = 0
) -> dict[str, np.ndarray]:
    """Return a mapping ``family -> (k, 3) ndarray`` of pharmacophore
    feature positions for ``mol``'s conformer ``conf_id``.

    Only the four target families are kept; everything else is ignored.
    """
    factory = _factory()
    raw = factory.GetFeaturesForMol(mol, confId=conf_id)

    buckets: dict[str, list[np.ndarray]] = {f: [] for f in TARGET_FAMILIES}
    for feat in raw:
        mapped = FAMILY_MAP.get(feat.GetFamily())
        if mapped is None:
            continue
        pos = feat.GetPos(conf_id)
        buckets[mapped].append(np.array([pos.x, pos.y, pos.z], dtype=float))

    out: dict[str, np.ndarray] = {}
    for f, pts in buckets.items():
        out[f] = np.array(pts, dtype=float) if pts else np.zeros((0, 3), dtype=float)
    return out
