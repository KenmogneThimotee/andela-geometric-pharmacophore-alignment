"""Core data structures for pharmacophore docking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from rdkit.Chem import Mol


@dataclass
class InteractionSite:
    family: str
    x: float
    y: float
    z: float
    weight: float
    position: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.position = np.array([self.x, self.y, self.z], dtype=float)


@dataclass
class ExcludedVolume:
    x: float
    y: float
    z: float
    radius: float
    center: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.center = np.array([self.x, self.y, self.z], dtype=float)


@dataclass
class Target:
    name: str
    smiles: str
    sites: list[InteractionSite]
    excluded: list[ExcludedVolume]


@dataclass
class Pose:
    mol: Mol
    target_name: str
    R: np.ndarray
    t: np.ndarray
    score: float
    sites_matched: int
