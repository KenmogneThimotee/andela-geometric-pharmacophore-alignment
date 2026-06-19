"""Tests for pharmacophore.data_structures."""

import numpy as np
import pytest

from pharmacophore.data_structures import (
    ExcludedVolume,
    InteractionSite,
    Pose,
    Target,
)


def test_interaction_site_stores_family_coords_weight_and_position():
    site = InteractionSite(
        family="Donor", x=1.0, y=2.0, z=3.0, weight=1.5
    )
    assert site.family == "Donor"
    assert site.x == 1.0
    assert site.y == 2.0
    assert site.z == 3.0
    assert site.weight == 1.5
    assert isinstance(site.position, np.ndarray)
    np.testing.assert_array_equal(site.position, np.array([1.0, 2.0, 3.0]))


def test_excluded_volume_stores_coords_and_radius():
    ev = ExcludedVolume(x=0.5, y=-1.5, z=2.5, radius=1.2)
    assert ev.x == 0.5
    assert ev.y == -1.5
    assert ev.z == 2.5
    assert ev.radius == 1.2
    np.testing.assert_array_equal(ev.center, np.array([0.5, -1.5, 2.5]))


def test_target_groups_sites_and_excluded_with_name_and_smiles():
    sites = [
        InteractionSite(family="Donor", x=0, y=0, z=0, weight=1.0),
        InteractionSite(family="Acceptor", x=1, y=0, z=0, weight=0.5),
    ]
    excluded = [ExcludedVolume(x=2.0, y=0, z=0, radius=1.2)]
    target = Target(name="t1", smiles="CCO", sites=sites, excluded=excluded)
    assert target.name == "t1"
    assert target.smiles == "CCO"
    assert target.sites is sites
    assert target.excluded is excluded
    assert len(target.sites) == 2
    assert len(target.excluded) == 1


def test_pose_stores_mol_transform_and_score():
    fake_mol = object()  # Chem.Mol duck-typed; just check attribute storage
    R = np.eye(3)
    t = np.zeros(3)
    pose = Pose(
        mol=fake_mol,  # type: ignore[arg-type]
        target_name="t1",
        R=R,
        t=t,
        score=3.14,
        sites_matched=4,
    )
    assert pose.mol is fake_mol
    assert pose.target_name == "t1"
    np.testing.assert_array_equal(pose.R, R)
    np.testing.assert_array_equal(pose.t, t)
    assert pose.score == 3.14
    assert pose.sites_matched == 4


def test_position_and_center_are_independent_copies():
    site = InteractionSite(family="Donor", x=1.0, y=2.0, z=3.0, weight=1.0)
    site.position[0] = 99.0  # type: ignore[index]
    site2 = InteractionSite(family="Donor", x=1.0, y=2.0, z=3.0, weight=1.0)
    assert site2.position[0] == 1.0  # noqa: PLR2004
