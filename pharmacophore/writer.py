"""Write docked poses to an SDF file."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem

from pharmacophore.data_structures import Pose


def write_sdf(poses: list[Pose], path: str) -> None:
    """Write one record per pose to ``path`` (creating parent dirs as
    needed). The input :class:`Pose` objects are not modified.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if not poses:
        # Touch the file so callers can detect an empty result.
        p.write_text("")
        return

    writer = Chem.SDWriter(str(p))
    try:
        for pose in poses:
            mol = Chem.Mol(pose.mol)  # shallow copy to avoid mutating the input
            mol.SetProp("_Name", pose.target_name)
            mol.SetProp("docking_score", f"{pose.score:.6f}")
            writer.write(mol)
    finally:
        writer.close()
