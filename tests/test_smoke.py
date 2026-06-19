"""End-to-end smoke test: run the pipeline on targets.json and verify the SDF.

Skipped automatically if /root/data/targets.json is not present (e.g. when
running tests on a developer machine). On the actual evaluation harness,
that file is mounted and the smoke test exercises the real path.
"""

import os

import numpy as np
import pytest
from rdkit import Chem

from pharmacophore.config import AlignConfig
from pharmacophore.io_json import load_targets
from pharmacophore.pipeline import run_all
from pharmacophore.writer import write_sdf


# Both /root/data/targets.json (eval harness) and the in-tree targets.json
# (developer workflow) are valid input paths.
_CANDIDATE_INPUTS = (
    "/root/data/targets.json",
    os.path.join(os.path.dirname(__file__), "..", "targets.json"),
)
_TMP_OUT = "/tmp/docked_poses.sdf"


def _pick_input() -> str | None:
    for p in _CANDIDATE_INPUTS:
        if os.path.exists(p):
            return p
    return None


@pytest.mark.skipif(_pick_input() is None, reason="no targets file available")
def test_end_to_end_dock_and_verify():
    import logging

    cfg = AlignConfig(
        num_conformers=50,
        max_icp_iters=50,
        excluded_threshold=1.1,
        input_path=_pick_input(),
        output_path=_TMP_OUT,
        seed=0xC0FFEE,
    )
    targets = load_targets(cfg.input_path)
    assert len(targets) > 0
    poses = run_all(targets, cfg, logging.getLogger("test"))
    assert 0 < len(poses) <= len(targets)

    write_sdf(poses, cfg.output_path)
    supplier = Chem.SDMolSupplier(cfg.output_path, removeHs=False)
    mols = [m for m in supplier if m is not None]
    assert len(mols) == len(poses)

    for pose, mol in zip(poses, mols, strict=True):
        target = next(t for t in targets if t.name == pose.target_name)
        ref = Chem.MolFromSmiles(target.smiles)
        coords = mol.GetConformer().GetPositions()

        # Atom and bond topology preserved
        assert mol.GetNumAtoms() == ref.GetNumAtoms(), (  # noqa: PLR2004
            target.name,
            mol.GetNumAtoms(),
            ref.GetNumAtoms(),
        )
        assert mol.GetNumBonds() == ref.GetNumBonds(), (  # noqa: PLR2004
            target.name,
            mol.GetNumBonds(),
            ref.GetNumBonds(),
        )

        # Excluded volume clash check
        for ev in target.excluded:
            d = float(np.min(np.linalg.norm(coords - ev.center, axis=1)))
            assert d >= 1.1 - 1e-6, (target.name, d)

        # Score is non-negative
        assert float(mol.GetProp("docking_score")) >= 0.0
