"""Generate an ensemble of 3D conformers (ETKDG + MMFF) for a SMILES-derived mol."""

from __future__ import annotations

import logging

from rdkit.Chem import AllChem

log = logging.getLogger(__name__)


def generate_conformers(mol, n: int, seed: int) -> Chem.Mol:
    """Embed ``n`` conformers, MMFF-optimize, strip Hs.

    The returned ``Chem.Mol`` has the heavy-atom graph (Hs removed) and
    ``n`` (or fewer) 3D conformers attached.
    """
    mol_h = mol.__class__()  # placeholder; replaced below
    mol_h = AllChem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.pruneRmsThresh = 0.1  # very small pruning → more diverse conformers
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True

    cid = AllChem.EmbedMultipleConfs(mol_h, numConfs=n, params=params)
    if cid == -1:
        # Last-resort: relax parameters and retry
        log.warning("ETKDG failed for seed=%d; retrying with relaxed params", seed)
        params2 = AllChem.ETKDGv3()
        params2.randomSeed = int(seed) + 1
        params2.pruneRmsThresh = 0.1
        cid = AllChem.EmbedMultipleConfs(mol_h, numConfs=n, params=params2)

    if cid == -1 or mol_h.GetNumConformers() == 0:
        raise RuntimeError(
            f"RDKit could not embed any conformers for seed={seed}"
        )

    # MMFF optimize each conformer; per-conformer result is
    # ``(flag, energy)`` with flag in {0=converged, 1=more iters needed,
    # -1=forcefield unavailable}. Drop only the -1 cases — flag=1 means
    # the conformer just didn't fully minimize, but it's still usable.
    results = AllChem.MMFFOptimizeMoleculeConfs(
        mol_h,
        maxIters=200,
        mmffVariant="MMFF94",
        numThreads=0,
    )
    bad = [i for i, (flag, _energy) in enumerate(results) if flag == -1]
    if bad:
        log.info("Dropping %d conformers with unavailable MMFF (seed=%d)", len(bad), seed)
        for i in sorted(bad, reverse=True):
            mol_h.RemoveConformer(i)

    if mol_h.GetNumConformers() == 0:
        raise RuntimeError(
            f"All conformers failed MMFF optimization for seed={seed}"
        )

    return AllChem.RemoveHs(mol_h)
