"""Load pharmacophore targets from a JSON file (preserves key order)."""

from __future__ import annotations

import json
from pathlib import Path

from pharmacophore.data_structures import ExcludedVolume, InteractionSite, Target


def load_targets(path: str) -> list[Target]:
    """Read a targets JSON file and return a list of :class:`Target` in
    the order they appear in the file.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"targets file not found: {path}")
    with p.open() as f:
        raw = json.load(f)

    targets: list[Target] = []
    for name, entry in raw.items():
        sites = [
            InteractionSite(
                family=s["family"],
                x=float(s["x"]),
                y=float(s["y"]),
                z=float(s["z"]),
                weight=float(s["weight"]),
            )
            for s in entry.get("interaction_sites", [])
        ]
        excluded = [
            ExcludedVolume(
                x=float(e["x"]),
                y=float(e["y"]),
                z=float(e["z"]),
                radius=float(e["radius"]),
            )
            for e in entry.get("excluded_volumes", [])
        ]
        targets.append(
            Target(
                name=name,
                smiles=entry["smiles"],
                sites=sites,
                excluded=excluded,
            )
        )
    return targets
