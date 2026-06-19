"""CLI entry point for the geometric pharmacophore alignment pipeline."""

from __future__ import annotations

import logging
import sys

from pharmacophore.config import config_from_args
from pharmacophore.io_json import load_targets
from pharmacophore.pipeline import run_all
from pharmacophore.writer import write_sdf


def main(argv: list[str] | None = None) -> None:
    cfg = config_from_args(argv if argv is not None else sys.argv[1:])

    logging.basicConfig(
        level=logging.DEBUG if cfg.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    log = logging.getLogger("pharmacophore")

    log.info("Loading targets from %s", cfg.input_path)
    targets = load_targets(cfg.input_path)
    log.info("Loaded %d targets", len(targets))

    poses = run_all(targets, cfg, log)
    log.info("Docked %d / %d targets", len(poses), len(targets))

    write_sdf(poses, cfg.output_path)
    log.info("Wrote %d poses to %s", len(poses), cfg.output_path)


if __name__ == "__main__":
    main()
