"""Subprocess entry point for a single training run.

Usage:
    python -m eugene_plexus_trainer.engine.run_entry <run_dir> <data_root> <checkpoint_dir>

The trainer service spawns this per run so a training crash (OOM, CUDA fault) is isolated
to the child and never takes down the control plane. torch is imported here (in the
child), not in the service process.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print("usage: run_entry <run_dir> <data_root> <checkpoint_dir>", file=sys.stderr)
        return 2
    from .loop import run_training

    run_training(Path(argv[1]), data_root=Path(argv[2]), checkpoint_dir=Path(argv[3]))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv))
