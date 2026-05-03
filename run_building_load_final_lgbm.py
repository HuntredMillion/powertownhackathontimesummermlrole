#!/usr/bin/env python3
"""Run four LightGBM trainings: Andover/Brockton × (500, lr 0.05) then (1000, lr 0.05)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT / "train_lgbm_temp_dmo.py"
WANDB_PROJECT = "building_load_final"

# (building, n_estimators, learning_rate)
RUNS: list[tuple[str, int, float]] = [
    ("andover", 500, 0.05),
    ("andover", 1000, 0.05),
    ("brockton", 500, 0.05),
    ("brockton", 1000, 0.05),
]


def main() -> None:
    for building, n_estimators, learning_rate in RUNS:
        cmd = [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--building",
            building,
            "--n-estimators",
            str(n_estimators),
            "--learning-rate",
            str(learning_rate),
            "--wandb-project",
            WANDB_PROJECT,
            "--register-index",
            "--horizon",
            "96",
            "--load-scale",
            "standard",
            "--num-leaves",
            "31",
        ]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(ROOT))


if __name__ == "__main__":
    main()
