#!/usr/bin/env python3
"""Run four LSTM trainings in order: Andover h16/h32, Brockton h16/h32 (H=96, standard load scaling)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT / "train_lstm_temp_dmo.py"
WANDB_PROJECT = "building_load_final"

# (building, hidden_size)
RUNS: list[tuple[str, int]] = [
    ("andover", 16),
    ("andover", 32),
    ("brockton", 16),
    ("brockton", 32),
]


def main() -> None:
    for building, hidden_size in RUNS:
        cmd = [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--building",
            building,
            "--horizon",
            "96",
            "--validate-every",
            "15",
            "--epochs",
            "30",
            "--hidden-size",
            str(hidden_size),
            "--load-scale",
            "standard",
            "--wandb-project",
            WANDB_PROJECT,
            "--register-index",
        ]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(ROOT))


if __name__ == "__main__":
    main()
