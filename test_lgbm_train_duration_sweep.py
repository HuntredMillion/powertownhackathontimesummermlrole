#!/usr/bin/env python3
"""Sweep train_lgbm_temp_dmo.py over 2-week / 1-month / 3-month train windows (calendar days).

Run from repo root:
  python3 test_lgbm_train_duration_sweep.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = ROOT / "train_lgbm_temp_dmo.py"

# (calendar days, suffix appended to --wandb-run-name)
TRAIN_WINDOWS: list[tuple[int, str]] = [
    (14, "2week"),
    (30, "1month"),
    (90, "3month"),
]


def _base_cmd() -> list[str]:
    return [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--horizon",
        "96",
        "--n-estimators",
        "500",
        "--learning-rate",
        "0.05",
        "--num-leaves",
        "15",
        "--max-depth",
        "-1",
        "--load-scale",
        "standard",
        "--register-index",
        "--min-child-samples",
        "100",
    ]


def main() -> None:
    for days, suffix in TRAIN_WINDOWS:
        cmd_notemp = _base_cmd() + [
            "--building",
            "andover",
            "--wandb-run-name",
            f"lgbm-andover-notemp-dmo-H96-500-15-mc100-{suffix}",
            "--train-calendar-days",
            str(days),
            "--no-temp",
        ]
        print("Running:", " ".join(cmd_notemp), flush=True)
        subprocess.run(cmd_notemp, check=True, cwd=str(ROOT))

        cmd_wtemp = _base_cmd() + [
            "--building",
            "brockton",
            "--wandb-run-name",
            f"lgbm-brockton-wtemp-dmo-H96-500-15-mc100-{suffix}",
            "--train-calendar-days",
            str(days),
        ]
        print("Running:", " ".join(cmd_wtemp), flush=True)
        subprocess.run(cmd_wtemp, check=True, cwd=str(ROOT))


if __name__ == "__main__":
    main()
