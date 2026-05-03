#!/usr/bin/env python3
"""Plot per-horizon RMSE and mean bias from a validation/train prediction CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from validation_horizon_metrics import load_validation_csv, per_horizon_rmse_and_mean_bias


def plot_rmse_bias_two_panel(
    metrics: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
) -> None:
    """Save a single figure with RMSE (kW) and mean bias (pred - actual, kW) vs lead."""
    h = metrics["horizon"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, constrained_layout=True)
    axes[0].plot(h, metrics["rmse_kw"], color="#1f77b4", linewidth=1.4)
    axes[0].set_ylabel("RMSE (kW)")
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.35)
    axes[1].axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    axes[1].plot(h, metrics["mean_bias_kw"], color="#d62728", linewidth=1.4)
    axes[1].set_xlabel("Forecast lead (15-min steps)")
    axes[1].set_ylabel("Mean bias (kW)\npred − actual")
    axes[1].grid(True, alpha=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Plot per-horizon RMSE and mean bias from validation_preds CSV"
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to validation_preds_*.csv (default: resolve from --wandb-id under models/)",
    )
    p.add_argument(
        "--wandb-id",
        type=str,
        default=None,
        metavar="ID",
        help="Short W&B id embedded in filename, e.g. 4dpysavh",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG path (default: images/horizon_metrics_<wandb-id or stem>.png)",
    )
    p.add_argument("--title", type=str, default=None, help="Figure title")
    p.add_argument(
        "--split",
        type=str,
        default="test",
        help="Split column value to include (default: test). Use 'train' or '' for all rows.",
    )
    args = p.parse_args()
    split_arg = args.split if args.split else None

    csv_path = args.csv
    if csv_path is None:
        if not args.wandb_id:
            raise SystemExit("Provide --csv or --wandb-id")
        matches = sorted(root.glob(f"models/validation_preds_*_{args.wandb_id}.csv"))
        if not matches:
            raise SystemExit(
                f"No models/validation_preds_*_{args.wandb_id}.csv under {root}"
            )
        if len(matches) > 1:
            raise SystemExit(f"Ambiguous --wandb-id; candidates:\n" + "\n".join(map(str, matches)))
        csv_path = matches[0]

    df = load_validation_csv(csv_path)
    metrics = per_horizon_rmse_and_mean_bias(df, split=split_arg)
    stem = csv_path.stem
    out = args.out or (root / "images" / f"horizon_metrics_{stem}.png")
    title = args.title or stem.replace("validation_preds_", "").replace("_", " ")
    plot_rmse_bias_two_panel(metrics, title=title, out_path=out)
    print(f"Wrote {out}")
    print(metrics.head(8).to_string(index=False))
    print("...")
    print(metrics.tail(4).to_string(index=False))


if __name__ == "__main__":
    main()
