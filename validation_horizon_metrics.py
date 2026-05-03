"""Per-horizon error summaries from train_lgbm_temp_dmo / train_lstm_temp_dmo prediction CSVs."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

_ACTUAL_H_RE = re.compile(r"^Actual_kW_h(\d+)$")


def horizon_indices_from_columns(columns: pd.Index | list[str]) -> list[int]:
    """Sorted 1-based horizon indices that have paired Actual_kW_hXX / Pred_kW_hXX columns."""
    hs: list[int] = []
    cols = set(columns)
    for c in columns:
        m = _ACTUAL_H_RE.match(str(c))
        if not m:
            continue
        h = int(m.group(1))
        if f"Pred_kW_h{h:02d}" in cols:
            hs.append(h)
    return sorted(set(hs))


def filter_prediction_frame(
    df: pd.DataFrame, *, split: str | None = "test"
) -> pd.DataFrame:
    if split is None or "Split" not in df.columns:
        return df
    return df.loc[df["Split"].astype(str) == split].copy()


def per_horizon_rmse_and_mean_bias(
    df: pd.DataFrame,
    *,
    split: str | None = "test",
) -> pd.DataFrame:
    """RMSE (kW) and mean bias (kW) per forecast lead: bias = mean(pred - actual).

    Uses rows where ``Split == split`` when a ``Split`` column exists.
    """
    d = filter_prediction_frame(df, split=split)
    horizons = horizon_indices_from_columns(d.columns)
    if not horizons:
        raise ValueError("No paired Actual_kW_hXX / Pred_kW_hXX columns found.")
    rmse: list[float] = []
    bias: list[float] = []
    for h in horizons:
        a = d[f"Actual_kW_h{h:02d}"].to_numpy(dtype=np.float64)
        p = d[f"Pred_kW_h{h:02d}"].to_numpy(dtype=np.float64)
        err = p - a
        rmse.append(float(np.sqrt(np.mean(err**2))))
        bias.append(float(np.mean(err)))
    return pd.DataFrame(
        {"horizon": horizons, "rmse_kw": rmse, "mean_bias_kw": bias}
    )


def load_validation_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path))
