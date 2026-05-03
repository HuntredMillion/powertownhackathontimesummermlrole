#!/usr/bin/env python3
"""Train per-building LightGBM with stacked direct-horizon targets; optional Open-Meteo temperature (--no-temp disables it)."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import holidays as holidays_lib
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import wandb

EPS = 1e-8
DEFAULT_LOOKBACK = 96
DEFAULT_HORIZON = 24
# 15-minute rows per calendar day (used with --train-calendar-days).
ROWS_PER_CALENDAR_DAY = 96

# Load lag indices (15-min steps; 96 = 1 day). Temperature uses explicit columns below.
LOAD_LAG_OFFSETS = (1, 2, 3, 4, 96, 97, 98, 192, 672)
MAX_LOAD_LAG = max(LOAD_LAG_OFFSETS)
# Explicit scaled temperature at origin t: t, t-1, t-4, t-96 (requires index >= max offset).
EXPLICIT_TEMP_OFFSETS = (0, 1, 4, 96)
MAX_EXPLICIT_TEMP_LAG = max(EXPLICIT_TEMP_OFFSETS)
N_CALENDAR_FEATURES = 5  # dow_sin/cos, hour_sin/cos, is_holiday (must match add_time_features)

N_LOAD_LAG_FEATURES = len(LOAD_LAG_OFFSETS)
N_EXPLICIT_TEMP = len(EXPLICIT_TEMP_OFFSETS)
N_ROLLING = 6  # mean 4/12/96, std 12/96, max 96
N_BASE_FEATURES = N_LOAD_LAG_FEATURES + N_EXPLICIT_TEMP + N_ROLLING
# Per stacked row: base + lead_step + calendar at target (t+k) + scaled temp at (t+k).
N_STACKED_FEATURES = N_BASE_FEATURES + 1 + N_CALENDAR_FEATURES + 1

FEATURE_ROW_MIN_T = max(MAX_LOAD_LAG, MAX_EXPLICIT_TEMP_LAG)


def n_base_features(use_temp: bool) -> int:
    return N_LOAD_LAG_FEATURES + (N_EXPLICIT_TEMP if use_temp else 0) + N_ROLLING


def n_stacked_features(use_temp: bool) -> int:
    return n_base_features(use_temp) + 1 + N_CALENDAR_FEATURES + (1 if use_temp else 0)


def feature_row_min_t(use_temp: bool) -> int:
    return max(MAX_LOAD_LAG, MAX_EXPLICIT_TEMP_LAG if use_temp else 0)


def _lgbm_feature_frame(X: np.ndarray) -> pd.DataFrame:
    """Stable column names for LightGBM/sklearn so fit and predict agree (avoids feature-name warnings)."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    cols = [f"f{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=cols)


CSV_BY_BUILDING = {
    "andover": "Andover_MA_Building_load_1.csv",
    "brockton": "Brockton_MA_Building_load_2.csv",
}

COORDS_BY_BUILDING = {
    "andover": (42.66, -71.14),
    "brockton": (42.08, -71.02),
}

OPEN_METEO_HISTORICAL_FORECAST_URL = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)
HISTORICAL_FORECAST_CHUNK_DAYS = 90
REQUEST_TIMEOUT_SEC = 120

SELECT_HOLIDAY_NAMES = frozenset(
    {
        "New Year's Day",
        "Memorial Day",
        "Independence Day",
        "Labor Day",
        "Thanksgiving Day",
        "Christmas Day",
    }
)


def _select_us_holiday_dates(y0: int, y1: int) -> set:
    h = holidays_lib.country_holidays("US", years=range(y0, y1 + 1))
    out = set()
    for d, name in h.items():
        base = name.split(" (observed)")[0]
        if base in SELECT_HOLIDAY_NAMES:
            out.add(d)
    return out


def eastern_dtindex_from_column(df: pd.DataFrame, time_col: str) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(df[time_col], errors="coerce"))
    return idx.tz_localize(
        "America/New_York", ambiguous=False, nonexistent="shift_forward"
    )


def _fetch_historical_forecast_chunk(
    lat: float, lon: float, start_date: str, end_date: str
) -> pd.Series:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m",
        "timezone": "America/New_York",
    }
    url = OPEN_METEO_HISTORICAL_FORECAST_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "train_lgbm_temp_dmo/1.0"})
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    temps = hourly.get("temperature_2m") or []
    if len(times) != len(temps):
        raise ValueError("Open-Meteo hourly time/temperature_2m length mismatch")
    naive = pd.to_datetime(times)
    tz_idx = pd.DatetimeIndex(naive).tz_localize(
        "America/New_York", ambiguous=False, nonexistent="shift_forward"
    )
    return pd.Series(
        np.asarray(temps, dtype=np.float64), index=tz_idx, name="temperature_2m"
    )


def fetch_hourly_temperature_2m(
    lat: float, lon: float, d_start: pd.Timestamp, d_end: pd.Timestamp
) -> pd.Series:
    day0 = pd.Timestamp(d_start).normalize()
    day1 = pd.Timestamp(d_end).normalize()
    if day1 < day0:
        raise ValueError("Invalid date range for weather fetch")
    chunks: list[pd.Series] = []
    cur = day0
    while cur <= day1:
        chunk_end = min(
            cur + pd.Timedelta(days=HISTORICAL_FORECAST_CHUNK_DAYS - 1), day1
        )
        sd, ed = cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        chunks.append(_fetch_historical_forecast_chunk(lat, lon, sd, ed))
        cur = chunk_end + pd.Timedelta(days=1)
    s = pd.concat(chunks, axis=0)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def temperature_interpolated_15min(
    hourly: pd.Series, target_index_eastern: pd.DatetimeIndex
) -> np.ndarray:
    if len(target_index_eastern) == 0:
        return np.empty((0,), dtype=np.float32)
    fr = pd.date_range(
        target_index_eastern.min(),
        target_index_eastern.max(),
        freq="15min",
        tz="America/New_York",
    )
    s = hourly.reindex(fr)
    s = s.interpolate(method="linear", limit_direction="both")
    s = s.ffill().bfill()
    aligned = s.reindex(target_index_eastern)
    aligned = aligned.interpolate(method="linear", limit_direction="both").ffill().bfill()
    return aligned.to_numpy(dtype=np.float32)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(
        description="Train stacked direct-horizon LightGBM (single regressor, origin×lead rows)"
    )
    p.add_argument(
        "--building",
        choices=list(CSV_BY_BUILDING.keys()),
        required=True,
        help="Building / dataset key",
    )
    p.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Override CSV path (default: repo root + standard filename)",
    )
    p.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    p.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        metavar="H",
        help="Number of future 15-min steps predicted in one forward pass (direct MO).",
    )
    p.add_argument("--n-estimators", type=int, default=500)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--num-leaves", type=int, default=31)
    p.add_argument("--max-depth", type=int, default=-1)
    p.add_argument(
        "--min-child-samples",
        type=int,
        default=20,
        metavar="N",
        help="LightGBM min_child_samples (minimum data in a leaf).",
    )
    p.add_argument("--wandb-project", type=str, default="building_load_final")
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument(
        "--models-dir",
        type=Path,
        default=root / "models",
        help="Directory for checkpoints and scaler JSON",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--per-horizon-rmse",
        action="store_true",
        help=(
            "Log per-lead test/train_eval RMSE (kW) to W&B and print h01/mid/hLast summary. "
            "Default off to avoid large metric fan-out when H is big."
        ),
    )
    p.add_argument(
        "--load-scale",
        choices=("minmax", "standard"),
        default="minmax",
        help="Load (and temp) scaling: minmax or standard, fit on train split.",
    )
    p.add_argument(
        "--register-index",
        action="store_true",
        help=(
            "After training, append an entry to models/index_validation_runs.json and write "
            "validation/train prediction CSVs with a unique name."
        ),
    )
    p.add_argument(
        "--index-run-id",
        type=str,
        default=None,
        metavar="ID",
    )
    p.add_argument(
        "--index-run-label",
        type=str,
        default=None,
        metavar="TEXT",
    )
    p.add_argument(
        "--no-temp",
        action="store_true",
        help="Do not fetch weather or use any temperature features (lags or horizon).",
    )
    p.add_argument(
        "--train-calendar-days",
        type=int,
        default=None,
        metavar="D",
        help=(
            "If set, use the first D×96 rows as the train split (chronological) instead of "
            "the default 80%% train / 20%% test split. Clamped so train and test regions still "
            "satisfy min_t and horizon constraints."
        ),
    )
    return p.parse_args()


def load_and_clean_csv(path: Path) -> tuple[pd.DataFrame, int, int]:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    time_col = "DateTime"
    load_col = "Building Load (kW)"
    df[time_col] = pd.to_datetime(df[time_col], format="%m/%d/%Y %H:%M", errors="coerce")
    df = df.dropna(subset=[time_col])
    df[load_col] = pd.to_numeric(df[load_col], errors="coerce")
    n_before = len(df)
    df = df.dropna(subset=[load_col])
    n_after = len(df)
    df = df.sort_values(time_col).reset_index(drop=True)
    return df, n_before, n_after


def add_time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    y0, y1 = int(index.min().year), int(index.max().year)
    hol_dates = _select_us_holiday_dates(y0, y1)
    dow = index.dayofweek.astype(np.float64)
    dow_sin = np.sin(2 * np.pi * dow / 7.0)
    dow_cos = np.cos(2 * np.pi * dow / 7.0)
    hour_frac = index.hour.astype(np.float64) + index.minute.astype(np.float64) / 60.0
    hour_sin = np.sin(2 * np.pi * hour_frac / 24.0)
    hour_cos = np.cos(2 * np.pi * hour_frac / 24.0)
    is_holiday = np.array(
        [1.0 if pd.Timestamp(x).date() in hol_dates else 0.0 for x in index],
        dtype=np.float64,
    )
    return pd.DataFrame(
        {
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "is_holiday": is_holiday,
        }
    )


def calendar_matrix(df: pd.DataFrame, time_col: str) -> np.ndarray:
    """Shape (n, N_CALENDAR_FEATURES): cyclic dow/hour + is_holiday per row."""
    idx = pd.DatetimeIndex(df[time_col])
    tf = add_time_features(idx)
    return np.column_stack(
        [
            tf["dow_sin"].to_numpy(),
            tf["dow_cos"].to_numpy(),
            tf["hour_sin"].to_numpy(),
            tf["hour_cos"].to_numpy(),
            tf["is_holiday"].to_numpy(),
        ]
    ).astype(np.float32)


def _rolling_load_features(scaled_load: np.ndarray) -> np.ndarray:
    """Causal rolling stats on scaled load: windows end at t-1 (1hr, 3hr, 24hr style).

    Columns: mean_4, mean_12, mean_96, std_12, std_96, max_96.
    """
    s = pd.Series(np.asarray(scaled_load, dtype=np.float64))
    prev = s.shift(1)
    rm4 = prev.rolling(4, min_periods=4).mean()
    rm12 = prev.rolling(12, min_periods=12).mean()
    rm96 = prev.rolling(96, min_periods=96).mean()
    rs12 = prev.rolling(12, min_periods=12).std(ddof=0)
    rs96 = prev.rolling(96, min_periods=96).std(ddof=0)
    rmax96 = prev.rolling(96, min_periods=96).max()
    return np.column_stack(
        [
            rm4.to_numpy(dtype=np.float32),
            rm12.to_numpy(dtype=np.float32),
            rm96.to_numpy(dtype=np.float32),
            rs12.to_numpy(dtype=np.float32),
            rs96.to_numpy(dtype=np.float32),
            rmax96.to_numpy(dtype=np.float32),
        ]
    )


def build_base_features(
    scaled_load: np.ndarray,
    scaled_temp: np.ndarray,
    use_temp: bool,
) -> np.ndarray:
    """Per time index t (origin): load lags, optional explicit temp lags, rolling load stats.

    No calendar here — stacked rows add ``lead_step`` and calendar at target ``t+k``.
    """
    n = len(scaled_load)
    n_base = n_base_features(use_temp)
    out = np.empty((n, n_base), dtype=np.float32)
    out.fill(np.nan)

    for i, lag in enumerate(LOAD_LAG_OFFSETS):
        out[lag:, i] = scaled_load[: n - lag]

    off = N_LOAD_LAG_FEATURES
    if use_temp:
        out[:, off + 0] = scaled_temp
        out[1:, off + 1] = scaled_temp[: n - 1]
        out[4:, off + 2] = scaled_temp[: n - 4]
        out[96:, off + 3] = scaled_temp[: n - 96]
        off_roll = off + N_EXPLICIT_TEMP
    else:
        off_roll = off

    roll = _rolling_load_features(scaled_load)
    out[:, off_roll:] = roll

    return out


def stack_windows_xy(
    X_base: np.ndarray,
    scaled_load: np.ndarray,
    scaled_temp: np.ndarray,
    cal: np.ndarray,
    horizon: int,
    min_t: int,
    start_t: int,
    end_t: int,
    use_temp: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Expand each origin t into ``horizon`` rows: base + lead k + cal[t+k] [+ temp[t+k]] → load[t+k]."""
    n = len(scaled_load)
    n_base = n_base_features(use_temp)
    n_stacked = n_stacked_features(use_temp)
    xs: list[np.ndarray] = []
    ys: list[float] = []
    n_win = 0
    lead_f = np.arange(horizon, dtype=np.float32)
    cal_off = n_base + 1
    temp_off = cal_off + N_CALENDAR_FEATURES
    for t in range(start_t, end_t + 1):
        if t < min_t or t + horizon > n:
            continue
        if np.isnan(X_base[t]).any():
            continue
        base = X_base[t]
        row_block = np.empty((horizon, n_stacked), dtype=np.float32)
        row_block[:, :n_base] = base
        row_block[:, n_base] = lead_f
        row_block[:, cal_off:temp_off] = cal[t : t + horizon]
        if use_temp:
            row_block[:, temp_off] = scaled_temp[t : t + horizon]
        xs.append(row_block)
        ys.extend(scaled_load[t : t + horizon].tolist())
        n_win += 1
    if not xs:
        return (
            np.empty((0, n_stacked), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            0,
        )
    X_stacked = np.concatenate(xs, axis=0)
    y_stacked = np.asarray(ys, dtype=np.float32)
    return X_stacked, y_stacked, n_win


def scaled_to_kw_np(a: np.ndarray, inv_offset: float, inv_scale: float) -> np.ndarray:
    return a * inv_scale + inv_offset


def smooth_l1_np(pred: np.ndarray, y: np.ndarray, beta: float = 1.0) -> float:
    diff = np.abs(pred - y)
    loss = np.where(diff < beta, 0.5 * diff**2 / beta, diff - 0.5 * beta)
    return float(loss.mean())


def fit_transform_load(
    df: pd.DataFrame,
    train_slice: pd.DataFrame,
    load_col: str,
    mode: str,
) -> tuple[np.ndarray, float, float, float, float]:
    raw = df[load_col].to_numpy(dtype=np.float64)
    if mode == "minmax":
        lo = float(train_slice[load_col].min())
        hi = float(train_slice[load_col].max())
        inv_scale = hi - lo + EPS
        scaled = (raw - lo) / inv_scale
        return scaled.astype(np.float32), lo, inv_scale, lo, hi
    if mode == "standard":
        sc = StandardScaler()
        sc.fit(train_slice[[load_col]])
        mu = float(sc.mean_[0])
        sig = float(sc.scale_[0])
        scaled = sc.transform(df[[load_col]]).ravel().astype(np.float32)
        return scaled, mu, sig, mu, sig
    raise ValueError(f"Unknown --load-scale mode: {mode!r}")


def fit_transform_temp(
    temp_celsius: np.ndarray,
    split: int,
    mode: str,
) -> tuple[np.ndarray, float, float, float, float]:
    train = temp_celsius[:split].astype(np.float64, copy=False)
    full = temp_celsius.astype(np.float64, copy=False)
    if mode == "minmax":
        lo = float(np.min(train))
        hi = float(np.max(train))
        inv_scale = hi - lo + EPS
        scaled = (full - lo) / inv_scale
        return scaled.astype(np.float32), lo, inv_scale, lo, hi
    if mode == "standard":
        sc = StandardScaler()
        sc.fit(train.reshape(-1, 1))
        mu = float(sc.mean_[0])
        sig = float(sc.scale_[0])
        scaled = sc.transform(full.reshape(-1, 1)).ravel().astype(np.float32)
        return scaled, mu, sig, mu, sig
    raise ValueError(f"Unknown --load-scale mode for temp: {mode!r}")


def prediction_csv_suffix(
    num_leaves: int, horizon: int, n_estimators: int, no_temp: bool
) -> str:
    mid = "notemp" if no_temp else "wtemp"
    return f"lgbm_L{num_leaves}_n{n_estimators}_H{horizon}_{mid}_stk_dmo"


def _safe_wandb_id_for_filename(run_id: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", run_id.strip())
    return s or "run"


def validation_csv_repo_relative(models_dir: Path, stem: str, preds_file_tag: str) -> str:
    root = Path(__file__).resolve().parent
    csv_abs = models_dir / f"validation_preds_{stem}_{preds_file_tag}.csv"
    try:
        rel = csv_abs.relative_to(root)
    except ValueError:
        rel = csv_abs
    return rel.as_posix()


def register_index_validation_run(
    manifest_path: Path,
    building: str,
    rel_validation_csv: str,
    run_id: str,
    label: str,
) -> None:
    entry = {
        "id": run_id,
        "label": label,
        "paths": {
            "andover": rel_validation_csv if building == "andover" else None,
            "brockton": rel_validation_csv if building == "brockton" else None,
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    runs: list = []
    if manifest_path.exists():
        try:
            with open(manifest_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                runs = data
        except (json.JSONDecodeError, OSError):
            runs = []
    runs = [r for r in runs if isinstance(r, dict) and r.get("id") != run_id]
    runs.append(entry)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)


def evaluate_split_stacked(
    model: lgb.LGBMRegressor,
    X_stacked: np.ndarray,
    y_stacked: np.ndarray,
    n_windows: int,
    horizon: int,
    inv_offset: float,
    inv_scale: float,
    collect_predictions: bool,
) -> tuple[float, float, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    pred_flat = model.predict(_lgbm_feature_frame(X_stacked))
    pred = pred_flat.reshape(n_windows, horizon)
    y = y_stacked.reshape(n_windows, horizon)
    train_loss = smooth_l1_np(pred, y)
    y_kw = scaled_to_kw_np(y, inv_offset, inv_scale)
    p_kw = scaled_to_kw_np(pred, inv_offset, inv_scale)
    err2 = (y_kw - p_kw) ** 2
    sse_kw = float(err2.sum())
    n_test_pts = y.size
    sse_h = err2.sum(axis=0)
    n_win = y.shape[0]
    test_rmse_kw = (sse_kw / max(n_test_pts, 1)) ** 0.5
    rmse_per_h = np.sqrt(sse_h / max(n_win, 1))
    actual_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    if collect_predictions:
        actual_chunks.append(y_kw)
        pred_chunks.append(p_kw)
    return train_loss, test_rmse_kw, rmse_per_h, actual_chunks, pred_chunks


def wandb_log_per_horizon_rmse(
    prefix: str,
    rmse_per_h: np.ndarray,
    epoch: int | None = None,
) -> dict[str, float]:
    H = len(rmse_per_h)
    out: dict[str, float] = {}
    for h in range(H):
        out[f"{prefix}/rmse_kw_h{h + 1:02d}"] = float(rmse_per_h[h])
    out[f"{prefix}/rmse_kw_lead1"] = float(rmse_per_h[0])
    mid = H // 2
    out[f"{prefix}/rmse_kw_mid"] = float(rmse_per_h[mid])
    out[f"{prefix}/rmse_kw_lead{H}"] = float(rmse_per_h[-1])
    if epoch is not None:
        out["epoch"] = float(epoch)
    return out


def main() -> None:
    args = parse_args()
    if args.horizon < 1:
        raise SystemExit("--horizon must be >= 1")
    np.random.seed(args.seed)

    csv_path = args.csv if args.csv is not None else Path(__file__).resolve().parent / CSV_BY_BUILDING[args.building]
    df, n_before_drop, n_after_drop = load_and_clean_csv(csv_path)
    load_col = "Building Load (kW)"
    time_col = "DateTime"

    lat, lon = COORDS_BY_BUILDING[args.building]
    use_temp = not args.no_temp
    n = len(df)
    if use_temp:
        idx_eastern = eastern_dtindex_from_column(df, time_col)
        if idx_eastern.isna().any():
            raise SystemExit(
                "Invalid DateTime rows after timezone localization for weather alignment."
            )
        d_min, d_max = idx_eastern.min(), idx_eastern.max()
        try:
            hourly_temp = fetch_hourly_temperature_2m(lat, lon, d_min, d_max)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as e:
            raise SystemExit(f"Open-Meteo Historical Forecast fetch failed: {e}") from e
        temp_c = temperature_interpolated_15min(hourly_temp, idx_eastern)
        if temp_c.shape[0] != len(df):
            raise SystemExit(
                "Temperature series length does not match dataframe after interpolation."
            )
    else:
        temp_c = np.zeros(n, dtype=np.float32)

    H = args.horizon
    min_t = max(args.lookback, feature_row_min_t(use_temp))
    split_default = int(0.8 * n)
    if args.train_calendar_days is not None:
        if args.train_calendar_days < 1:
            raise SystemExit("--train-calendar-days must be >= 1")
        split = args.train_calendar_days * ROWS_PER_CALENDAR_DAY
    else:
        split = split_default
    # Leak-free stacked test needs split + min_t <= n - H (see test_start_t / test_end_t).
    split_hi = n - H - min_t
    split_lo = min_t + H
    if split_hi < split_lo:
        raise SystemExit(
            f"Series too short for horizon: n={n}, min_t={min_t}, horizon={H} "
            f"(need n >= {split_lo + H + min_t})"
        )
    split = max(split_lo, min(int(split), split_hi))
    if args.train_calendar_days is not None and split != args.train_calendar_days * ROWS_PER_CALENDAR_DAY:
        print(
            f"Note: train split clamped to {split} rows "
            f"(requested {args.train_calendar_days} days × {ROWS_PER_CALENDAR_DAY}).",
            flush=True,
        )

    train_slice = df.iloc[:split]
    scaled_full, inv_offset, inv_scale, stat_a, stat_b = fit_transform_load(
        df, train_slice, load_col, args.load_scale
    )
    if use_temp:
        scaled_temp, t_inv_off, t_inv_scl, t_a, t_b = fit_transform_temp(
            temp_c, split, args.load_scale
        )
    else:
        scaled_temp = np.zeros(n, dtype=np.float32)
        t_inv_off = t_inv_scl = t_a = t_b = 0.0
    X_base = build_base_features(scaled_full, scaled_temp, use_temp)
    cal = calendar_matrix(df, time_col)

    train_end_t = split - H
    X_train_s, y_train_s, n_train_origins = stack_windows_xy(
        X_base,
        scaled_full,
        scaled_temp,
        cal,
        H,
        min_t,
        min_t,
        train_end_t,
        use_temp,
    )
    T = split
    last_t = n - 1
    test_start_t = T + min_t
    test_end_t = last_t - H + 1
    if test_start_t > test_end_t:
        raise SystemExit("Test region too short for leak-free multi-horizon windows.")
    X_test_s, y_test_s, n_test_origins = stack_windows_xy(
        X_base,
        scaled_full,
        scaled_temp,
        cal,
        H,
        min_t,
        test_start_t,
        test_end_t,
        use_temp,
    )
    if len(X_train_s) == 0 or n_train_origins == 0:
        raise SystemExit("No stacked training samples (check min_t and horizon).")
    if len(X_test_s) == 0 or n_test_origins == 0:
        raise SystemExit("No stacked test samples.")

    stem = args.building
    csv_tag = prediction_csv_suffix(args.num_leaves, H, args.n_estimators, args.no_temp)
    model_file_tag = "notemp_dmo" if args.no_temp else "wtemp_dmo"
    ckpt_path = args.models_dir / f"lgbm_{stem}_{model_file_tag}.joblib"
    scaler_path = args.models_dir / f"scaler_{stem}_lgbm_{model_file_tag}.json"

    max_depth = args.max_depth if args.max_depth >= 0 else -1
    run_name = args.wandb_run_name or (
        f"lgbm-{args.building}-notemp-dmo-H{H}"
        if args.no_temp
        else f"lgbm-{args.building}-wtemp-dmo-H{H}"
    )
    n_base_f = n_base_features(use_temp)
    n_stacked_f = n_stacked_features(use_temp)
    wandb_cfg: dict = {
        "model": "StackedDirectHorizonLightGBM",
        "building": args.building,
        "csv": str(csv_path),
        "uses_temperature": use_temp,
        "no_temp": args.no_temp,
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": max_depth,
        "min_child_samples": args.min_child_samples,
        "load_lag_offsets": list(LOAD_LAG_OFFSETS),
        "explicit_temp_offsets": list(EXPLICIT_TEMP_OFFSETS) if use_temp else [],
        "rolling_load_windows": [4, 12, 96],
        "stacked_target": True,
        "lookback": args.lookback,
        "min_t": min_t,
        "horizon": H,
        "load_scale_mode": args.load_scale,
        "rows_before_dropna": n_before_drop,
        "rows_after_dropna": n_after_drop,
        "train_calendar_days": args.train_calendar_days,
        "train_rows": split,
        "test_rows": n - split,
        "n_train_origins": n_train_origins,
        "n_test_origins": n_test_origins,
        "n_train_stacked_rows": len(X_train_s),
        "n_test_stacked_rows": len(X_test_s),
        "inv_offset": inv_offset,
        "inv_scale": inv_scale,
        "per_horizon_rmse": args.per_horizon_rmse,
        "n_base_features": n_base_f,
        "n_stacked_features": n_stacked_f,
    }
    if use_temp:
        wandb_cfg["open_meteo_lat"] = lat
        wandb_cfg["open_meteo_lon"] = lon
        wandb_cfg["weather"] = (
            "Open-Meteo Historical Forecast API temperature_2m, linear interp 15min"
        )
    else:
        wandb_cfg["weather"] = "none (no temperature features)"
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=wandb_cfg,
    )

    model = lgb.LGBMRegressor(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples,
        subsample=0.8,
        colsample_bytree=0.8,
        max_depth=max_depth,
        random_state=args.seed,
        verbose=-1,
    )
    model.fit(_lgbm_feature_frame(X_train_s), y_train_s)

    train_loss, _, train_rmse_h, train_actual_kw_chunks, train_pred_kw_chunks = (
        evaluate_split_stacked(
            model,
            X_train_s,
            y_train_s,
            n_train_origins,
            H,
            inv_offset,
            inv_scale,
            collect_predictions=True,
        )
    )
    test_loss, test_rmse_kw, test_rmse_h, test_actual_kw_chunks, test_pred_kw_chunks = (
        evaluate_split_stacked(
            model,
            X_test_s,
            y_test_s,
            n_test_origins,
            H,
            inv_offset,
            inv_scale,
            collect_predictions=True,
        )
    )

    final_log: dict = {
        "train/loss": train_loss,
        "test/loss": test_loss,
        "test/rmse_kw": test_rmse_kw,
        "epoch": 1,
    }
    if args.per_horizon_rmse:
        final_log.update(wandb_log_per_horizon_rmse("test", test_rmse_h))
        final_log.update(wandb_log_per_horizon_rmse("train_eval", train_rmse_h))
    wandb.log(final_log)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "stacked_target": True,
            "n_base_features": n_base_f,
            "n_stacked_features": n_stacked_f,
            "horizon_scaled_temperature_feature": use_temp,
            "load_lag_offsets": list(LOAD_LAG_OFFSETS),
            "explicit_temp_offsets": list(EXPLICIT_TEMP_OFFSETS) if use_temp else [],
            "lookback": args.lookback,
            "min_t": min_t,
            "horizon": H,
            "load_scaler": args.load_scale,
            "features_with_temperature": use_temp,
            "uses_horizon_scaled_temperature": use_temp,
            "direct_multi_output": True,
            "lgbm_n_estimators": args.n_estimators,
            "lgbm_learning_rate": args.learning_rate,
            "lgbm_num_leaves": args.num_leaves,
            "lgbm_max_depth": max_depth,
            "lgbm_min_child_samples": args.min_child_samples,
            "wandb_run_id": wandb.run.id if wandb.run is not None else None,
        },
        ckpt_path,
    )
    scaler_json: dict = {
        "load_scaler": args.load_scale,
        "eps": EPS,
        "building": args.building,
        "csv": str(csv_path),
        "inv_offset": inv_offset,
        "inv_scale": inv_scale,
        "horizon": H,
        "direct_multi_output": True,
        "model_backend": "lightgbm_stacked_dmo",
        "load_lag_offsets": list(LOAD_LAG_OFFSETS),
        "explicit_temp_offsets": list(EXPLICIT_TEMP_OFFSETS) if use_temp else [],
        "stacked_target": True,
        "uses_horizon_scaled_temperature": use_temp,
    }
    if use_temp:
        scaler_json["temp_inv_offset"] = t_inv_off
        scaler_json["temp_inv_scale"] = t_inv_scl
        scaler_json["temp_scale_mode"] = args.load_scale
        scaler_json["open_meteo_latitude"] = lat
        scaler_json["open_meteo_longitude"] = lon
    if args.load_scale == "minmax":
        scaler_json["load_min"] = stat_a
        scaler_json["load_max"] = stat_b
        if use_temp:
            scaler_json["temp_min_c"] = t_a
            scaler_json["temp_max_c"] = t_b
    else:
        scaler_json["load_mean"] = stat_a
        scaler_json["load_scale"] = stat_b
        if use_temp:
            scaler_json["temp_mean_c"] = t_a
            scaler_json["temp_std_c"] = t_b
    with open(scaler_path, "w", encoding="utf-8") as f:
        json.dump(scaler_json, f, indent=2)

    wb_id = wandb.run.id if wandb.run is not None else None
    if args.register_index:
        if wb_id:
            preds_file_tag = f"{csv_tag}_{_safe_wandb_id_for_filename(wb_id)}"
        else:
            preds_file_tag = f"{csv_tag}_t{int(time.time())}"
    else:
        preds_file_tag = csv_tag

    def _stack_horizon_chunks(chunks: list[np.ndarray]) -> np.ndarray:
        if not chunks:
            return np.empty((0, H), dtype=np.float64)
        return np.concatenate(chunks, axis=0)

    validation_preds_csv_path = (
        args.models_dir / f"validation_preds_{stem}_{preds_file_tag}.csv"
    )
    test_a = _stack_horizon_chunks(test_actual_kw_chunks)
    test_p = _stack_horizon_chunks(test_pred_kw_chunks)
    n_win = min(len(test_a), len(test_p), n_test_origins)
    pred_times = pd.DatetimeIndex(df.iloc[test_start_t : test_start_t + n_win][time_col])
    row_dict: dict = {
        "DateTime": pred_times.strftime("%m/%d/%Y %H:%M"),
        "Split": ["test"] * n_win,
        "Actual_kW": test_a[:n_win, 0],
        "Pred_kW": test_p[:n_win, 0],
    }
    for h in range(H):
        row_dict[f"Actual_kW_h{h + 1:02d}"] = test_a[:n_win, h]
        row_dict[f"Pred_kW_h{h + 1:02d}"] = test_p[:n_win, h]
    pred_df = pd.DataFrame(row_dict)
    pred_df.to_csv(validation_preds_csv_path, index=False)

    if args.register_index:
        rel_csv = validation_csv_repo_relative(args.models_dir, stem, preds_file_tag)
        rid = args.index_run_id or (
            f"train-{stem}-{_safe_wandb_id_for_filename(wb_id)}"
            if wb_id
            else f"train-{stem}-{csv_tag}-t{int(time.time())}"
        )
        rlabel = args.index_run_label or run_name
        manifest = args.models_dir / "index_validation_runs.json"
        register_index_validation_run(manifest, args.building, rel_csv, rid, rlabel)
        print(f"Registered for index.html: {manifest} (id={rid})")

    train_preds_csv_path = args.models_dir / f"train_preds_{stem}_{preds_file_tag}.csv"
    tr_a = _stack_horizon_chunks(train_actual_kw_chunks)
    tr_p = _stack_horizon_chunks(train_pred_kw_chunks)
    n_tr_win = min(len(tr_a), len(tr_p), n_train_origins)
    train_pred_times = pd.DatetimeIndex(df.iloc[min_t : min_t + n_tr_win][time_col])
    train_row: dict = {
        "DateTime": train_pred_times.strftime("%m/%d/%Y %H:%M"),
        "Split": ["train"] * n_tr_win,
        "Actual_kW": tr_a[:n_tr_win, 0],
        "Pred_kW": tr_p[:n_tr_win, 0],
    }
    for h in range(H):
        train_row[f"Actual_kW_h{h + 1:02d}"] = tr_a[:n_tr_win, h]
        train_row[f"Pred_kW_h{h + 1:02d}"] = tr_p[:n_tr_win, h]
    train_pred_df = pd.DataFrame(train_row)
    train_pred_df.to_csv(train_preds_csv_path, index=False)

    print(
        f"Done {args.building}: train_loss={train_loss:.6f} "
        f"test_loss={test_loss:.6f} test_rmse_kw(pooled)={test_rmse_kw:.4f} (all {H} steps)"
    )
    if args.per_horizon_rmse:
        print(
            f"  test RMSE kW by lead: h01={test_rmse_h[0]:.4f}, "
            f"mid(h{H // 2 + 1:02d})={test_rmse_h[H // 2]:.4f}, "
            f"h{H:02d}={test_rmse_h[-1]:.4f}"
        )
    print(f"Checkpoint: {ckpt_path}, scaler: {scaler_path}")
    print(f"Train predictions: {train_preds_csv_path}")
    print(f"Validation predictions: {validation_preds_csv_path}")
    wandb.finish()


if __name__ == "__main__":
    main()
