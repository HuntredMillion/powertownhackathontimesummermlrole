#!/usr/bin/env python3
"""Train per-building LSTM with Direct Multi-Output (vector horizon); optional Open-Meteo Historical Forecast temperature."""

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
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import wandb

EPS = 1e-8
DEFAULT_LOOKBACK = 96
DEFAULT_HIDDEN = 16
DEFAULT_LAYERS = 2
DEFAULT_BATCH = 32
DEFAULT_HORIZON = 24
N_CALENDAR_FEATURES = 5  # dow_sin/cos, hour_sin/cos, is_holiday (must match add_time_features)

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
    req = urllib.request.Request(url, headers={"User-Agent": "train_lstm_temp_dmo/1.0"})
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
        description="Train Direct Multi-Output LSTM building load model (vector horizon)"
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
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK)
    p.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        metavar="H",
        help="Number of future 15-min steps predicted in one forward pass (direct MO).",
    )
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN)
    p.add_argument("--num-layers", type=int, default=DEFAULT_LAYERS)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument(
        "--use-persistence-residual",
        type=int,
        default=0,
        metavar="K",
        nargs="?",
        const=1,
        dest="persistence_residual_leads",
        help=(
            "If K>0, add the last-observed load (scaled channel 0) as a persistence baseline for "
            "the first K forecast leads; the head predicts residuals on those leads. "
            "Remaining leads are plain head outputs. Omit the value for K=1. Default 0 disables."
        ),
    )
    p.add_argument(
        "--no-temp",
        action="store_true",
        help=(
            "Skip weather download and omit temperature from inputs "
            "(scaled load + calendar only; no horizon temperature)."
        ),
    )
    p.add_argument("--wandb-project", type=str, default="building_load_final")
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from default checkpoint in models-dir for selected building",
    )
    p.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Resume from explicit checkpoint path (.pt)",
    )
    p.add_argument(
        "--resume-wandb-id",
        type=str,
        default=None,
        help="Optional W&B run id to continue logging into the same run",
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=root / "models",
        help="Directory for checkpoints and scaler JSON",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--validate-every",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Run test-set validation every N epochs (logs test/loss and test/rmse_kw to W&B). "
            "Use 0 for validation only at the end (default)."
        ),
    )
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
        help="Load scaling (and temperature when used): minmax or standard, fit on train split.",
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


def build_feature_matrix(
    df: pd.DataFrame,
    time_col: str,
    scaled_load: np.ndarray,
    scaled_temp: np.ndarray | None,
) -> np.ndarray:
    cal = calendar_matrix(df, time_col)
    parts: list[np.ndarray] = [scaled_load.reshape(-1, 1)]
    if scaled_temp is not None:
        parts.append(scaled_temp.reshape(-1, 1))
    parts.append(cal)
    return np.hstack(parts).astype(np.float32)


def make_sequences_dmo(
    features: np.ndarray,
    scaled_load: np.ndarray,
    cal: np.ndarray,
    scaled_temp: np.ndarray | None,
    lookback: int,
    horizon: int,
    start_t: int,
    end_t: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows for origin t: past X_seq, future ctx (calendar [+ temp per lead]), y = load[t:t+H]."""
    n = len(scaled_load)
    n_fut = N_CALENDAR_FEATURES + (1 if scaled_temp is not None else 0)
    xs = []
    xfu = []
    ys = []
    for t in range(start_t, end_t + 1):
        if t < lookback or t + horizon > n:
            continue
        xs.append(features[t - lookback : t])
        cal_h = cal[t : t + horizon]
        if scaled_temp is None:
            xfu.append(cal_h)
        else:
            th = scaled_temp[t : t + horizon].reshape(horizon, 1).astype(np.float32)
            xfu.append(np.concatenate([cal_h, th], axis=1))
        ys.append(scaled_load[t : t + horizon])
    if not xs:
        z = np.empty((0, lookback, features.shape[1]), dtype=np.float32)
        zf = np.empty((0, horizon, n_fut), dtype=np.float32)
        zy = np.empty((0, horizon), dtype=np.float32)
        return z, zf, zy
    return np.stack(xs, axis=0), np.stack(xfu, axis=0), np.stack(ys, axis=0)


def pick_device() -> torch.device:
    mps_mod = getattr(torch.backends, "mps", None)
    if mps_mod is not None and mps_mod.is_available():
        print("Device: Apple Silicon GPU (Metal / MPS) — using your Mac GPU.")
        return torch.device("mps")
    if mps_mod is not None:
        if mps_mod.is_built():
            print(
                "Device: MPS is built but not available "
                "(needs macOS 12.3+ with Apple Silicon; falling back)."
            )
        else:
            print(
                "Device: PyTorch has no MPS support in this install "
                "(install a Metal-enabled PyTorch build for Mac GPU; falling back)."
            )
    else:
        print("Device: no MPS backend in this PyTorch build (falling back).")
    if torch.cuda.is_available():
        print("Device: using CUDA GPU.")
        return torch.device("cuda")
    print("Device: CPU only (no GPU in use).")
    return torch.device("cpu")


class LoadLSTMDirectMO(nn.Module):
    """LSTM encoder; linear head outputs `horizon` scaled load values at once.

    Per-lead future context (calendar and optional scaled temperature) is flattened and concatenated
    to the last hidden state before the head. With persistence residual: the first K leads are
    last-observed-load + residual; remaining leads are plain head outputs (scaled load).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        horizon: int,
        persistence_residual_leads: int,
        n_future_features_per_step: int,
    ):
        super().__init__()
        self.horizon = horizon
        self.persistence_residual_leads = persistence_residual_leads
        self.n_future_features_per_step = n_future_features_per_step
        self.future_flat_dim = horizon * n_future_features_per_step
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size + self.future_flat_dim, horizon)

    def forward(self, x_seq: torch.Tensor, x_future_ctx: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x_seq)
        h = out[:, -1, :]
        flat_f = x_future_ctx.reshape(x_future_ctx.shape[0], self.future_flat_dim)
        pred = self.head(torch.cat([h, flat_f], dim=-1))
        k = self.persistence_residual_leads
        if k <= 0:
            return pred
        baseline = x_seq[:, -1, 0:1]
        k_eff = min(k, self.horizon)
        first = pred[:, :k_eff] + baseline
        if k_eff >= self.horizon:
            return first
        return torch.cat([first, pred[:, k_eff:]], dim=1)


def scaled_to_kw(t: torch.Tensor, inv_offset: float, inv_scale: float) -> torch.Tensor:
    return t * inv_scale + inv_offset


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
    hidden_size: int,
    horizon: int,
    persistence_residual_leads: int,
    with_temperature: bool,
) -> str:
    parts = [f"h{hidden_size}", f"H{horizon}", "wtemp" if with_temperature else "notemp", "dmo"]
    if persistence_residual_leads > 0:
        parts.append(f"resp{persistence_residual_leads}")
    return "_".join(parts)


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


def evaluate_test_split(
    model: nn.Module,
    device: torch.device,
    test_loader: DataLoader,
    criterion: nn.Module,
    inv_offset: float,
    inv_scale: float,
    collect_predictions: bool,
    horizon: int,
) -> tuple[float, float, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Returns pooled test loss, pooled RMSE (kW), per-horizon RMSE (kW) shape (H,), and optional chunks."""
    model.eval()
    test_loss_sum = 0.0
    test_batches = 0
    sse_kw = 0.0
    n_test_pts = 0
    sse_h = np.zeros(horizon, dtype=np.float64)
    n_windows = 0
    actual_chunks: list[np.ndarray] = []
    pred_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for xb, xb_fut, yb in test_loader:
            xb = xb.to(device)
            xb_fut = xb_fut.to(device)
            yb = yb.to(device)
            pred = model(xb, xb_fut)
            test_loss_sum += criterion(pred, yb).item()
            test_batches += 1
            y_kw = scaled_to_kw(yb, inv_offset, inv_scale)
            p_kw = scaled_to_kw(pred, inv_offset, inv_scale)
            if collect_predictions:
                actual_chunks.append(y_kw.detach().cpu().numpy())
                pred_chunks.append(p_kw.detach().cpu().numpy())
            err2 = (y_kw - p_kw) ** 2
            sse_kw += float(torch.sum(err2).item())
            n_test_pts += yb.numel()
            sse_h += err2.sum(dim=0).detach().cpu().numpy()
            n_windows += yb.shape[0]
    test_loss = test_loss_sum / max(test_batches, 1)
    test_rmse_kw = (sse_kw / max(n_test_pts, 1)) ** 0.5
    rmse_per_h = np.sqrt(sse_h / max(n_windows, 1))
    return test_loss, test_rmse_kw, rmse_per_h, actual_chunks, pred_chunks


def wandb_log_per_horizon_rmse(
    prefix: str,
    rmse_per_h: np.ndarray,
    epoch: int | None = None,
) -> dict[str, float]:
    """Build flat W&B metrics: {prefix}/rmse_kw_h01 ... and summary h01, h_mid, h_last."""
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
    if args.persistence_residual_leads < 0:
        raise SystemExit("--use-persistence-residual K must be >= 0")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    csv_path = args.csv if args.csv is not None else Path(__file__).resolve().parent / CSV_BY_BUILDING[args.building]
    df, n_before_drop, n_after_drop = load_and_clean_csv(csv_path)
    load_col = "Building Load (kW)"
    time_col = "DateTime"

    lat = lon = None
    temp_c: np.ndarray | None = None
    t_inv_off = t_inv_scl = t_a = t_b = 0.0
    if not args.no_temp:
        lat, lon = COORDS_BY_BUILDING[args.building]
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

    n = len(df)
    split = int(0.8 * n)
    H = args.horizon
    if split < args.lookback + H or n - split < args.lookback + H:
        raise SystemExit(
            f"Not enough rows after split: n={n}, split={split}, lookback={args.lookback}, horizon={H}"
        )

    train_slice = df.iloc[:split]
    scaled_full, inv_offset, inv_scale, stat_a, stat_b = fit_transform_load(
        df, train_slice, load_col, args.load_scale
    )
    if args.no_temp:
        scaled_temp = None
    else:
        assert temp_c is not None
        scaled_temp, t_inv_off, t_inv_scl, t_a, t_b = fit_transform_temp(
            temp_c, split, args.load_scale
        )
    features = build_feature_matrix(df, time_col, scaled_full, scaled_temp)
    cal_mat = calendar_matrix(df, time_col)
    n_future_per_step = N_CALENDAR_FEATURES + (0 if args.no_temp else 1)

    # Train: t in [lookback, split - H] so all targets lie in train
    train_end_t = split - H
    X_train, X_fut_train, y_train = make_sequences_dmo(
        features,
        scaled_full,
        cal_mat,
        scaled_temp,
        args.lookback,
        H,
        args.lookback,
        train_end_t,
    )
    T = split
    last_t = n - 1
    test_start_t = T + args.lookback
    test_end_t = last_t - H + 1
    if test_start_t > test_end_t:
        raise SystemExit("Test region too short for leak-free multi-horizon windows.")
    X_test, X_fut_test, y_test = make_sequences_dmo(
        features,
        scaled_full,
        cal_mat,
        scaled_temp,
        args.lookback,
        H,
        test_start_t,
        test_end_t,
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(X_fut_train),
        torch.from_numpy(y_train),
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(X_fut_test),
        torch.from_numpy(y_test),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    device = pick_device()
    stem = args.building
    csv_tag = prediction_csv_suffix(
        args.hidden_size, H, args.persistence_residual_leads, not args.no_temp
    )
    _dmo_tag = "notemp_dmo" if args.no_temp else "wtemp_dmo"
    ckpt_path = args.models_dir / f"lstm_{stem}_{_dmo_tag}.pt"
    scaler_path = args.models_dir / f"scaler_{stem}_{_dmo_tag}.json"
    model = LoadLSTMDirectMO(
        input_size=features.shape[1],
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        horizon=H,
        persistence_residual_leads=args.persistence_residual_leads,
        n_future_features_per_step=n_future_per_step,
    ).to(device)
    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    start_epoch = 1
    resume_path = args.resume_from if args.resume_from is not None else ckpt_path
    if args.resume or args.resume_from is not None:
        if not resume_path.exists():
            raise SystemExit(f"Resume checkpoint not found: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)
        ck_future_n = checkpoint.get("n_future_features_per_step")
        if ck_future_n is None:
            ck_future_n = (
                N_CALENDAR_FEATURES
                if checkpoint.get("uses_future_calendar") is True
                else None
            )
        if ck_future_n is None:
            raise SystemExit(
                "Checkpoint predates future-context DMO (missing n_future_features_per_step). "
                "Older checkpoints are incompatible; train from scratch."
            )
        if int(ck_future_n) != n_future_per_step:
            raise SystemExit(
                "Resume mismatch for 'n_future_features_per_step': "
                f"checkpoint has {ck_future_n}, expected {n_future_per_step}"
            )
        pr_ckpt = checkpoint.get("persistence_residual_leads")
        if pr_ckpt is None:
            pr_ckpt = 1 if checkpoint.get("use_persistence_residual") else 0
        else:
            pr_ckpt = int(pr_ckpt)
        if pr_ckpt != args.persistence_residual_leads:
            raise SystemExit(
                "Resume mismatch for 'persistence_residual_leads': "
                f"checkpoint has {pr_ckpt}, expected {args.persistence_residual_leads}"
            )
        for key, expected in (
            ("input_size", features.shape[1]),
            ("hidden_size", args.hidden_size),
            ("num_layers", args.num_layers),
            ("dropout", args.dropout),
            ("lookback", args.lookback),
            ("horizon", H),
            ("load_scaler", args.load_scale),
            ("features_with_temperature", not args.no_temp),
            ("direct_multi_output", True),
            ("n_future_features_per_step", n_future_per_step),
        ):
            got = checkpoint.get(key, expected)
            if got != expected:
                raise SystemExit(
                    f"Resume mismatch for '{key}': checkpoint has {got}, expected {expected}"
                )
        head_w = checkpoint["model_state"].get("head.weight")
        exp_head_in = args.hidden_size + H * n_future_per_step
        if head_w is not None and head_w.shape[1] != exp_head_in:
            raise SystemExit(
                "Checkpoint head does not match future-context architecture "
                f"(expected in_features={exp_head_in}, got {head_w.shape[1]}). "
                "Old checkpoints are incompatible."
            )
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        prior_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = prior_epoch + 1
        print(f"Resuming from {resume_path} at epoch {start_epoch}")

    _wb_variant = "notemp-dmo" if args.no_temp else "wtemp-dmo"
    run_name = args.wandb_run_name or f"lstm-{args.building}-{_wb_variant}-H{H}"
    wandb_init_kwargs = {
        "project": args.wandb_project,
        "name": run_name,
        "config": {
            "model": "DirectMultiOutput",
            "building": args.building,
            "csv": str(csv_path),
            "open_meteo_lat": lat,
            "open_meteo_lon": lon,
            "weather": (
                "none (--no-temp)"
                if args.no_temp
                else (
                    "Open-Meteo Historical Forecast API temperature_2m, linear interp 15min"
                )
            ),
            "no_temp": args.no_temp,
            "features_with_temperature": not args.no_temp,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lookback": args.lookback,
            "horizon": H,
            "lr": args.lr,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "persistence_residual_leads": args.persistence_residual_leads,
            "load_scale_mode": args.load_scale,
            "rows_before_dropna": n_before_drop,
            "rows_after_dropna": n_after_drop,
            "train_rows": split,
            "test_rows": n - split,
            "n_train_windows": len(X_train),
            "n_test_windows": len(X_test),
            "inv_offset": inv_offset,
            "inv_scale": inv_scale,
            "device": str(device),
            "resume_enabled": args.resume or args.resume_from is not None,
            "start_epoch": start_epoch,
            "validate_every": max(0, args.validate_every),
            "per_horizon_rmse": args.per_horizon_rmse,
            "uses_future_calendar": True,
            "n_calendar_features": N_CALENDAR_FEATURES,
            "n_future_features_per_step": n_future_per_step,
            "future_flat_dim": H * n_future_per_step,
        },
    }
    if args.resume_wandb_id:
        wandb_init_kwargs["id"] = args.resume_wandb_id
        wandb_init_kwargs["resume"] = "allow"
    wandb.init(**wandb_init_kwargs)

    end_epoch = start_epoch + args.epochs - 1
    validate_every = max(0, args.validate_every)
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for xb, xb_fut, yb in train_loader:
            xb = xb.to(device)
            xb_fut = xb_fut.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb, xb_fut)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_loss = epoch_loss / max(n_batches, 1)
        wandb.log({"train/loss": train_loss, "epoch": epoch})
        if (
            validate_every > 0
            and epoch % validate_every == 0
            and epoch != end_epoch
        ):
            tl, tr, tr_h, _, _ = evaluate_test_split(
                model,
                device,
                test_loader,
                criterion,
                inv_offset,
                inv_scale,
                collect_predictions=False,
                horizon=H,
            )
            log_d = {"test/loss": tl, "test/rmse_kw": tr, "epoch": epoch}
            if args.per_horizon_rmse:
                log_d.update(wandb_log_per_horizon_rmse("test", tr_h))
            wandb.log(log_d)
            model.train()

    test_loss, test_rmse_kw, test_rmse_h, test_actual_kw_chunks, test_pred_kw_chunks = (
        evaluate_test_split(
            model,
            device,
            test_loader,
            criterion,
            inv_offset,
            inv_scale,
            collect_predictions=True,
            horizon=H,
        )
    )
    _, _, train_rmse_h, train_actual_kw_chunks, train_pred_kw_chunks = evaluate_test_split(
        model,
        device,
        train_eval_loader,
        criterion,
        inv_offset,
        inv_scale,
        collect_predictions=True,
        horizon=H,
    )
    final_log = {
        "test/loss": test_loss,
        "test/rmse_kw": test_rmse_kw,
        "epoch": end_epoch,
    }
    if args.per_horizon_rmse:
        final_log.update(wandb_log_per_horizon_rmse("test", test_rmse_h))
        final_log.update(wandb_log_per_horizon_rmse("train_eval", train_rmse_h))
    wandb.log(final_log)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "input_size": features.shape[1],
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "lookback": args.lookback,
            "horizon": H,
            "persistence_residual_leads": args.persistence_residual_leads,
            "load_scaler": args.load_scale,
            "features_with_temperature": not args.no_temp,
            "direct_multi_output": True,
            "epoch": end_epoch,
            "wandb_run_id": wandb.run.id if wandb.run is not None else None,
            "uses_future_calendar": True,
            "n_calendar_features": N_CALENDAR_FEATURES,
            "n_future_features_per_step": n_future_per_step,
            "future_flat_dim": H * n_future_per_step,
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
        "features_with_temperature": not args.no_temp,
        "horizon": H,
        "direct_multi_output": True,
    }
    if not args.no_temp:
        scaler_json["temp_inv_offset"] = t_inv_off
        scaler_json["temp_inv_scale"] = t_inv_scl
        scaler_json["temp_scale_mode"] = args.load_scale
        scaler_json["open_meteo_latitude"] = lat
        scaler_json["open_meteo_longitude"] = lon
    if args.load_scale == "minmax":
        scaler_json["load_min"] = stat_a
        scaler_json["load_max"] = stat_b
        if not args.no_temp:
            scaler_json["temp_min_c"] = t_a
            scaler_json["temp_max_c"] = t_b
    else:
        scaler_json["load_mean"] = stat_a
        scaler_json["load_scale"] = stat_b
        if not args.no_temp:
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
    n_win = min(len(test_a), len(test_p), max(test_end_t - test_start_t + 1, 0))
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
    n_train_win = min(len(tr_a), len(tr_p), max(train_end_t - args.lookback + 1, 0))
    train_pred_times = pd.DatetimeIndex(
        df.iloc[args.lookback : args.lookback + n_train_win][time_col]
    )
    train_row: dict = {
        "DateTime": train_pred_times.strftime("%m/%d/%Y %H:%M"),
        "Split": ["train"] * n_train_win,
        "Actual_kW": tr_a[:n_train_win, 0],
        "Pred_kW": tr_p[:n_train_win, 0],
    }
    for h in range(H):
        train_row[f"Actual_kW_h{h + 1:02d}"] = tr_a[:n_train_win, h]
        train_row[f"Pred_kW_h{h + 1:02d}"] = tr_p[:n_train_win, h]
    train_pred_df = pd.DataFrame(train_row)
    train_pred_df.to_csv(train_preds_csv_path, index=False)

    print(
        f"Done {args.building}: train_loss(last)={train_loss:.6f} "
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
