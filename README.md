# Building load LSTM training

Trains one **next-step** forecaster per building (Andover / Brockton): 2-layer LSTM (128 units), lookback **96** intervals (15-minute data → 24 h history), batch size **32**, **SmoothL1Loss** on MinMax-scaled load (train-split min/max only).

**Per-timestep inputs:** scaled kW, cyclic day-of-week sin/cos, cyclic fractional hour-of-day sin/cos, `is_holiday` (1 only on these US calendar dates: New Year's Day, Memorial Day, Fourth of July, Labor Day, Thanksgiving, Christmas; observed days when the holiday is observed on an adjacent weekday are included for those same holidays).

## Setup

Use a virtual environment (recommended on macOS/Homebrew Python):

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On **Apple Silicon** (M1/M2/M3…), the official `torch` wheels use **MPS** (Metal). When you run training, the script prints whether it is using the Mac GPU (`mps`) or falling back to CPU.

## Weights & Biases

Log in so runs appear in the W&B UI:

```bash
wandb login
```

Set `WANDB_API_KEY` in the environment if you use CI or non-interactive shells. To train without uploading (local only):

```bash
export WANDB_MODE=offline
```

Sync offline runs later with `wandb sync <run-dir>` as printed by the CLI.

## Train

Default CSV paths are next to this README (`Andover_MA_Building_load_1.csv`, `Brockton_MA_Building_load_2.csv`).

```bash
python train_lstm.py --building andover  --wandb-project building-load-lstm
python train_lstm.py --building brockton --wandb-project building-load-lstm
```

Useful flags: `--epochs`, `--batch-size`, `--lookback`, `--lr`, `--wandb-run-name`, `--csv /path/to/file.csv`.

## Outputs

For each building, `models/` receives:

- `lstm_<building>.pt` — weights and hyperparameters needed to rebuild the network
- `scaler_<building>.json` — train-split `load_min` / `load_max` for inverse scaling

Training uses a **chronological 80/20** split; test sequences use only windows whose full lookback lies in the test period (no horizon leakage). Rows with missing load (e.g. leading blanks in Brockton) are dropped before splitting.
