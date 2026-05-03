# 1 Instructions


## Environment

From the repository root, create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Training scripts optionally log to [Weights & Biases](https://wandb.ai): run `wandb login` once, or set `WANDB_MODE=offline` for local-only runs (sync later with `wandb sync` as prompted).

## Running models (evaluation and charts)

Trained checkpoints, scalers, and **validation prediction CSVs** live under `models/`. You do not run a separate “inference server” for the write-up workflow: each training pass evaluates on the held-out test split and can emit wide CSVs with `Actual_kW_h*` / `Pred_kW_h*` columns.

- **Inspect metrics from an existing CSV:** use `plot_validation_horizon_charts.py` with either an explicit path or a short id embedded in the filename (the segment after the final underscore before `.csv`, often matching a W&B run id):

```bash
python plot_validation_horizon_charts.py --csv models/validation_preds_andover_lgbm_L15_n500_H96_notemp_stk_dmo_uaqch8gd.csv
python plot_validation_horizon_charts.py --wandb-id uaqch8gd
```

- **Batch re-runs of the sweep drivers** (optional): `run_building_load_final_lgbm.py` and `run_building_load_final_lstm.py` invoke `train_lgbm_temp_dmo.py` and `train_lstm_temp_dmo.py` with fixed grids (buildings, tree sizes or hidden sizes, horizon 96, etc.).

For full CLI options, run `python train_lgbm_temp_dmo.py --help` or `python train_lstm_temp_dmo.py --help`.

## Training new models

Train **LightGBM** (direct multi-horizon, default 96-step horizon) or **LSTM** per building. Building keys are `andover` and `brockton`; CSV paths default to the competition files beside the README unless you pass `--csv`.

**LightGBM** — example aligned with the best reported settings (500 trees, 15 leaves, `min_child_samples` 100, standard-scaled load):

```bash
python train_lgbm_temp_dmo.py --building andover --horizon 96 --n-estimators 500 \
  --learning-rate 0.05 --num-leaves 15 --min-child-samples 100 --load-scale standard \
  --wandb-project building_load_final --register-index
```

Add `--no-temp` to drop temperature features (as for the best Andover LGBM). Use `--train-calendar-days D` to cap the train window to the first *D* days for limited-data experiments.

**LSTM** — example with 32 hidden units, horizon 96, standard scaling, optional persistence residual on the first four leads:

```bash
python train_lstm_temp_dmo.py --building andover --horizon 96 --hidden-size 32 \
  --load-scale standard --use-persistence-residual 4 --validate-every 15 --epochs 30 \
  --wandb-project building_load_final --register-index
```

Pass `--no-temp` to match temperature-ablated LSTM setups.

**Registering runs for the web app:** add `--register-index` so the script appends an entry to `models/index_validation_runs.json` and writes uniquely named `validation_preds_*.csv` files the UI can load.

## Building load web app

The interactive viewer is `index.html` at the repo root. It loads `models/index_validation_runs.json` and prediction CSVs via `fetch()`, so you must **serve the project over HTTP** (opening the file directly from disk will fail in typical browsers).

From the repository root:

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000/index.html` in a browser. Use the toolbar to pick a registered run (labels come from the index file) and the building/date controls to explore validation-period forecasts against actual load.
