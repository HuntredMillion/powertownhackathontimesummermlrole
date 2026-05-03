# Power Town — building load forecasting

One **direct 96-step (24 h)** forecaster per building (**Andover** / **Brockton**) on 15-minute load data, comparing **LightGBM** (stacked multi-horizon regression) and **LSTM** (sequence encoder + vector head). Optional weather features via Open-Meteo; optional **Weights & Biases** logging.

**Report (graphs + methods/results):** see `writeup.qmd` (render to PDF with Quarto/R Markdown, or use the exported PDF if included in the repo).

---

## Setup and run

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the CSVs in the repo root (`Andover_MA_Building_load_1.csv`, `Brockton_MA_Building_load_2.csv`) or pass `--csv` to the train scripts.

**Train LightGBM** (example — best Andover variant omits temperature with `--no-temp`):

```bash
python train_lgbm_temp_dmo.py --building andover --horizon 96 --n-estimators 500 \
  --learning-rate 0.05 --num-leaves 15 --min-child-samples 100 --load-scale standard \
  --wandb-project building_load_final --register-index --no-temp
```

**Train LSTM:**

```bash
python train_lstm_temp_dmo.py --building andover --horizon 96 --hidden-size 32 \
  --load-scale standard --use-persistence-residual 4 --epochs 30 \
  --wandb-project building_load_final --register-index
```

Use `python train_lgbm_temp_dmo.py --help` / `python train_lstm_temp_dmo.py --help` for all flags (limited train window: `--train-calendar-days`, ablate weather: `--no-temp`, checkpoint dir: `--models-dir`).

**Optional batch sweeps:** `python run_building_load_final_lgbm.py`, `python run_building_load_final_lstm.py`.

**Per-horizon charts from saved validation CSVs** (under `models/`):

```bash
python plot_validation_horizon_charts.py --wandb-id uaqch8gd
```

**W&B:** `wandb login`, or `export WANDB_MODE=offline` for local-only runs.

**Interactive validation viewer:** from repo root, `python3 -m http.server 8000`, then open `http://localhost:8000/index.html` (must be served over HTTP so `fetch()` can load `models/` JSON and CSVs).

---

## Design write-up (hackathon brief)

### How the data were prepared

Chronological **80/20 train/test** split; rows with missing load dropped; test windows require full lookback inside the test period to avoid leakage. Load is scaled (standard or min–max) using **train-split** statistics only. Holidays use a US calendar mask. Where used, temperature is merged from **Open-Meteo Historical Forecast** (short lead) as a proxy for operational forecast weather.

### Features used

**LSTM:** per-timestep vector — scaled load, sin/cos day-of-week and hour-of-day, holiday flag, temperature (when not using `--no-temp`).

**LightGBM:** engineered **lags** on load (e.g. *t−1…t−4*, *t−96…*, *t−192*, *t−672*) and temperature, plus **rolling** load statistics (means / std / 24 h max) as described in the report.

### Model(s) selected and why

**LSTM** — default deep sequence baseline for multivariate temporal patterns. **LightGBM** — strong tabular baseline on explicit lag/rolling features, fast to train and to run at inference. Both predict the **next 96 steps** in one forward pass (direct multi-output).

### How forecasting quality was evaluated

**RMSE in kW**, pooled and per forecast lead where logged; temporal split so the model is never trained on future test intervals. Validation prediction tables (`validation_preds_*.csv`) pair `Actual_kW_h*` / `Pred_kW_h*` for analysis and the web UI.

### Performance with limited historical data

Training can be restricted with `--train-calendar-days` (first *D* days as train). With only ~2 weeks of history, Brockton remains relatively usable; Andover degrades more in naive mean-load terms but still tracks coarse diurnal shape — see the report figures and discussion of **online fine-tuning** as a mitigation.

### How quickly it runs

LightGBM training is on the order of **tens of seconds** on a laptop-class machine; full test-set validation inference is **sub-second**. LSTM is slower to train (GPU/MPS helps on Apple Silicon) but still modest for this data scale.

### Suitability for edge deployment

**LightGBM** is the better fit: tiny artifact size, very fast CPU inference, no neural runtime dependency. **LSTM** is feasible on-device with a small Torch bundle but heavier than boosting for this use case.

### What we would build next with more time

Richer **lag feature search**; explicit **peak / argmax** targets or calibration to reduce systematic bias for peak shaving; tighter handling of **regime shift** under limited history; more weather lead-time experiments aligned to real grid operations.
