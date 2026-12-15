# Ridge regression forecaster

A linear model that forecasts each building's demand 6 h and 24 h ahead. It combines:
- the building's daily and weekly schedule;
- the forecast temperature, with a separate slope for each time-of-day block;
- recent demand.

Across every building and both horizons, it is the most accurate model we have so far
(see [Results](#results)).

## Running it

All commands run from the repository root.

```bash
uv run python -m energy_prediction.model_evaluation.model_plots         # backtest + figures -> report/modeling/
uv run python -m energy_prediction.ridge.modeling                       # backtest only, prints per-fold table
uv run python -m energy_prediction.model_evaluation.compare_baselines   # Ridge vs the saved baseline models (temporary)
uv run pytest tests/test_features.py tests/test_modeling.py tests/test_model_plots.py
```

`model_plots` and `modeling` take `--splits` (default 5) and `--test-days` (default 2).

## How the model works

### Features: [`features.py`](features.py)
`build_features()` makes one row per **forecast origin** (a whole UTC hour), building and horizon.
Every input must already be available at the **cutoff**, which is 10 min before the origin:
- demand readings count by their `published_at` time;
- weather forecasts count by their `received_at` time.

This rule matters. Without it the backtest could use data the live submission won't have.

| Feature | Meaning |
|---|---|
| `day_type`, `hour_local` | Weekday or weekend, and the target hour in America/New_York (buildings follow local clock time) |
| `block` | Time-of-day block of the target hour, set per building from the EDA temperature slopes (`BUILDING_BLOCKS`) |
| `temp_fc` | Forecast temperature at the target, from the latest snapshot received by the cutoff |
| `temp_fc_mean_2h` | Mean forecast temperature over the 2 h before the target |
| `demand_day_lag` | Demand 24 h before the target, or the latest published reading if that isn't out yet |
| `demand_week_lag` | Demand 168 h before the target |
| `demand_mean_24h` | Mean demand over the 24 h before the cutoff |

Missing inputs stay NaN. `modeling.training_rows()` drops rows that have any missing input or an
unscorable target.

### Model: [`modeling.py`](modeling.py)
`ridge_model()` is a scikit-learn pipeline with three steps:
1. `RidgeFeatures` builds the design matrix:
   - one-hot (day type × local hour) gives the schedule level;
   - one-hot(block) × each temperature column gives a temperature slope per block;
   - the lag columns are passed through as-is.
2. `StandardScaler`.
3. `RidgeCV`, with the penalty picked by leave-one-out from 25 values between 1e-2 and 1e4.

Each building and horizon gets its own fit.

`SeasonalNaive` predicts the demand from one week earlier. That's the project's scoreboard
baseline, and every Ridge result is compared against it.

### Backtest
`backtest()` runs an expanding-window time-series CV:
- 5 folds, each testing on a 2-day window;
- the windows cover 2026-11-20 → 2026-12-01;
- each fold trains on roughly 400–600 origins.

`PurgedTimeSeriesSplit` also removes training rows whose target wasn't yet observed at the
test fold's first cutoff. Without that, the 24 h model would train on information from the future.

## Results

Data through 2026-12-01. Rerun the commands above after more data comes in, because every
number is recomputed.

### Cross-validated backtest (vs seasonal naive)

![Ridge accuracy](../../../report/modeling/figures/03_ridge_accuracy.png)

Mean MAE over the 5 folds, in kW (min–max across folds in brackets):

| Building | Ridge 6 h | Ridge 24 h | Seasonal naive |
|---|---|---|---|
| Classroom | 8.0 (5.0–11.0) | 8.2 (4.9–11.7) | 28.7 |
| Laboratory | 8.4 (6.4–9.5) | 8.7 (6.6–9.8) | 16.2 |
| Library | 8.5 (5.9–11.0) | 9.3 (5.9–11.7) | 30.4 |
| Recreation | 9.7 (4.9–13.9) | 12.0 (6.8–16.4) | 39.2 |
| Residence | 13.6 (7.1–16.6) | 15.9 (9.5–20.1) | 53.2 |

- Ridge cuts mean MAE by 46–75% compared with seasonal naive, depending on building and horizon.
  It beats seasonal naive in every one of the 50 folds.
- The 24 h model is only slightly worse than the 6 h model. Most of the signal comes from the
  schedule and temperature, not from recent demand.
- The residence hall is the hardest building. It has the largest errors and the widest spread
  between folds.

More detail is in [`report/modeling/`](../../../report/modeling/):

| File | Shows |
|---|---|
| `figures/01_feature_correlation_6h.png`, `02_…_24h.png` | Correlation of the features the model trains on |
| `figures/03_ridge_accuracy.png` | Mean MAE / RMSE per building × horizon, with fold whiskers and the naive baseline |
| `figures/04_ridge_accuracy_by_fold.png` | MAE of each CV test window over time |
| `figures/05_accuracy_table.png` | The MAE / RMSE numbers as a table |
| `backtest_folds.csv`, `backtest_summary.csv` | Raw per-fold and summary metrics |

### Against the team's baseline models (`compare_baselines`, temporary)
This test uses the saved linear-regression and neural-network models in `artifacts/baseline/` on
their own test split:
- origins from 2026-11-15 to 2026-11-20;
- every model scored on the same scorable targets.

Ridge and seasonal naive were fitted only on targets published before that test period started.

Overall MAE / RMSE in kW:

| Horizon | Seasonal naive | Linear regression | Neural network | **Ridge** | n |
|---|---|---|---|---|---|
| 6 h | 27.2 / 33.2 | 19.2 / 24.9 | 20.9 / 28.4 | **11.1 / 14.3** | 525 |
| 24 h | 26.8 / 32.8 | 26.3 / 35.7 | 38.8 / 48.0 | **11.3 / 15.2** | 505 |

MAE by building, in kW:

| Building | Horizon | Naive | Linear | NN | Ridge |
|---|---|---|---|---|---|
| Classroom | 6 h | 23.2 | 26.5 | 24.1 | **10.2** |
| | 24 h | 22.9 | 38.2 | 41.3 | **10.1** |
| Laboratory | 6 h | 12.4 | 10.7 | 20.7 | **8.1** |
| | 24 h | 12.2 | 11.6 | 49.1 | **7.6** |
| Library | 6 h | 24.1 | 13.2 | 15.8 | **9.3** |
| | 24 h | 23.6 | 16.9 | 33.2 | **8.9** |
| Recreation | 6 h | 31.0 | 23.2 | 21.6 | **10.4** |
| | 24 h | 30.4 | 35.6 | 29.6 | **10.6** |
| Residence | 6 h | 45.4 | 22.2 | 22.4 | **17.6** |
| | 24 h | 44.8 | 29.2 | 40.7 | **19.5** |

- Ridge wins in all 10 building × horizon cells.
- At 24 h, the baseline models lose most of their edge over seasonal naive, and the neural network
  does worse than it. Ridge holds steady.
- This is one test window of about 5 days, so treat the exact gaps as rough. The backtest above is
  the more reliable estimate.

## Files

| File | Purpose |
|---|---|
| [`features.py`](features.py) | `build_features()`, `live_features()`, per-building `BUILDING_BLOCKS` |
| [`modeling.py`](modeling.py) | `ridge_model`, `SeasonalNaive`, `PurgedTimeSeriesSplit`, `backtest` |

Evaluation and experiments live in [`../model_evaluation/`](../model_evaluation/):

| File | Purpose |
|---|---|
| [`model_plots.py`](../model_evaluation/model_plots.py) | Writes the figures and CSVs in `report/modeling/` |
| [`feature_analysis.py`](../model_evaluation/feature_analysis.py) | Feature ablations and OLS / Lasso comparison -> `report/modeling/feature_analysis/` |
| [`compare_baselines.py`](../model_evaluation/compare_baselines.py) | Temporary: scores Ridge against `artifacts/baseline/`. It imports `src.models`, so run it from the repo root |
| [`compare_temp_memory.py`](../model_evaluation/compare_temp_memory.py) | Side experiment (longer temperature memory), not part of the model |
