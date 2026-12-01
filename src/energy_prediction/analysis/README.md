# Exploratory analysis

Repeatable statistical analysis of the collected demand and weather-forecast data. It backs up the
modelling choices with measurements: which signals predict demand, how far ahead, and how much noise
is left over. It reads only `data/observations.jsonl` and `data/weather_forecasts.jsonl` and never
calls the API.

## Running it

```bash
uv run python -m energy_prediction.analysis             # print all tables, save to report/eda/
uv run python -m energy_prediction.analysis --no-save   # print only
uv run python -m energy_prediction.analysis --out DIR   # save somewhere else
uv run pytest tests/test_analysis.py
```

Output:
- `report/eda/summary.md` collects every table as Markdown for the report.
- `report/eda/outputs/` holds one CSV per table.
Rerun it after collecting new data. Every number is recomputed from the files.

## Files

### `loaders.py`: reading the data
- `load_demand()` reads `observations.jsonl` into one row per 15-min timestamp (UTC index), with a
  column per building (kW), observed `temperature_c`, `quality`, `scorable` and `published_at`.
  A malformed line raises an error.
- `load_forecasts()` reads `weather_forecasts.jsonl` into long form: one row per (snapshot, valid hour),
  with `as_of`, `received_at`, `valid_at`, `lead_hours` and `temperature_c`. Malformed lines or periods
  are **skipped and listed** in `ForecastLoad.skipped` instead of aborting.
- `to_local()` converts timestamps to America/New_York. Building schedules follow local time, and DST
  ended on 2026-11-01.
- `regular_grid()` reindexes onto the full 15-min grid, so a shift of *n* rows is always *n* × 15 min
  even when a reading is missing.

This is separate from `dashboard.load_observations()` so the analysis doesn't import torch or the model code.

### `profile.py`: what the data looks like
| Function | Output |
|---|---|
| `coverage()` | Date range, row count, missing timestamps, live/stale and scorable counts |
| `describe()` | Summary statistics per building and for temperature |
| `daily_means()` | Mean demand and temperature per local day, plus the share of slots observed |
| `weekday_weekend()` | Mean demand on weekdays vs weekends |
| `hourly_profile()` | Mean demand by local hour: the daily schedule |

### `seasonality.py`: how demand repeats
- `autocorrelations()` gives the correlation of demand with itself 6 h, 24 h and 1 week earlier. Low at 6 h
  but high at 24 h / 1 week means demand is driven by the daily and weekly schedule, not by its recent level.
- `ramp_hours()` gives the UTC hour of the steepest weekday rise before and after DST ended. A one-hour
  shift shows a building follows local clock time, so hour features must use local time.

### `weather.py`: temperature effects and forecast quality
- `temperature_correlation()` correlates 15-min demand with observed temperature.
- `daily_temperature_response()` regresses daily mean demand on daily mean temperature. The slope
  (kW per °C) and R² show which buildings are heating-driven. Partial days are excluded.
- `forecast_error()` gives bias, MAE and RMSE of forecast temperature against observed temperature at
  6 / 24 / 72 h lead. Positive bias means the forecast runs warm. Observed temperatures are whole °C,
  so about 0.3 °C of the error is rounding.
- `forecast_summary()` reports snapshot count, spacing, and how far ahead each snapshot reaches.

### `residuals.py`: what a simple model misses
- `profile_temperature_fit()` fits `demand ~ 1 + temperature + mean[day type, local hour]` per building
  and reports the leftover error (MAE, SD) and its autocorrelation at 15 min / 1 h / 6 h / 24 h.
  - High autocorrelation at 15 min–1 h but low at 6 h means recent errors don't help much at the 6 h horizon.
  - Remaining autocorrelation at 24 h means structure the profile misses, such as temperature × hour effects.
  - The profile is fitted in-sample, so this is a diagnostic, not a forecast accuracy figure.

### `temperature_slopes.py`: temperature sensitivity by hour of day
Demand is first averaged to one value per (local day, local hour), so each day counts once.
- `hourly_temperature_slopes()` regresses demand on observed temperature separately at each local hour,
  giving a slope (kW per °C) with its 95% CI and R². It does this pooled (weekday and weekend share a
  slope, with a weekend intercept shift) and separately for weekdays and weekends.
  - Where the pooled slope changes is where time-of-day blocks should break.
  - Weekday vs weekend shows whether weekends need their own slopes.
- `slope_matrix()` reshapes those slopes into an hour × building table.
- `block_slopes()` fits one slope per time-of-day block, with hour fixed effects as in the model. It
  takes the same block format as `features.BuildingConfig`, one set or a dict per building
  (`features.BUILDING_BLOCKS`).

### `__main__.py`: entry point
Runs every function above, prints the tables, and writes the CSVs and `summary.md`.

### `plots.py`: figures
```bash
uv run python -m energy_prediction.analysis.plots        # PNGs to report/eda/figures/
uv run python -m energy_prediction.analysis.plots --out DIR
```

| Figure | Shows |
|---|---|
| `01_overview.png` | Hourly demand per building over the whole record, with observed temperature in its own panel |
| `02_hourly_profile.png` | Weekday vs weekend mean demand by local hour: the daily schedule |
| `03_autocorrelation.png` | Autocorrelation curve out to 8 days, with the 6 h / 24 h / 168 h values marked |
| `04_dst_ramp.png` | Weekday profile by UTC hour before vs after DST ended: the one-hour shift |
| `05_temperature_response.png` | Daily mean demand vs temperature, with fitted slope (kW/°C) and R² |
| `06_forecast_error.png` | Weather-forecast MAE and bias against lead time (two panels, not a dual axis) |
| `07_residuals.png` | Leftover error after schedule + temperature, and its autocorrelation by lag |
| `08_temperature_slope_by_hour.png` | Temperature slope at each local hour with 95% CI, and the model's per-building block slopes dashed |
| `09_temperature_slope_by_day_type.png` | Weekday vs weekend temperature slope at each local hour |

To redraw only some figures, use `--only 08 09` (matches the start of the file name).

Each figure is built from the same functions as the tables, so the figures and the CSVs always agree.
Style: buildings are always separate panels named in the panel title. Within a panel, blue and orange
mark the comparison (weekday/weekend, after/before DST), consistently across figures. Key values are
written on the chart so it doesn't rely on colour alone.

## Tests
`tests/test_analysis.py` uses small synthetic data to check:
- local time on both sides of the DST change;
- lags measured in time rather than rows;
- forecast errors matched to the right valid hour;
- malformed forecast entries skipped;
- the DST ramp check;
- hourly and block temperature slopes recovering known slopes.
