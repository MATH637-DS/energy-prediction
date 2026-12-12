"""Score the saved src/models/baseline models and the Ridge model on the baselines' own test sets.

uv run python -m energy_prediction.model_evaluation.compare_baselines [--lookback-hours 24] [--out FILE]

Run from the repository root (the baseline code is imported as ``src.models``).

- Baselines: the saved artifacts in artifacts/baseline are loaded as-is and
  predict the saved test split data/training/lookback_{L}h_horizon_{H}h/test.csv.
- Ridge and the seasonal-naive baseline are fitted only on origins whose target
  was published before the baselines' test period starts, then predict the
  same test origins.
- Metrics follow the project description: MAE and RMSE in kW per building and
  horizon, on scorable targets, over the origins every model predicted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.config import ROOT
from energy_prediction.ridge.features import HORIZONS, build_features, forecast_origins
from energy_prediction.ridge.modeling import (
    TARGET,
    SeasonalNaive,
    ridge_model,
    training_rows,
)
from src.models.baseline.neural_network_6h import SimpleNN
from src.training.split_data import get_xy, load_saved_splits

ARTIFACTS = ROOT / "artifacts" / "baseline"


def baseline_predictions(lookback_hours: int, horizon: int) -> pd.DataFrame:
    """Long table (origin, building, model, prediction, actual) for the saved baselines."""
    _, test = load_saved_splits(lookback_hours, horizon_hours=horizon)
    X, y = get_xy(test)
    stem = f"{horizon}h_lookback_{lookback_hours}h"

    linear = joblib.load(ARTIFACTS / f"linear_regression_{stem}.joblib")
    if list(X.columns) != linear["feature_columns"]:
        raise ValueError("test columns do not match the linear model's features")
    preds = {
        "linear_regression": linear["model"].predict(linear["scaler"].transform(X))
    }

    saved = torch.load(ARTIFACTS / f"neural_network_{stem}.pt", weights_only=False)
    if list(X.columns) != saved["feature_columns"]:
        raise ValueError("test columns do not match the network's features")
    net = SimpleNN(saved["input_size"], saved["hidden_size"], saved["output_size"])
    net.load_state_dict(saved["model_state_dict"])
    net.eval()
    scaled = (X.to_numpy() - np.array(saved["scaler_mean"])) / np.array(
        saved["scaler_scale"]
    )
    with torch.no_grad():
        preds["neural_network"] = net(torch.FloatTensor(scaled)).numpy()

    frames = []
    for model, values in preds.items():
        for j, column in enumerate(y.columns):
            frames.append(
                pd.DataFrame(
                    {
                        "origin": test["origin_time"].to_numpy(),
                        "building": column.removeprefix("y_"),
                        "model": model,
                        "prediction": values[:, j],
                        "actual": y[column].to_numpy(),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True), test["submission_time"].min()


def ridge_predictions(
    demand: pd.DataFrame,
    forecasts: pd.DataFrame,
    horizon: int,
    test_origins: pd.DatetimeIndex,
    test_start: pd.Timestamp,
) -> pd.DataFrame:
    """Ridge and seasonal naive, trained on targets observed before ``test_start``."""
    frames = []
    origins = forecast_origins(demand)
    for b in BUILDINGS:
        rows = training_rows(build_features(demand, forecasts, b, horizon, origins))
        train = rows[rows["target_time"] <= test_start]
        test = rows[rows["origin"].isin(test_origins)]
        for name, model in {
            "ridge": ridge_model(),
            "seasonal_naive": SeasonalNaive(),
        }.items():
            fitted = model.fit(train, train[TARGET])
            frames.append(
                pd.DataFrame(
                    {
                        "origin": test["origin"].to_numpy(),
                        "building": b,
                        "model": name,
                        "prediction": fitted.predict(test),
                        "actual": test[TARGET].to_numpy(),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def compare(lookback_hours: int = 24) -> pd.DataFrame:
    loaded = load_forecasts()
    demand = load_demand()
    results = []
    for h in HORIZONS:
        base, test_start = baseline_predictions(lookback_hours, h)
        origins = pd.DatetimeIndex(base["origin"].unique())
        ours = ridge_predictions(demand, loaded.table, h, origins, test_start)
        both = pd.concat([base, ours], ignore_index=True)
        # score only origins every model predicted
        per_model = both.groupby("model")["origin"].apply(set)
        common = set.intersection(*per_model)
        both = both[both["origin"].isin(common)]
        results.append(both.assign(horizon=h))
    return pd.concat(results, ignore_index=True)


def metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    err = predictions["prediction"] - predictions["actual"]
    scored = predictions.assign(abs_err=err.abs(), sq_err=err**2)
    out = scored.groupby(["building", "horizon", "model"]).agg(
        mae_kw=("abs_err", "mean"), rmse_kw=("sq_err", "mean"), n=("abs_err", "size")
    )
    out["rmse_kw"] = np.sqrt(out["rmse_kw"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lookback-hours", type=int, default=24)
    parser.add_argument(
        "--out", type=Path, help="optional CSV of per-prediction results"
    )
    args = parser.parse_args()

    predictions = compare(args.lookback_hours)
    table = metrics(predictions)
    order = ["seasonal_naive", "linear_regression", "neural_network", "ridge"]
    pd.set_option("display.width", 200)
    print(
        table[["mae_kw", "rmse_kw"]]
        .unstack("model")
        .reindex(columns=order, level=1)
        .round(2)
        .to_string()
    )
    print("\nOverall by horizon:")
    overall = metrics(predictions.assign(building="all"))
    print(
        overall[["mae_kw", "rmse_kw", "n"]]
        .unstack("model")
        .reindex(columns=order, level=1)
        .round(2)
        .to_string()
    )
    if args.out:
        predictions.to_csv(args.out, index=False)
        print(f"\nSaved predictions to {args.out}")


if __name__ == "__main__":
    main()
