"""Models and time-series cross-validation on the feature table from ``features.py``.

uv run python -m energy_prediction.ridge.modeling [--splits 5] [--test-days 2] [--out FILE]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.ridge.features import (
    ANCHORS,
    HORIZONS,
    MAX_HORIZON,
    build_features,
    forecast_origins,
    live_features,
)

LAG_COLUMNS: list[str] = ["demand_day_lag", "demand_week_lag", "demand_mean_24h"]
TARGET = "target_kw"


def temperature_columns(table: pd.DataFrame) -> list[str]:
    """``temp_fc`` plus the window-mean columns, whatever their window lengths.

    Also picks up ``temp_long_*`` columns that ``model_evaluation.compare_temp_memory`` adds.
    """
    windows = [
        c for c in table.columns if c.startswith(("temp_fc_mean_", "temp_long_"))
    ]
    return ["temp_fc", *windows]


def training_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Rows with a scorable target and every model input present, in origin order."""
    needed = [TARGET, *LAG_COLUMNS, *temperature_columns(table)]
    keep = table["target_scorable"] & table[needed].notna().all(axis=1)
    return table[keep].sort_values("origin").reset_index(drop=True)


class RidgeFeatures(BaseEstimator, TransformerMixin):
    """Feature table -> numeric design matrix for a linear model.

    - one-hot of (day type, local hour): the schedule level
    - one-hot(block) x each temperature column: a temperature slope per block
    - lag columns as-is
    Categories are learned in ``fit`` so unseen slots in test data become all-zero.

    ``temperature`` and ``lags`` switch those feature groups off for ablation
    studies (``model_evaluation.feature_analysis``); the live model uses both.
    """

    def __init__(self, temperature: bool = True, lags: bool = True) -> None:
        self.temperature = temperature
        self.lags = lags

    def fit(self, X: pd.DataFrame, y: object = None) -> RidgeFeatures:
        self.slots_ = sorted(self._slot(X).unique())
        self.blocks_ = sorted(X["block"].unique())
        self.temp_columns_ = temperature_columns(X) if self.temperature else []
        return self

    @staticmethod
    def _slot(X: pd.DataFrame) -> pd.Series:
        return X["day_type"] + "-" + X["hour_local"].astype(int).map("{:02d}".format)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        slot = self._slot(X)
        parts = {f"slot={s}": (slot == s).astype(float) for s in self.slots_}
        for b in self.blocks_:
            in_block = (X["block"] == b).astype(float)
            for t in self.temp_columns_:
                parts[f"{t}*block={b}"] = in_block * X[t]
        for c in LAG_COLUMNS if self.lags else []:
            parts[c] = X[c].astype(float)
        return pd.DataFrame(parts, index=X.index)


def ridge_model(alphas: np.ndarray | None = None) -> Pipeline:
    """Scaled Ridge with the penalty chosen by efficient leave-one-out inside each fit."""
    alphas = np.logspace(-2, 4, 25) if alphas is None else alphas
    return make_pipeline(RidgeFeatures(), StandardScaler(), RidgeCV(alphas=alphas))


class SeasonalNaive(BaseEstimator, RegressorMixin):
    """Demand one week before the target: the scoreboard's baseline."""

    def fit(self, X: pd.DataFrame, y: object = None) -> SeasonalNaive:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["demand_week_lag"].to_numpy(dtype=float)


class PurgedTimeSeriesSplit:
    """``TimeSeriesSplit`` that also drops training rows whose target is not yet
    observed at the test fold's first cutoff.

    Rows must be in origin order. Usable as ``cv=`` in sklearn when constructed
    with the same table that is passed as ``X``.
    """

    def __init__(
        self, table: pd.DataFrame, n_splits: int = 5, test_size: int | None = None
    ) -> None:
        self.n_splits = n_splits
        self.test_size = test_size
        self._target_time = table["target_time"].to_numpy()
        self._cutoff = table["cutoff"].to_numpy()
        if not table["origin"].is_monotonic_increasing:
            raise ValueError("rows must be sorted by origin")

    def get_n_splits(
        self, X: object = None, y: object = None, groups: object = None
    ) -> int:
        return self.n_splits

    def split(
        self, X: object, y: object = None, groups: object = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        base = TimeSeriesSplit(n_splits=self.n_splits, test_size=self.test_size)
        for train, test in base.split(self._target_time):
            first_cutoff = self._cutoff[test[0]]
            yield train[self._target_time[train] <= first_cutoff], test


# Models train-models can fit; each builds a fresh estimator for the features.py table.
MODELS: dict[str, Callable[[], BaseEstimator]] = {
    "ridge": ridge_model,
    "seasonal_naive": SeasonalNaive,
}
# The model used for live submissions. Change this (and retrain) to switch.
ACTIVE_MODEL = "ridge"


def default_models() -> dict[str, BaseEstimator]:
    return {"seasonal_naive": SeasonalNaive(), "ridge": ridge_model()}


def backtest(
    table: pd.DataFrame,
    models: dict[str, BaseEstimator] | None = None,
    n_splits: int = 5,
    test_days: int = 2,
) -> pd.DataFrame:
    """Expanding-window CV on one building/horizon table. One row per (model, fold)."""
    models = models or default_models()
    rows = training_rows(table)
    cv = PurgedTimeSeriesSplit(rows, n_splits=n_splits, test_size=24 * test_days)
    y = rows[TARGET].to_numpy()

    records = []
    for fold, (train, test) in enumerate(cv.split(rows)):
        for name, model in models.items():
            fitted = clone(model).fit(rows.iloc[train], y[train])
            error = fitted.predict(rows.iloc[test]) - y[test]
            records.append(
                {
                    "model": name,
                    "fold": fold,
                    "train_rows": len(train),
                    "test_start": rows["origin"].iloc[test[0]],
                    "target_start": rows["target_time"].iloc[test[0]],
                    "target_end": rows["target_time"].iloc[test[-1]],
                    "test_rows": len(test),
                    "mae_kw": np.abs(error).mean(),
                    "rmse_kw": np.sqrt(np.mean(error**2)),
                    "bias_kw": error.mean(),
                }
            )
    return pd.DataFrame(records)


def backtest_all(
    demand: pd.DataFrame,
    forecasts: pd.DataFrame,
    buildings: list[str] = BUILDINGS,
    horizons: tuple[int, ...] = HORIZONS,
    **kwargs: object,
) -> pd.DataFrame:
    """``backtest`` for every building and horizon, stacked."""
    origins = forecast_origins(demand)
    frames = []
    for b in buildings:
        for h in horizons:
            table = build_features(demand, forecasts, b, h, origins)
            result = backtest(table, **kwargs)
            frames.append(result.assign(building=b, horizon=h))
    return pd.concat(frames, ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Mean MAE/RMSE over folds, one row per building x horizon, models side by side."""
    return (
        results.groupby(["building", "horizon", "model"])[["mae_kw", "rmse_kw"]]
        .mean()
        .unstack("model")
        .round(2)
    )


# ---- 1 h - 1 week curve: Ridge at ANCHORS, linear blend in between ----------


def fit_anchor_models(demand, forecasts, building, origins=None, anchors=ANCHORS):
    """A Ridge model per anchor horizon for one building: {horizon: model}."""
    if origins is None:
        origins = forecast_origins(demand)
    models = {}
    for h in anchors:
        rows = training_rows(build_features(demand, forecasts, building, h, origins))
        models[h] = ridge_model().fit(rows, rows[TARGET].to_numpy())
    return models


def anchor_weights(h, anchors=ANCHORS):
    """{anchor: weight} for horizon h: the anchor itself, or its two neighbours
    weighted linearly by distance."""
    if h in anchors:
        return {h: 1.0}
    if not anchors[0] < h < anchors[-1]:
        raise ValueError(
            f"horizon {h} is outside the anchors {anchors[0]}-{anchors[-1]}"
        )
    above = next(a for a in anchors if a > h)
    below = max(a for a in anchors if a < h)
    w = (h - below) / (above - below)
    return {below: 1 - w, above: w}


def predict_horizon(models, row, h):
    """Blended prediction for a one-row feature table built at horizon h.
    NaN when an input the model needs is missing."""
    needed = [*LAG_COLUMNS, *temperature_columns(row)]
    if row[needed].isna().any(axis=None):
        return float("nan")
    return sum(
        w * float(models[a].predict(row)[0]) for a, w in anchor_weights(h).items()
    )


def forecast_curve(models, demand, forecasts, building, origin, horizons=None):
    """Forecasts for one building from one origin, 1 h to MAX_HORIZON ahead."""
    if horizons is None:
        horizons = range(1, MAX_HORIZON + 1)
    records = []
    for h in horizons:
        row = live_features(demand, forecasts, building, h, origin)
        records.append(
            {
                "horizon": h,
                "target_time": row["target_time"].iloc[0],
                "prediction_kw": predict_horizon(models, row, h),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--test-days", type=int, default=2)
    parser.add_argument("--out", type=Path, help="optional CSV of per-fold results")
    args = parser.parse_args()

    loaded = load_forecasts()
    if loaded.skipped:
        print(f"WARNING: skipped {len(loaded.skipped)} malformed forecast entries")
    results = backtest_all(
        load_demand(), loaded.table, n_splits=args.splits, test_days=args.test_days
    )
    pd.set_option("display.width", 160)
    print(summarize(results).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.out, index=False)
        print(f"\nSaved per-fold results to {args.out}")


if __name__ == "__main__":
    main()
