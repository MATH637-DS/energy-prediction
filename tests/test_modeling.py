import numpy as np
import pandas as pd
import pytest

from energy_prediction.ridge.features import ANCHORS, MAX_HORIZON
from energy_prediction.ridge.modeling import (
    PurgedTimeSeriesSplit,
    RidgeFeatures,
    SeasonalNaive,
    anchor_weights,
    backtest,
    fit_anchor_models,
    forecast_curve,
    ridge_model,
)

START = pd.Timestamp("2026-11-02T00:00:00Z")


def make_table(days: int = 14, horizon: int = 24, seed: int = 0) -> pd.DataFrame:
    """Synthetic feature table where the target is linear in the inputs."""
    rng = np.random.default_rng(seed)
    origin = pd.date_range(START, periods=24 * days, freq="h", tz="UTC")
    target = origin + pd.Timedelta(hours=horizon)
    hour = target.hour.to_numpy()
    temp = rng.normal(8, 4, len(origin))
    week = rng.normal(200, 10, len(origin))
    table = pd.DataFrame(
        {
            "origin": origin,
            "cutoff": origin - pd.Timedelta(minutes=10),
            "target_time": target,
            "hour_local": hour,
            "day_type": np.where(target.day_of_week >= 5, "weekend", "weekday"),
            "block": np.where(hour < 12, "am", "pm"),
            "temp_fc": temp,
            "temp_fc_mean_2h": temp + 0.5,
            "demand_day_lag": week + rng.normal(0, 1, len(origin)),
            "demand_week_lag": week,
            "demand_mean_24h": np.full(len(origin), 200.0),
            "target_scorable": True,
        }
    )
    table["target_kw"] = 50 + 0.8 * week - 5 * temp + 10 * (hour >= 12)
    return table


def test_purge_drops_training_targets_after_test_cutoff() -> None:
    table = make_table(horizon=24)
    cv = PurgedTimeSeriesSplit(table, n_splits=3, test_size=48)
    for train, test in cv.split(table):
        assert table["target_time"].iloc[train].max() <= table["cutoff"].iloc[test[0]]
        assert train.max() < test.min()
        # 24 h horizon -> roughly the last 24 origins before the test are purged
        assert test[0] - train.max() > 20


def test_purge_rejects_unsorted_rows() -> None:
    with pytest.raises(ValueError):
        PurgedTimeSeriesSplit(make_table().iloc[::-1], n_splits=3)


def test_ridge_features_handles_unseen_slot() -> None:
    table = make_table()
    features = RidgeFeatures().fit(table[table["day_type"] == "weekday"])
    design = features.transform(table)
    weekend_rows = table["day_type"] == "weekend"
    slot_cols = [c for c in design.columns if c.startswith("slot=")]
    assert (design.loc[weekend_rows, slot_cols] == 0).all().all()
    assert "temp_fc*block=am" in design.columns


def test_ridge_learns_a_linear_target() -> None:
    table = make_table()
    model = ridge_model().fit(table, table["target_kw"])
    error = model.predict(table) - table["target_kw"]
    assert np.abs(error).mean() < 1.0


def test_backtest_shape_and_baseline() -> None:
    result = backtest(make_table(), n_splits=3, test_days=2)
    assert set(result["model"]) == {"seasonal_naive", "ridge"}
    assert len(result) == 6
    mae = result.groupby("model")["mae_kw"].mean()
    assert mae["ridge"] < mae["seasonal_naive"]


def test_seasonal_naive_returns_week_lag() -> None:
    table = make_table()
    assert np.array_equal(
        SeasonalNaive().predict(table), table["demand_week_lag"].to_numpy()
    )


class Constant:
    """Stand-in fitted model that always predicts ``value``."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def test_anchor_weights_exact_and_between() -> None:
    assert anchor_weights(24) == {24: 1.0}
    assert anchor_weights(36) == {24: 0.5, 48: 0.5}
    w = anchor_weights(100)
    assert set(w) == {96, 120} and sum(w.values()) == pytest.approx(1)


def test_anchor_weights_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        anchor_weights(169)


def test_forecast_curve_blends_anchor_models(synthetic_data) -> None:
    demand, forecasts = synthetic_data
    models = {h: Constant(float(h)) for h in ANCHORS}
    origin = demand.index[-1].floor("h") - pd.Timedelta(days=1)
    curve = forecast_curve(models, demand, forecasts, "residence", origin)
    assert len(curve) == MAX_HORIZON
    by_h = curve.set_index("horizon")["prediction_kw"]
    # A constant model predicts its horizon, so the linear blend recovers h exactly.
    assert by_h[6] == 6.0 and by_h[9] == pytest.approx(9.0)
    # Synthetic snapshots reach 30 h (54 h with the day-before fill): NaN beyond.
    assert np.isnan(by_h[100])


def test_fit_anchor_models_one_per_anchor(synthetic_data) -> None:
    demand, forecasts = synthetic_data
    models = fit_anchor_models(demand, forecasts, "residence", anchors=(6, 24))
    assert set(models) == {6, 24}
