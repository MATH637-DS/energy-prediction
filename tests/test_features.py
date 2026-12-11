import numpy as np
import pandas as pd
import pytest

from energy_prediction.analysis.loaders import BUILDINGS
from energy_prediction.ridge.features import block_of, build_features, live_features

START = pd.Timestamp("2026-10-27T00:00:00Z")
ORIGIN = pd.Timestamp("2026-11-05T12:00:00Z")  # Thursday, after DST end


def make_demand(days: int = 12) -> pd.DataFrame:
    """Each reading's value is its minutes since START, so the value names its timestamp."""
    index = pd.date_range(START, periods=96 * days, freq="15min", tz="UTC")
    minutes = ((index - START) / pd.Timedelta(minutes=1)).to_numpy(dtype=float)
    frame = pd.DataFrame({b: minutes for b in BUILDINGS}, index=index)
    frame["published_at"] = index + pd.Timedelta(seconds=30)
    frame["scorable"] = True
    frame["quality"] = "live"
    frame["temperature_c"] = 10.0
    return frame


def make_forecasts(received: list[pd.Timestamp], offset: float = 0.0) -> pd.DataFrame:
    """Snapshots whose temperature at valid_at = hours since START (+ offset per snapshot)."""
    rows = []
    for k, r in enumerate(received):
        for h in range(0, 60):
            valid = r.floor("h") + pd.Timedelta(hours=h)
            rows.append(
                {
                    "as_of": r,
                    "received_at": r,
                    "valid_at": valid,
                    "lead_hours": float(h),
                    "temperature_c": (valid - START) / pd.Timedelta(hours=1)
                    + k * offset,
                }
            )
    return pd.DataFrame(rows)


def minutes(ts: pd.Timestamp) -> float:
    return (ts - START) / pd.Timedelta(minutes=1)


def hours(ts: pd.Timestamp) -> float:
    return (ts - START) / pd.Timedelta(hours=1)


FORECASTS = make_forecasts([ORIGIN - pd.Timedelta(minutes=70)])


def row(horizon, origin=ORIGIN, demand=None, forecasts=FORECASTS, **kwargs):
    demand = make_demand() if demand is None else demand
    table = build_features(demand, forecasts, "residence", horizon, [origin], **kwargs)
    return table.iloc[0]


def test_24h_day_lag_is_latest_published_reading():
    r = row(24)
    assert r["demand_day_lag"] == minutes(ORIGIN - pd.Timedelta(minutes=15))
    assert r["demand_day_lag_age_min"] == 15


def test_6h_day_lag_is_same_time_yesterday():
    r = row(6)
    assert r["demand_day_lag"] == minutes(
        ORIGIN + pd.Timedelta(hours=6) - pd.Timedelta(hours=24)
    )
    assert r["demand_day_lag_age_min"] == 0


def test_reading_published_after_cutoff_is_not_used():
    demand = make_demand()
    late = ORIGIN - pd.Timedelta(minutes=15)
    demand.loc[late, "published_at"] = ORIGIN + pd.Timedelta(minutes=1)
    r = row(24, demand=demand)
    assert r["demand_day_lag"] == minutes(ORIGIN - pd.Timedelta(minutes=30))
    # the trailing mean also excludes it
    window = demand.loc[
        (demand.index > r["cutoff"] - pd.Timedelta(hours=24))
        & (demand.index <= r["cutoff"])
    ]
    expected = window.loc[window.index != late, "residence"].mean()
    assert r["demand_mean_24h"] == pytest.approx(expected)


def test_week_lag():
    r = row(6)
    assert r["demand_week_lag"] == minutes(r["target_time"] - pd.Timedelta(hours=168))


def test_forecast_snapshot_collected_after_cutoff_is_ignored():
    early = ORIGIN - pd.Timedelta(minutes=70)
    after_cutoff = ORIGIN - pd.Timedelta(minutes=5)  # cutoff is origin - 10 min
    r = row(6, forecasts=make_forecasts([early, after_cutoff], offset=100.0))
    assert r["temp_fc"] == hours(r["target_time"])  # offset 0 -> early snapshot


def test_no_snapshot_before_cutoff_gives_nan_temperature():
    r = row(6, forecasts=make_forecasts([ORIGIN]))
    assert np.isnan(r["temp_fc"]) and np.isnan(r["temp_fc_mean_2h"])


def test_temperature_window_mean():
    r = row(6)
    target_h = hours(r["target_time"])
    assert r["temp_fc_mean_2h"] == pytest.approx(((target_h - 1) + (target_h - 2)) / 2)


def test_local_hour_across_dst_end():
    origins = pd.DatetimeIndex(["2026-10-30T07:00:00Z", "2026-11-03T07:00:00Z"])
    table = build_features(make_demand(), FORECASTS, "classroom", 6, origins)
    assert list(table["hour_local"]) == [9, 8]  # 13:00 UTC is 09 EDT, then 08 EST


def test_day_type():
    assert row(6)["day_type"] == "weekday"  # Thursday 5 Nov
    saturday = ORIGIN + pd.Timedelta(days=2)
    assert row(6, origin=saturday)["day_type"] == "weekend"


def test_blocks_are_per_building():
    # target 18:00 UTC = 13:00 EST
    assert row(6)["block"] == "midday"  # residence default
    custom = (("closed", 0), ("open", 8), ("closed_pm", 17))
    assert row(6, blocks=custom)["block"] == "open"


def test_live_row_matches_backtest_row():
    demand = make_demand()
    live = live_features(demand, FORECASTS, "residence", 24, ORIGIN)
    full = build_features(demand, FORECASTS, "residence", 24, [ORIGIN])
    pd.testing.assert_frame_equal(
        live, full.drop(columns=["target_kw", "target_scorable"])
    )
    assert not np.isnan(full["target_kw"].iloc[0])


def test_bad_blocks_rejected():
    with pytest.raises(ValueError):
        block_of([3], (("a", 6), ("b", 12)))
