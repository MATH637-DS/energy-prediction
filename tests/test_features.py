from datetime import date

import numpy as np
import pandas as pd
import pytest

from energy_prediction.analysis.loaders import BUILDINGS
from energy_prediction.features import BuildingConfig, FeatureBuilder, FeatureConfig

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


@pytest.fixture
def builder() -> FeatureBuilder:
    forecasts = make_forecasts([ORIGIN - pd.Timedelta(minutes=70)])
    return FeatureBuilder(make_demand(), forecasts)


def row(
    builder: FeatureBuilder, horizon: int, origin: pd.Timestamp = ORIGIN
) -> pd.Series:
    return builder.build("residence", horizon, pd.DatetimeIndex([origin])).iloc[0]


def test_24h_day_lag_is_latest_published_reading(builder: FeatureBuilder) -> None:
    r = row(builder, 24)
    assert r["demand_day_lag"] == minutes(ORIGIN - pd.Timedelta(minutes=15))
    assert r["demand_day_lag_age_min"] == 15


def test_6h_day_lag_is_same_time_yesterday(builder: FeatureBuilder) -> None:
    r = row(builder, 6)
    assert r["demand_day_lag"] == minutes(
        ORIGIN + pd.Timedelta(hours=6) - pd.Timedelta(hours=24)
    )
    assert r["demand_day_lag_age_min"] == 0


def test_reading_published_after_cutoff_is_not_used() -> None:
    demand = make_demand()
    late = ORIGIN - pd.Timedelta(minutes=15)
    demand.loc[late, "published_at"] = ORIGIN + pd.Timedelta(minutes=1)
    b = FeatureBuilder(demand, make_forecasts([ORIGIN - pd.Timedelta(hours=1)]))
    r = row(b, 24)
    assert r["demand_day_lag"] == minutes(ORIGIN - pd.Timedelta(minutes=30))
    # the trailing mean also excludes it
    window = demand.loc[
        (demand.index > r["cutoff"] - pd.Timedelta(hours=24))
        & (demand.index <= r["cutoff"])
    ]
    expected = window.loc[window.index != late, "residence"].mean()
    assert r["demand_mean_24h"] == pytest.approx(expected)


def test_week_lag(builder: FeatureBuilder) -> None:
    r = row(builder, 6)
    assert r["demand_week_lag"] == minutes(r["target_time"] - pd.Timedelta(hours=168))


def test_forecast_snapshot_collected_after_cutoff_is_ignored() -> None:
    early = ORIGIN - pd.Timedelta(minutes=70)
    after_cutoff = ORIGIN - pd.Timedelta(minutes=5)  # cutoff is origin - 10 min
    b = FeatureBuilder(
        make_demand(), make_forecasts([early, after_cutoff], offset=100.0)
    )
    r = row(b, 6)
    assert r["temp_fc"] == hours(r["target_time"])  # offset 0 -> early snapshot


def test_temperature_window_mean(builder: FeatureBuilder) -> None:
    r = row(builder, 6)
    target_h = hours(r["target_time"])
    assert r["temp_fc_mean_2h"] == pytest.approx(((target_h - 1) + (target_h - 2)) / 2)


def test_local_hour_across_dst_end(builder: FeatureBuilder) -> None:
    origins = pd.DatetimeIndex(["2026-10-30T07:00:00Z", "2026-11-03T07:00:00Z"])
    table = builder.build("classroom", 6, origins)
    assert list(table["hour_local"]) == [9, 8]  # 13:00 UTC is 09 EDT, then 08 EST


def test_holiday_counts_as_weekend() -> None:
    config = FeatureConfig(holidays=frozenset({date(2026, 11, 5)}))
    b = FeatureBuilder(
        make_demand(), make_forecasts([ORIGIN - pd.Timedelta(hours=1)]), config
    )
    assert row(b, 6)["day_type"] == "weekend"
    assert row(b, 24)["day_type"] == "weekday"  # Friday 6 Nov
    assert "dow_local" not in row(b, 6).index


def test_blocks_are_per_building() -> None:
    config = FeatureConfig(
        buildings={
            **FeatureConfig().buildings,
            "classroom": BuildingConfig(
                blocks=(("closed", 0), ("open", 8), ("closed_pm", 17))
            ),
        }
    )
    b = FeatureBuilder(
        make_demand(), make_forecasts([ORIGIN - pd.Timedelta(hours=1)]), config
    )
    # target 18:00 UTC = 13:00 EST
    assert (
        b.build("classroom", 6, pd.DatetimeIndex([ORIGIN]))["block"].iloc[0] == "open"
    )
    assert (
        b.build("residence", 6, pd.DatetimeIndex([ORIGIN]))["block"].iloc[0] == "midday"
    )


def test_live_row_matches_backtest_row(builder: FeatureBuilder) -> None:
    live = builder.build_live("residence", 24, ORIGIN)
    full = builder.build("residence", 24, pd.DatetimeIndex([ORIGIN]))
    pd.testing.assert_frame_equal(
        live, full.drop(columns=["target_kw", "target_scorable"])
    )
    assert not np.isnan(full["target_kw"].iloc[0])


def test_bad_block_config_rejected() -> None:
    with pytest.raises(ValueError):
        BuildingConfig(blocks=(("a", 6), ("b", 12)))


def long_row(
    forecasts: pd.DataFrame, source: str, horizon: int, window: int = 24
) -> pd.Series:
    config = FeatureConfig(long_temp_hours=window, long_temp_source=source)
    return FeatureBuilder(make_demand(), forecasts, config).build(
        "residence", horizon, pd.DatetimeIndex([ORIGIN])
    ).iloc[0]


def test_long_temperature_observed_then_latest_forecast() -> None:
    forecasts = make_forecasts([ORIGIN - pd.Timedelta(minutes=70)])
    r = long_row(forecasts, "observed", horizon=6)
    # 6 h horizon, 24 h window: ORIGIN-18h .. ORIGIN-1h are published by the
    # cutoff (observed 10 °C); ORIGIN .. ORIGIN+5h come from the forecast.
    future = [hours(ORIGIN + pd.Timedelta(hours=j)) for j in range(6)]
    assert r["temp_long_24h"] == pytest.approx((18 * 10.0 + sum(future)) / 24)


def test_long_temperature_old_forecast_uses_snapshot_from_window_start() -> None:
    old = ORIGIN - pd.Timedelta(hours=19)
    forecasts = make_forecasts([old, ORIGIN - pd.Timedelta(minutes=70)], offset=100)
    target = ORIGIN + pd.Timedelta(hours=6)
    window = [hours(target - pd.Timedelta(hours=k)) for k in range(1, 25)]
    r6 = long_row(forecasts, "old_forecast", horizon=6)
    assert r6["temp_long_24h"] == pytest.approx(np.mean(window))  # old snapshot, offset 0

    # 24 h horizon: the window starts at the origin, after the cutoff, so the
    # newest snapshot by the cutoff is used (offset 100).
    target = ORIGIN + pd.Timedelta(hours=24)
    window = [hours(target - pd.Timedelta(hours=k)) + 100 for k in range(1, 25)]
    r24 = long_row(forecasts, "old_forecast", horizon=24)
    assert r24["temp_long_24h"] == pytest.approx(np.mean(window))


def test_long_temperature_is_nan_without_enough_coverage() -> None:
    forecasts = make_forecasts([ORIGIN - pd.Timedelta(minutes=70)])
    assert np.isnan(long_row(forecasts, "old_forecast", horizon=6)["temp_long_24h"])


def test_long_temperature_is_a_model_input() -> None:
    from energy_prediction.modeling import temperature_columns

    forecasts = make_forecasts([ORIGIN - pd.Timedelta(minutes=70)])
    config = FeatureConfig(long_temp_hours=12)
    table = FeatureBuilder(make_demand(), forecasts, config).build(
        "residence", 6, pd.DatetimeIndex([ORIGIN])
    )
    assert temperature_columns(table) == ["temp_fc", "temp_fc_mean_2h", "temp_long_12h"]


def test_bad_long_temperature_config_rejected() -> None:
    with pytest.raises(ValueError):
        FeatureConfig(long_temp_hours=0)
    with pytest.raises(ValueError):
        FeatureConfig(long_temp_source="observed_later")
