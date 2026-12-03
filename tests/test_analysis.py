import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_prediction.analysis.loaders import (
    BUILDINGS,
    load_demand,
    load_forecasts,
    to_local,
)
from energy_prediction.analysis.seasonality import autocorrelations, ramp_hours, steps
from energy_prediction.analysis.weather import forecast_error


def test_to_local_handles_dst_end() -> None:
    index = pd.DatetimeIndex(["2026-10-31T13:00:00Z", "2026-11-02T13:00:00Z"])
    assert list(to_local(index).hour) == [9, 8]  # EDT (UTC-4), then EST (UTC-5)


def test_steps_counts_quarter_hours() -> None:
    assert steps(6) == 24
    assert steps(0.25) == 1
    with pytest.raises(ValueError):
        steps(0.1)


def test_autocorrelation_lag_is_in_time_not_rows() -> None:
    index = pd.date_range("2026-11-02", periods=96 * 10, freq="15min", tz="UTC")
    wave = np.sin(2 * np.pi * np.arange(len(index)) / 96)  # 24 h period
    frame = pd.DataFrame({"x": wave}, index=index).drop(index[100])  # one gap
    acf = autocorrelations(frame, (12, 24), columns=["x"])
    assert acf.loc["x", "lag_24h"] == pytest.approx(1.0, abs=1e-6)
    assert acf.loc["x", "lag_12h"] == pytest.approx(-1.0, abs=1e-6)


def test_forecast_error_uses_the_matching_valid_time() -> None:
    as_of = pd.Timestamp("2026-11-02T00:00:00Z")
    forecasts = pd.DataFrame(
        {
            "as_of": [as_of, as_of],
            "received_at": [as_of, as_of],
            "valid_at": [as_of + pd.Timedelta(hours=5), as_of + pd.Timedelta(hours=6)],
            "lead_hours": [5.0, 6.0],
            "temperature_c": [99.0, 10.0],
        }
    )
    demand = pd.DataFrame(
        {"temperature_c": [50.0, 9.0]},
        index=pd.DatetimeIndex(
            [as_of + pd.Timedelta(hours=5), as_of + pd.Timedelta(hours=6)]
        ),
    )
    result = forecast_error(forecasts, demand, (6,))
    assert result.loc[6, "n"] == 1
    assert result.loc[6, "bias_c"] == pytest.approx(1.0)


def test_load_forecasts_skips_malformed_entries(tmp_path: Path) -> None:
    good = {
        "as_of": "2026-11-02T00:00:00.000Z",
        "received_at": "2026-11-01T23:50:00.000Z",
        "periods": [
            {"valid_at": "2026-11-02T01:00:00.000Z", "temperature_c": 5.0},
            {"valfid_at": "2026-11-02T02:00:00.000Z", "temperature_c": 4.0},
            {"valid_at": "2026-11-02T03:00:00.000Za", "temperature_c": 3.0},
        ],
    }
    path = tmp_path / "forecasts.jsonl"
    path.write_text(json.dumps(good) + "\n{not json\n", encoding="utf-8")

    loaded = load_forecasts(path)
    assert len(loaded.table) == 1
    assert loaded.table.loc[0, "lead_hours"] == 1.0
    assert len(loaded.skipped) == 3


def test_ramp_moves_one_utc_hour_when_schedule_is_local() -> None:
    index = pd.date_range(
        "2026-10-26", "2026-11-14", freq="15min", tz="UTC", inclusive="left"
    )
    local_hour = to_local(index).hour
    on = (local_hour >= 8).astype(float) * 100  # steps up at 08:00 local
    frame = pd.DataFrame({b: on for b in BUILDINGS}, index=index)
    result = ramp_hours(frame, buildings=("classroom",))
    assert result.loc["before DST end", "classroom_ramp_utc_hour"] == 12
    assert result.loc["after DST end", "classroom_ramp_utc_hour"] == 13


def test_hourly_temperature_slopes_recover_hour_specific_slopes() -> None:
    from energy_prediction.analysis.temperature_slopes import (
        block_slopes,
        hourly_temperature_slopes,
        slope_matrix,
    )

    index = pd.date_range("2026-11-02", periods=96 * 21, freq="15min", tz="UTC")
    local_hour = to_local(index).hour.to_numpy()
    rng = np.random.default_rng(0)
    daily_temp = rng.normal(8, 4, 22)
    day = (index - index[0]).days.to_numpy()
    temperature = daily_temp[day] + rng.normal(0, 1, len(index))
    slope = np.where(local_hour < 12, -2.0, -6.0)  # true slope by local hour
    frame = pd.DataFrame(
        {b: 200 + slope * temperature + rng.normal(0, 0.5, len(index)) for b in BUILDINGS},
        index=index,
    )
    frame["temperature_c"] = temperature

    matrix = slope_matrix(hourly_temperature_slopes(frame))
    assert matrix.loc[3, "classroom"] == pytest.approx(-2.0, abs=0.2)
    assert matrix.loc[15, "classroom"] == pytest.approx(-6.0, abs=0.2)

    blocks = block_slopes(frame, (("am", 0), ("pm", 12)))
    assert blocks.loc[("residence", "am", 0), "slope_kw_per_c"] == pytest.approx(-2.0, abs=0.2)
    assert blocks.loc[("residence", "pm", 12), "slope_kw_per_c"] == pytest.approx(-6.0, abs=0.2)


def _observation(timestamp: str, kw: float = 100.0) -> str:
    return json.dumps(
        {
            "timestamp": timestamp,
            "published_at": timestamp,
            "quality": "live",
            "scorable": True,
            "weather": {"temperature_c": 5.0},
            "demand_kw": {b: kw for b in BUILDINGS},
        }
    )


def test_load_demand_drops_identical_repeats(tmp_path: Path) -> None:
    path = tmp_path / "observations.jsonl"
    a, b = "2026-11-01T00:00:00Z", "2026-11-01T00:15:00Z"
    path.write_text("\n".join([_observation(a), _observation(b), _observation(b)]))
    with pytest.warns(UserWarning, match="dropped 1 repeated"):
        demand = load_demand(path)
    assert len(demand) == 2


def test_load_demand_rejects_conflicting_repeats(tmp_path: Path) -> None:
    path = tmp_path / "observations.jsonl"
    a = "2026-11-01T00:00:00Z"
    path.write_text("\n".join([_observation(a, 100.0), _observation(a, 200.0)]))
    with pytest.raises(ValueError, match="different values"):
        load_demand(path)
