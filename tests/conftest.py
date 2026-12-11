"""Shared synthetic data for the training and submission tests."""

from collections.abc import Callable

import pandas as pd
import pytest

from energy_prediction.analysis.loaders import BUILDINGS

START = pd.Timestamp("2026-10-27T00:00:00Z")


def make_data(days: int = 14) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(demand, forecasts) with a daily shape plus a temperature effect.

    Demand is in the shape ``load_demand`` returns; forecasts in the shape of
    ``load_forecasts().table``, with one snapshot per hour.
    """
    index = pd.date_range(START, periods=96 * days, freq="15min", tz="UTC")
    hours = index.hour + index.minute / 60
    temp = 10 + 5 * ((hours - 12) / 12)
    base = 200 + 30 * ((hours > 8) & (hours < 18)) - 2 * temp
    demand = pd.DataFrame({b: base + i for i, b in enumerate(BUILDINGS)}, index=index)
    demand["published_at"] = index + pd.Timedelta(seconds=30)
    demand["scorable"] = True
    demand["quality"] = "live"
    demand["temperature_c"] = temp

    rows = []
    for received in pd.date_range(START, index[-1], freq="h"):
        for h in range(0, 30):
            valid = received + pd.Timedelta(hours=h)
            rows.append(
                {
                    "as_of": received,
                    "received_at": received,
                    "valid_at": valid,
                    "lead_hours": float(h),
                    "temperature_c": 10 + 5 * ((valid.hour - 12) / 12),
                }
            )
    return demand, pd.DataFrame(rows)


@pytest.fixture
def make_inputs() -> Callable[..., tuple[pd.DataFrame, pd.DataFrame]]:
    """``make_inputs(days)`` -> (demand, forecasts) for the feature functions."""
    return make_data


@pytest.fixture
def synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return make_data()
