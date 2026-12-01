"""How much is left after a schedule profile plus a linear temperature term."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_prediction.analysis.loaders import BUILDINGS, to_local
from energy_prediction.analysis.seasonality import autocorrelations

RESIDUAL_LAGS_HOURS: tuple[float, ...] = (0.25, 1, 6, 24)


def day_type(index: pd.DatetimeIndex) -> np.ndarray:
    """'weekday' / 'weekend' using local calendar days."""
    return np.where(to_local(index).day_of_week >= 5, "weekend", "weekday")


def profile_temperature_fit(demand: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit ``demand ~ 1 + temperature + profile[day type, local hour]`` per building.

    The profile is the in-sample mean for each (day type, local hour) slot, so
    the fit is optimistic. It is a diagnostic of structure, not a forecast.
    Returns (summary per building, residuals on the original index).
    """
    local_hour = to_local(demand.index).hour
    slot = pd.Series(
        [f"{d}-{h:02d}" for d, h in zip(day_type(demand.index), local_hour)],
        index=demand.index,
    )
    temperature = demand["temperature_c"].to_numpy()

    residuals = pd.DataFrame(index=demand.index)
    rows = []
    for b in BUILDINGS:
        y = demand[b].to_numpy()
        profile = demand[b].groupby(slot).transform("mean").to_numpy()
        design = np.column_stack([np.ones_like(temperature), temperature, profile])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        residuals[b] = y - design @ beta
        rows.append(
            {
                "building": b,
                "temp_coef_kw_per_c": beta[1],
                "profile_coef": beta[2],
                "resid_mae_kw": np.abs(residuals[b]).mean(),
                "resid_sd_kw": residuals[b].std(),
                "mean_abs_15min_step_kw": demand[b].diff().abs().mean(),
            }
        )

    summary = pd.DataFrame(rows).set_index("building")
    acf = autocorrelations(residuals, RESIDUAL_LAGS_HOURS)
    acf.columns = [f"resid_acf_{c.removeprefix('lag_')}" for c in acf.columns]
    return summary.join(acf), residuals
