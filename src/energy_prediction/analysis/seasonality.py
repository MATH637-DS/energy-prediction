"""Autocorrelation at forecast-relevant lags and the daylight-saving check."""

from __future__ import annotations

import pandas as pd

from energy_prediction.analysis.loaders import (
    BUILDINGS,
    STEPS_PER_HOUR,
    regular_grid,
    to_local,
)

DEFAULT_LAGS_HOURS: tuple[float, ...] = (6, 24, 168)
# 2026-11-01 02:00 EDT -> 01:00 EST
DST_END_UTC = pd.Timestamp("2026-11-01T06:00:00Z")


def steps(hours: float) -> int:
    """Number of 15-min steps in ``hours``."""
    n = hours * STEPS_PER_HOUR
    if n != int(n):
        raise ValueError(f"{hours} h is not a whole number of 15-min steps")
    return int(n)


def autocorrelations(
    frame: pd.DataFrame,
    lags_hours: tuple[float, ...] = DEFAULT_LAGS_HOURS,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Lag autocorrelation per column, computed on the regular 15-min grid.

    Rows are columns of ``frame`` (buildings by default); columns are lags.
    """
    columns = columns or BUILDINGS
    grid = regular_grid(frame[columns])
    result = {
        f"lag_{h:g}h": {c: grid[c].autocorr(steps(h)) for c in columns}
        for h in lags_hours
    }
    return pd.DataFrame(result).rename_axis("series")


def ramp_hours(
    demand: pd.DataFrame,
    boundary: pd.Timestamp = DST_END_UTC,
    buildings: tuple[str, ...] = ("classroom", "library", "residence"),
) -> pd.DataFrame:
    """UTC hour of the steepest rise in the weekday mean profile, before vs after ``boundary``.

    If buildings follow local time, the ramp moves one UTC hour later when DST ends.
    """
    local_dow = to_local(demand.index).day_of_week
    weekday = demand[local_dow < 5]
    periods = {
        "before DST end": weekday[weekday.index < boundary],
        "after DST end": weekday[weekday.index >= boundary],
    }
    rows = []
    for label, part in periods.items():
        profile = part[list(buildings)].groupby(part.index.hour).mean()
        rise = profile.diff()
        rows.append(
            {
                "period": label,
                **{f"{b}_ramp_utc_hour": int(rise[b].idxmax()) for b in buildings},
            }
        )
    return pd.DataFrame(rows).set_index("period")
