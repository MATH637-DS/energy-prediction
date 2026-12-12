"""Feature table for demand forecasts 1 h to 168 h ahead.

One row per forecast origin (a whole UTC hour) for one building and horizon.
Submissions use 6 h and 24 h; the dashboard curve uses models fitted at ANCHORS.
Every input must already be available at the cutoff (10 min before the origin):
demand readings count by ``published_at``, weather forecasts by ``received_at``.

Columns
-------
origin, cutoff, target_time, horizon, building
hour_local          target hour in America/New_York
day_type            "weekday" or "weekend"
block               per-building time-of-day block of the target hour
temp_fc             forecast temperature at the target (latest snapshot by the cutoff);
                    past the snapshot's range (~153 h), its forecast 24 h earlier
temp_fc_mean_2h     mean forecast over the 2 h before the target (same snapshot and fallback)
demand_day_lag      demand 24 h before the target if published by the cutoff,
                    else the latest published reading
demand_week_lag     demand 168 h before the target; 336 h when that is after the cutoff (h = 168)
demand_mean_24h     mean demand over the 24 h before the cutoff
target_kw, target_scorable  the observed target (NaN / False if not observed yet)

Missing inputs stay NaN; the model decides what to drop.
"""

from bisect import bisect_right

import numpy as np
import pandas as pd

from energy_prediction.analysis.loaders import STEP, to_local

HORIZONS = (6, 24)  # the horizons the API scores
# Horizons fitted for the 1 h - 1 week dashboard curve.
ANCHORS = (1, 6, 12, 18, 24, 48, 72, 96, 120, 144, 168)
MAX_HORIZON = 168
CUTOFF_BEFORE_ORIGIN = pd.Timedelta(minutes=10)
TEMP_WINDOW_HOURS = 2
MIN_COVERAGE = 0.75  # share of readings the 24 h mean needs
DAY = pd.Timedelta(hours=24)
WEEK = pd.Timedelta(hours=168)

# Time-of-day blocks as (name, first local hour). From the hourly
# temperature-slope EDA (report/eda/figures/08_temperature_slope_by_hour.png,
# data through 2026-12-01). A name may repeat so a block can wrap past midnight.
DEFAULT_BLOCKS = (("night", 0), ("morning", 6), ("midday", 11), ("evening", 17))
BUILDING_BLOCKS = {
    "classroom": (("night", 0), ("warmup", 8), ("day", 10), ("night", 18)),
    "residence": (("night", 0), ("morning", 6), ("midday", 10), ("evening", 17)),
    "laboratory": (("all", 0),),
    "recreation": (("night", 0), ("morning", 6), ("midday", 10), ("evening", 15)),
    "library": (
        ("night", 0),
        ("warmup", 8),
        ("day", 10),
        ("evening", 18),
        ("night", 22),
    ),
}


def forecast_origins(demand):
    """Every whole UTC hour from the first to the last demand reading."""
    return pd.date_range(
        demand.index.min().ceil("h"), demand.index.max().floor("h"), freq="h"
    )


def build_features(demand, forecasts, building, horizon, origins=None, blocks=None):
    """The feature table for one building and horizon, one row per origin."""
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be between 1 and {MAX_HORIZON} hours")
    if origins is None:
        origins = forecast_origins(demand)
    if blocks is None:
        blocks = BUILDING_BLOCKS.get(building, DEFAULT_BLOCKS)

    demand = demand.sort_index()
    origins = pd.DatetimeIndex(origins)
    cutoff = origins - CUTOFF_BEFORE_ORIGIN
    target = origins + pd.Timedelta(hours=horizon)
    local = to_local(target)

    table = pd.DataFrame(
        {
            "origin": origins,
            "cutoff": cutoff,
            "target_time": target,
            "horizon": horizon,
            "building": building,
            "hour_local": local.hour,
            "day_type": ["weekend" if d >= 5 else "weekday" for d in local.day_of_week],
            "block": block_of(local.hour, blocks),
        }
    )

    # Weather: everything comes from the newest snapshot received by the cutoff.
    temps = forecast_series(forecasts)
    snapshot = latest_snapshot(temps, cutoff)
    table["temp_fc"] = forecast_or_day_before(temps, snapshot, target)
    window = pd.DataFrame(
        {
            k: forecast_or_day_before(temps, snapshot, target - pd.Timedelta(hours=k))
            for k in range(1, TEMP_WINDOW_HOURS + 1)
        }
    )
    table[f"temp_fc_mean_{TEMP_WINDOW_HOURS}h"] = window.mean(axis=1).to_numpy()

    # Demand
    table["demand_day_lag"] = day_lag(demand, building, target, cutoff)
    week = published_value(demand, building, target - WEEK, cutoff)
    two_weeks = published_value(demand, building, target - 2 * WEEK, cutoff)
    # Only at h = 168 is the week-ago reading still in the future at the cutoff.
    table["demand_week_lag"] = np.where(target - WEEK > cutoff, two_weeks, week)
    table["demand_mean_24h"] = trailing_mean(demand, building, cutoff)

    # Target
    table["target_kw"] = demand[building].reindex(target).to_numpy()
    scorable = demand["scorable"].reindex(target).fillna(False).astype(bool)
    table["target_scorable"] = scorable.to_numpy()
    return table


def live_features(demand, forecasts, building, horizon, origin):
    """A single row for a live submission, without the target columns."""
    row = build_features(demand, forecasts, building, horizon, [origin])
    return row.drop(columns=["target_kw", "target_scorable"])


# ---- helpers ---------------------------------------------------------------


def block_of(hours, blocks):
    """Block name for each local hour. ``blocks`` must start at 0 and increase."""
    starts = [start for _, start in blocks]
    names = [name for name, _ in blocks]
    if not starts or starts[0] != 0 or starts != sorted(set(starts)):
        raise ValueError(f"blocks must start at hour 0 and increase: {blocks}")
    return [names[bisect_right(starts, h) - 1] for h in hours]


def forecast_series(forecasts):
    """Forecast temperature indexed by (received_at, valid_at).

    One collection can hold several as_of rows for the same hour; keep one.
    """
    return (
        forecasts.drop_duplicates(["received_at", "valid_at"])
        .set_index(["received_at", "valid_at"])["temperature_c"]
        .sort_index()
    )


def latest_snapshot(temps, cutoff):
    """received_at of the newest snapshot collected by each cutoff (NaT if none)."""
    snapshots = temps.index.get_level_values("received_at").unique().sort_values()
    positions = snapshots.searchsorted(cutoff, side="right") - 1
    return pd.DatetimeIndex(
        [snapshots[p] if p >= 0 else pd.NaT for p in positions], tz="UTC"
    )


def forecast_at(temps, snapshot, valid_at):
    """Temperature that each snapshot forecast for each valid_at (NaN if missing)."""
    keys = pd.MultiIndex.from_arrays([snapshot, valid_at])
    return temps.reindex(keys).to_numpy(dtype=float)


def forecast_or_day_before(temps, snapshot, valid_at):
    """Forecast at valid_at; where the snapshot has none (past its ~153 h range),
    the same snapshot's forecast 24 h earlier."""
    value = forecast_at(temps, snapshot, valid_at)
    earlier = forecast_at(temps, snapshot, valid_at - DAY)
    return np.where(np.isnan(value), earlier, value)


def published_value(demand, building, times, cutoff):
    """Demand at exactly ``times``; NaN if missing or published after the cutoff."""
    rows = demand.reindex(times)
    published = rows["published_at"] <= cutoff  # NaT counts as not published
    return rows[building].where(published).to_numpy(dtype=float)


def day_lag(demand, building, target, cutoff):
    """Demand 24 h before the target, or the latest published reading if that
    time is still after the cutoff (horizons of 24 h and more).
    """
    yesterday = target - DAY
    exact = published_value(demand, building, yesterday, cutoff)

    by_published = (
        demand[[building, "published_at"]]
        .rename_axis("timestamp")
        .reset_index()
        .sort_values("published_at")
    )
    latest = pd.merge_asof(
        pd.DataFrame({"cutoff": cutoff}),
        by_published,
        left_on="cutoff",
        right_on="published_at",
    )

    use_exact = yesterday <= cutoff
    return pd.Series(exact).where(use_exact, latest[building]).to_numpy()


def trailing_mean(demand, building, cutoff):
    """Mean demand over (cutoff - 24 h, cutoff], using only readings published by
    the cutoff. NaN when fewer than MIN_COVERAGE of the readings are there.
    """
    needed = MIN_COVERAGE * (DAY / STEP)
    means = []
    for c in cutoff:
        window = demand[(demand.index > c - DAY) & (demand.index <= c)]
        window = window[window["published_at"] <= c]
        means.append(window[building].mean() if len(window) >= needed else float("nan"))
    return means
