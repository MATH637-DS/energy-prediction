"""Data coverage, quality and simple demand profiles."""

from __future__ import annotations

import pandas as pd

from energy_prediction.analysis.loaders import BUILDINGS, STEP, to_local


def missing_timestamps(demand: pd.DataFrame) -> pd.DatetimeIndex:
    """15-min grid timestamps with no observation."""
    grid = pd.date_range(demand.index.min(), demand.index.max(), freq=STEP)
    return grid.difference(demand.index)


def coverage(demand: pd.DataFrame) -> pd.DataFrame:
    """Date range, row counts, gaps and quality counts as a metric/value table."""
    quality = demand["quality"].value_counts()
    stale = demand.index[demand["quality"] != "live"]
    metrics = {
        "first timestamp (UTC)": demand.index.min(),
        "last timestamp (UTC)": demand.index.max(),
        "days covered": round(
            (demand.index.max() - demand.index.min()) / pd.Timedelta(days=1), 1
        ),
        "rows": len(demand),
        "missing 15-min timestamps": len(missing_timestamps(demand)),
        **{f"quality = {k}": int(v) for k, v in quality.items()},
        "scorable": int(demand["scorable"].sum()),
        "unscorable": int((~demand["scorable"]).sum()),
        "first non-live timestamp": stale.min() if len(stale) else None,
        "last non-live timestamp": stale.max() if len(stale) else None,
    }
    return pd.DataFrame(
        {"metric": list(metrics), "value": [str(v) for v in metrics.values()]}
    )


def describe(demand: pd.DataFrame) -> pd.DataFrame:
    """Per-building summary statistics (kW), plus observed temperature (°C)."""
    return demand[BUILDINGS + ["temperature_c"]].describe().T


def _local(demand: pd.DataFrame) -> pd.DataFrame:
    local = demand[BUILDINGS + ["temperature_c"]].copy()
    local.index = to_local(local.index)
    return local


def daily_means(demand: pd.DataFrame) -> pd.DataFrame:
    """Mean demand and temperature per local calendar day, with the share of slots observed."""
    local = _local(demand)
    daily = local.resample("D").mean()
    daily["coverage"] = local[BUILDINGS[0]].resample("D").count() / 96
    daily.index = daily.index.date
    daily.index.name = "local_date"
    return daily


def weekday_weekend(demand: pd.DataFrame) -> pd.DataFrame:
    """Mean demand on weekdays vs weekends (local time)."""
    local = _local(demand)
    label = pd.Series(local.index.day_of_week >= 5, index=local.index).map(
        {False: "weekday", True: "weekend"}
    )
    return local[BUILDINGS].groupby(label.values).mean().rename_axis("day_type")


def hourly_profile(demand: pd.DataFrame) -> pd.DataFrame:
    """Mean demand by local hour of day."""
    local = _local(demand)
    return local[BUILDINGS].groupby(local.index.hour).mean().rename_axis("local_hour")
