"""Temperature sensitivity of demand and accuracy of the weather forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energy_prediction.analysis.loaders import BUILDINGS
from energy_prediction.analysis.profile import daily_means

DEFAULT_LEADS_HOURS: tuple[float, ...] = (6, 24, 72)


def temperature_correlation(demand: pd.DataFrame) -> pd.Series:
    """Pearson correlation of each building's 15-min demand with observed temperature."""
    return demand[BUILDINGS].corrwith(demand["temperature_c"]).rename("corr_with_temp")


def daily_temperature_response(
    demand: pd.DataFrame, min_coverage: float = 0.9
) -> pd.DataFrame:
    """OLS of daily mean demand on daily mean temperature, per building.

    Days with fewer than ``min_coverage`` of their 15-min slots observed
    (e.g. the partial first and last day) are dropped.
    """
    daily = daily_means(demand)
    daily = daily[daily["coverage"] >= min_coverage]
    x = daily["temperature_c"].to_numpy()
    rows = []
    for b in BUILDINGS:
        y = daily[b].to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        fitted = intercept + slope * x
        r2 = 1 - ((y - fitted) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        rows.append(
            {
                "building": b,
                "slope_kw_per_c": slope,
                "intercept_kw": intercept,
                "r2": r2,
                "n_days": len(y),
            }
        )
    return pd.DataFrame(rows).set_index("building")


def forecast_error(
    forecasts: pd.DataFrame,
    demand: pd.DataFrame,
    leads_hours: tuple[float, ...] = DEFAULT_LEADS_HOURS,
) -> pd.DataFrame:
    """Forecast minus observed temperature at each lead (bias > 0 = forecast too warm).

    A forecast with ``as_of`` = t is scored at valid time t + lead against the
    observation stamped at that time.
    """
    observed = demand["temperature_c"].rename("observed_c")
    rows = []
    for lead in leads_hours:
        at_lead = forecasts[np.isclose(forecasts["lead_hours"], lead)]
        matched = at_lead.join(observed, on="valid_at", how="inner")
        error = matched["temperature_c"] - matched["observed_c"]
        rows.append(
            {
                "lead_hours": lead,
                "n": len(error),
                "bias_c": error.mean(),
                "mae_c": error.abs().mean(),
                "rmse_c": float(np.sqrt((error**2).mean())) if len(error) else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("lead_hours")


def forecast_summary(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Snapshot count, spacing and how far ahead each snapshot reaches."""
    per_snapshot = forecasts.groupby("as_of").agg(
        periods=("valid_at", "size"), max_lead_hours=("lead_hours", "max")
    )
    spacing = per_snapshot.index.to_series().diff().dropna()
    metrics = {
        "snapshots": len(per_snapshot),
        "first as_of": per_snapshot.index.min(),
        "last as_of": per_snapshot.index.max(),
        "most common spacing": spacing.mode().iloc[0] if len(spacing) else None,
        "median periods per snapshot": per_snapshot["periods"].median(),
        "median max lead (h)": per_snapshot["max_lead_hours"].median(),
    }
    return pd.DataFrame(
        {"metric": list(metrics), "value": [str(v) for v in metrics.values()]}
    )
