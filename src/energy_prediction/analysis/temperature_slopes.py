"""How strongly demand responds to temperature at each hour of the day.

Each building's demand is first averaged to one value per (local day, local hour),
so the four 15-min readings in an hour count once and the standard errors are
not inflated by near-duplicate rows. Then, for each local hour, demand is
regressed on temperature across days:

    pooled:         demand ~ 1 + weekend + temperature   (weekday/weekend share a slope)
    by day type:    demand ~ 1 + temperature             (separately for weekday, weekend)

The pooled slopes say where time-of-day blocks should break; the by-day-type
slopes say whether weekends need their own slopes. Temperature is the observed
value (whole °C), so this is a description of the data, not of forecast skill.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from energy_prediction.analysis.loaders import BUILDINGS, to_local

MIN_READINGS_PER_HOUR = 3


def hourly_cells(demand: pd.DataFrame) -> pd.DataFrame:
    """One row per (local date, local hour): mean demand per building and mean temperature."""
    local = to_local(demand.index)
    frame = demand[BUILDINGS + ["temperature_c"]].copy()
    frame["date"] = local.date
    frame["hour"] = local.hour
    grouped = frame.groupby(["date", "hour"])
    cells = grouped.mean()
    cells["n_readings"] = grouped.size()
    cells = cells[cells["n_readings"] >= MIN_READINGS_PER_HOUR].reset_index()
    weekday = pd.to_datetime(cells["date"]).dt.day_of_week
    cells["day_type"] = np.where(weekday >= 5, "weekend", "weekday")
    return cells


def _ols_slope(
    y: np.ndarray, temperature: np.ndarray, extra: np.ndarray | None
) -> dict[str, float]:
    """Slope on temperature with its standard error, 95% CI and R²."""
    columns = [np.ones_like(temperature), temperature]
    if extra is not None and extra.std() > 0:
        columns.append(extra)
    design = np.column_stack(columns)
    n, k = design.shape
    if n <= k or temperature.std() == 0:
        return {
            "slope_kw_per_c": np.nan,
            "se": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "r2": np.nan,
            "n_days": n,
        }
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    sigma2 = resid @ resid / (n - k)
    se = float(np.sqrt(sigma2 * np.linalg.inv(design.T @ design)[1, 1]))
    half = stats.t.ppf(0.975, n - k) * se
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return {
        "slope_kw_per_c": beta[1],
        "se": se,
        "ci_low": beta[1] - half,
        "ci_high": beta[1] + half,
        "r2": r2,
        "n_days": n,
    }


def hourly_temperature_slopes(demand: pd.DataFrame) -> pd.DataFrame:
    """Long table: building x day_type ('all', 'weekday', 'weekend') x local hour.

    'all' is the pooled fit with a weekend intercept shift.
    """
    cells = hourly_cells(demand)
    rows = []
    for b in BUILDINGS:
        for hour, at_hour in cells.groupby("hour"):
            weekend = (at_hour["day_type"] == "weekend").to_numpy(dtype=float)
            groups = {
                "all": (at_hour, weekend),
                "weekday": (at_hour[weekend == 0], None),
                "weekend": (at_hour[weekend == 1], None),
            }
            for label, (part, extra) in groups.items():
                fit = _ols_slope(
                    part[b].to_numpy(), part["temperature_c"].to_numpy(), extra
                )
                rows.append(
                    {"building": b, "day_type": label, "hour_local": hour, **fit}
                )
    return pd.DataFrame(rows).set_index(["building", "day_type", "hour_local"])


def slope_matrix(slopes: pd.DataFrame, day_type: str = "all") -> pd.DataFrame:
    """Local hour x building table of slopes (kW per °C) for one day type."""
    return slopes.xs(day_type, level="day_type")["slope_kw_per_c"].unstack("building")[
        BUILDINGS
    ]


Blocks = tuple[tuple[str, int], ...]


def block_slopes(demand: pd.DataFrame, blocks: Blocks | dict[str, Blocks]) -> pd.DataFrame:
    """Pooled slope per time-of-day block: demand ~ hour fixed effects + weekend + temperature.

    Hour fixed effects keep the schedule out of the slope, as in the model.
    ``blocks`` uses the (name, first hour) format of ``ridge.features.BUILDING_BLOCKS``,
    either one set for all buildings or a dict per building. A repeated name
    (e.g. night before and after the day) is one block with one slope; the
    result has a row per contiguous segment so it can be drawn.
    """
    cells = hourly_cells(demand)
    rows = []
    for b in BUILDINGS:
        spec = blocks[b] if isinstance(blocks, dict) else blocks
        starts = np.array([s for _, s in spec])
        names = np.array([n for n, _ in spec])
        label = names[np.searchsorted(starts, cells["hour"], side="right") - 1]
        slope = {}
        for name in dict.fromkeys(names):
            part = cells[label == name]
            hours = pd.get_dummies(part["hour"], drop_first=True, dtype=float).to_numpy()
            weekend = (part["day_type"] == "weekend").to_numpy(dtype=float)[:, None]
            extra = np.column_stack([hours, weekend]) if hours.size else weekend
            design = np.column_stack([np.ones(len(part)), part["temperature_c"], extra])
            beta, *_ = np.linalg.lstsq(design, part[b].to_numpy(), rcond=None)
            slope[name] = beta[1]
        for i, (name, first) in enumerate(spec):
            last = spec[i + 1][1] - 1 if i + 1 < len(spec) else 23
            rows.append(
                {
                    "building": b,
                    "block": name,
                    "first_hour": first,
                    "last_hour": last,
                    "slope_kw_per_c": slope[name],
                }
            )
    return pd.DataFrame(rows).set_index(["building", "block", "first_hour"])
