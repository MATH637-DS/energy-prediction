"""As-of-correct feature table for the 6 h and 24 h demand forecasts.

One row per forecast origin (a whole UTC hour) for one building and horizon.
Every input must be available at ``cutoff = origin - cutoff_before_origin``:
demand readings by ``published_at`` and weather forecasts by ``received_at``.

Columns
-------
origin, cutoff, target_time, horizon, building
hour_local            target hour in America/New_York
day_type              "weekday" / "weekend" (holidays count as weekend)
block                 per-building time-of-day block of the target hour
temp_fc               forecast temperature at the target, latest snapshot by the cutoff
temp_fc_mean_{w}h     mean forecast over the w hours before the target (same snapshot)
temp_long_{w}h        optional longer temperature memory (see ``FeatureConfig``)
demand_day_lag        target - 24 h if published by the cutoff, else the latest published reading
demand_day_lag_age_min  minutes between target - 24 h and the reading actually used
demand_week_lag       target - 168 h
demand_mean_24h       mean demand over (cutoff - 24 h, cutoff]
target_kw, target_scorable  observed target (NaN / False when not yet observed)

Missing inputs stay NaN; dropping or imputing is the model's decision.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from energy_prediction.analysis.loaders import BUILDINGS, STEP, to_local

HORIZONS: tuple[int, ...] = (6, 24)
LONG_TEMP_SOURCES: tuple[str, ...] = ("observed", "old_forecast")
DAY = pd.Timedelta(hours=24)
WEEK = pd.Timedelta(hours=168)
DEFAULT_BLOCKS: tuple[tuple[str, int], ...] = (
    ("night", 0),
    ("morning", 6),
    ("midday", 11),
    ("evening", 17),
)
# Per-building blocks from the hourly temperature-slope EDA
# (report/eda/figures/08_temperature_slope_by_hour.png, data through 2026-12-01).
# A name may repeat so a block can wrap past midnight.
BUILDING_BLOCKS: dict[str, tuple[tuple[str, int], ...]] = {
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
# Empty on purpose: the simulated demand shows no dip on Thanksgiving 2026
# (all buildings ran at weekday levels on Nov 26-27). Add dates here only if a
# future holiday is visible in the data.
DEFAULT_HOLIDAYS: frozenset[date] = frozenset()


@dataclass(frozen=True)
class BuildingConfig:
    """Per-building settings.

    ``blocks`` are (name, first local hour) pairs in increasing hour order,
    starting at hour 0.
    """

    blocks: tuple[tuple[str, int], ...] = DEFAULT_BLOCKS
    temp_window_hours: int = 2

    def __post_init__(self) -> None:
        starts = [start for _, start in self.blocks]
        if not starts or starts[0] != 0 or starts != sorted(set(starts)):
            raise ValueError(f"blocks must start at hour 0 and increase: {self.blocks}")
        if self.temp_window_hours < 1:
            raise ValueError("temp_window_hours must be at least 1")

    def block_of(self, hours: np.ndarray) -> np.ndarray:
        """Block name for each local hour."""
        starts = np.array([start for _, start in self.blocks])
        names = np.array([name for name, _ in self.blocks])
        return names[np.searchsorted(starts, hours, side="right") - 1]


@dataclass(frozen=True)
class FeatureConfig:
    """Settings shared by all buildings."""

    buildings: dict[str, BuildingConfig] = field(
        default_factory=lambda: {
            b: BuildingConfig(blocks=BUILDING_BLOCKS.get(b, DEFAULT_BLOCKS))
            for b in BUILDINGS
        }
    )
    holidays: frozenset[date] = DEFAULT_HOLIDAYS
    cutoff_before_origin: pd.Timedelta = pd.Timedelta(minutes=10)
    min_mean_coverage: float = 0.75
    # Optional long temperature memory: mean over the ``long_temp_hours`` hours
    # before the target, as column ``temp_long_{w}h``. Sources:
    #   "observed"      measured temperature for hours published by the cutoff,
    #                   the latest forecast for the rest
    #   "old_forecast"  one forecast snapshot collected by the window start (or
    #                   the cutoff, if earlier), so the whole window is forecast
    long_temp_hours: int | None = None
    long_temp_source: str = "observed"

    def __post_init__(self) -> None:
        if self.long_temp_hours is not None and self.long_temp_hours < 1:
            raise ValueError("long_temp_hours must be at least 1")
        if self.long_temp_source not in LONG_TEMP_SOURCES:
            raise ValueError(f"long_temp_source must be one of {LONG_TEMP_SOURCES}")


class FeatureBuilder:
    """Builds feature rows from collected demand and forecast data."""

    def __init__(
        self,
        demand: pd.DataFrame,
        forecasts: pd.DataFrame,
        config: FeatureConfig | None = None,
    ) -> None:
        self.config = config or FeatureConfig()
        self._demand = demand.sort_index()
        # A snapshot is identified by when it was collected; repeated as_of rows
        # of the same collection are duplicates.
        fc = forecasts.drop_duplicates(["received_at", "valid_at"])
        self._forecast_temp = fc.set_index(["received_at", "valid_at"])[
            "temperature_c"
        ].sort_index()
        self._snapshots = pd.DatetimeIndex(fc["received_at"].unique()).sort_values()
        self._by_published = self._demand.reset_index(names="timestamp").sort_values(
            "published_at"
        )

    # ---- public API -------------------------------------------------------

    def origins(
        self, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
    ) -> pd.DatetimeIndex:
        """Whole-hour origins from the first to the last reading (inclusive)."""
        start = start or self._demand.index.min().ceil("h")
        end = end or self._demand.index.max().floor("h")
        return pd.date_range(start, end, freq="h")

    def build(
        self, building: str, horizon: int, origins: pd.DatetimeIndex
    ) -> pd.DataFrame:
        """Feature rows for ``building`` at ``horizon`` hours, one per origin."""
        if building not in self.config.buildings:
            raise ValueError(f"unknown building: {building}")
        if horizon not in HORIZONS:
            raise ValueError(f"horizon must be one of {HORIZONS}")
        bconf = self.config.buildings[building]

        origins = pd.DatetimeIndex(origins)
        cutoff = origins - self.config.cutoff_before_origin
        target = origins + pd.Timedelta(hours=horizon)
        local = to_local(target)
        hours = local.hour.to_numpy()

        out = pd.DataFrame(
            {
                "origin": origins,
                "cutoff": cutoff,
                "target_time": target,
                "horizon": horizon,
                "building": building,
                "hour_local": hours,
                "day_type": self._day_type(local),
                "block": bconf.block_of(hours),
            }
        )

        snapshot = self._latest_snapshot(cutoff)
        out["temp_fc"] = self._forecast_at(snapshot, target)
        w = bconf.temp_window_hours
        window = np.column_stack(
            [
                self._forecast_at(snapshot, target - pd.Timedelta(hours=k))
                for k in range(1, w + 1)
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows -> NaN
            out[f"temp_fc_mean_{w}h"] = np.nanmean(window, axis=1)
        if self.config.long_temp_hours is not None:
            out[f"temp_long_{self.config.long_temp_hours}h"] = self._long_temperature(
                target, cutoff, snapshot
            )

        day_value, day_age = self._day_lag(building, target, cutoff)
        out["demand_day_lag"] = day_value
        out["demand_day_lag_age_min"] = day_age
        out["demand_week_lag"] = self._exact(building, target - WEEK, cutoff)
        out["demand_mean_24h"] = self._trailing_mean(building, cutoff)

        out["target_kw"] = self._demand[building].reindex(target).to_numpy()
        out["target_scorable"] = (
            self._demand["scorable"]
            .reindex(target)
            .fillna(False)
            .astype(bool)
            .to_numpy()
        )
        return out

    def build_live(
        self, building: str, horizon: int, origin: pd.Timestamp
    ) -> pd.DataFrame:
        """A single row for a live submission, without target columns."""
        row = self.build(building, horizon, pd.DatetimeIndex([origin]))
        return row.drop(columns=["target_kw", "target_scorable"])

    # ---- helpers ----------------------------------------------------------

    def _day_type(self, local: pd.DatetimeIndex) -> np.ndarray:
        holiday = np.array([d in self.config.holidays for d in local.date], dtype=bool)
        weekend = (local.day_of_week >= 5) | holiday
        return np.where(weekend, "weekend", "weekday")

    def _latest_snapshot(self, cutoff: pd.DatetimeIndex) -> pd.DatetimeIndex:
        """received_at of the newest forecast collected by each cutoff (NaT if none)."""
        pos = self._snapshots.searchsorted(cutoff, side="right") - 1
        picked = (
            self._snapshots[np.clip(pos, 0, None)] if len(self._snapshots) else cutoff
        )
        return pd.DatetimeIndex(np.where(pos >= 0, picked, pd.NaT), tz="UTC")

    def _forecast_at(
        self, snapshot: pd.DatetimeIndex, valid_at: pd.DatetimeIndex
    ) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([snapshot, valid_at])
        return self._forecast_temp.reindex(keys).to_numpy(dtype=float)

    def _long_temperature(
        self,
        target: pd.DatetimeIndex,
        cutoff: pd.DatetimeIndex,
        snapshot: pd.DatetimeIndex,
    ) -> np.ndarray:
        """Mean temperature over the ``long_temp_hours`` hours before each target.

        NaN where fewer than ``min_mean_coverage`` of the hours have a value.
        """
        w = self.config.long_temp_hours
        assert w is not None
        times = [target - pd.Timedelta(hours=k) for k in range(1, w + 1)]
        if self.config.long_temp_source == "old_forecast":
            start = target - pd.Timedelta(hours=w)
            old_snapshot = self._latest_snapshot(cutoff.where(cutoff <= start, start))
            columns = [self._forecast_at(old_snapshot, t) for t in times]
        else:
            temp = self._demand["temperature_c"]
            published = self._demand["published_at"]
            columns = []
            for t in times:
                observed = temp.reindex(t).to_numpy(dtype=float)
                pub = published.reindex(t)
                known = pub.notna().to_numpy() & (pub.to_numpy() <= cutoff.to_numpy())
                use = known & ~np.isnan(observed)
                columns.append(np.where(use, observed, self._forecast_at(snapshot, t)))
        window = np.column_stack(columns)
        enough = np.isfinite(window).mean(axis=1) >= self.config.min_mean_coverage
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.where(enough, np.nanmean(window, axis=1), np.nan)

    def _exact(
        self, building: str, times: pd.DatetimeIndex, cutoff: pd.DatetimeIndex
    ) -> np.ndarray:
        """Demand at exactly ``times``, or NaN if missing or published after the cutoff."""
        values = self._demand[building].reindex(times).to_numpy(dtype=float)
        published = self._demand["published_at"].reindex(times)
        ok = (published.to_numpy() <= cutoff.to_numpy()) & published.notna().to_numpy()
        return np.where(ok, values, np.nan)

    def _day_lag(
        self, building: str, target: pd.DatetimeIndex, cutoff: pd.DatetimeIndex
    ) -> tuple[np.ndarray, np.ndarray]:
        """Same time yesterday if already past at the cutoff, else the latest published reading."""
        wanted = target - DAY
        exact = self._exact(building, wanted, cutoff)

        latest = pd.merge_asof(
            pd.DataFrame({"cutoff": cutoff}),
            self._by_published[["published_at", "timestamp", building]],
            left_on="cutoff",
            right_on="published_at",
            direction="backward",
        )
        use_exact = np.asarray(wanted <= cutoff)
        value = np.where(use_exact, exact, latest[building].to_numpy(dtype=float))
        used_at = pd.DatetimeIndex(
            np.where(use_exact, wanted, latest["timestamp"]), tz="UTC"
        )
        age = (wanted - used_at) / pd.Timedelta(minutes=1)
        return value, np.where(np.isnan(value), np.nan, age.to_numpy(dtype=float))

    def _trailing_mean(self, building: str, cutoff: pd.DatetimeIndex) -> np.ndarray:
        """Mean over (cutoff - 24 h, cutoff], published by the cutoff, if coverage is enough."""
        expected = DAY / STEP
        series = self._demand[building]
        published = self._demand["published_at"]
        result = np.full(len(cutoff), np.nan)
        for i, c in enumerate(cutoff):
            lo = self._demand.index.searchsorted(c - DAY, side="right")
            hi = self._demand.index.searchsorted(c, side="right")
            window = series.iloc[lo:hi][published.iloc[lo:hi] <= c]
            if len(window) >= self.config.min_mean_coverage * expected:
                result[i] = window.mean()
        return result
