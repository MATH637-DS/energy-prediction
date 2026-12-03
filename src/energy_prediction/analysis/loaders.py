"""Load the collected observations and weather forecasts into tidy frames."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from energy_prediction.config import DATA_DIR

BUILDINGS = ["classroom", "residence", "laboratory", "recreation", "library"]
LOCAL_TZ = "America/New_York"
STEP = pd.Timedelta(minutes=15)
STEPS_PER_HOUR = 4

OBSERVATIONS_FILE = DATA_DIR / "observations.jsonl"
FORECASTS_FILE = DATA_DIR / "weather_forecasts.jsonl"


def _utc(value: str) -> pd.Timestamp:
    """Parse an ISO timestamp and return it in UTC (naive input is taken as UTC)."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError(f"missing timestamp: {value!r}")
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def to_local(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Convert a UTC index to campus local time (handles the DST change)."""
    return index.tz_convert(LOCAL_TZ)


def load_demand(path: Path | str = OBSERVATIONS_FILE) -> pd.DataFrame:
    """Load observations: one row per 15-min timestamp (UTC index).

    Columns: one per building (kW), ``temperature_c`` (observed), ``quality``,
    ``scorable`` and ``published_at``.
    """
    rows: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as file:
        for lineno, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                obs = json.loads(line)
                rows.append(
                    {
                        "timestamp": obs["timestamp"],
                        "published_at": obs["published_at"],
                        "quality": obs["quality"],
                        "scorable": bool(obs["scorable"]),
                        "temperature_c": obs["weather"]["temperature_c"],
                        **{b: obs["demand_kw"][b] for b in BUILDINGS},
                    }
                )
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"{path}: line {lineno} is malformed: {exc!r}"
                ) from exc

    if not rows:
        raise ValueError(f"No observations found in {path}")

    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["published_at"] = pd.to_datetime(frame["published_at"], utc=True)
    # Collection can append a page twice if it stops between writing rows and
    # saving its cursor. Published readings never change, so identical repeats
    # are dropped; repeats that disagree are still an error.
    repeated = frame["timestamp"].duplicated(keep=False)
    if repeated.any():
        if frame[repeated].duplicated(keep=False).sum() != repeated.sum():
            raise ValueError("Duplicate observation timestamps with different values")
        warnings.warn(
            f"{path}: dropped {frame['timestamp'].duplicated().sum()} repeated readings",
            stacklevel=2,
        )
        frame = frame.drop_duplicates("timestamp", keep="first")
    frame[BUILDINGS + ["temperature_c"]] = frame[BUILDINGS + ["temperature_c"]].astype(
        float
    )
    return frame.set_index("timestamp").sort_index()


def regular_grid(demand: pd.DataFrame) -> pd.DataFrame:
    """Reindex onto the full 15-min grid so row shifts equal time lags (gaps become NaN)."""
    grid = pd.date_range(demand.index.min(), demand.index.max(), freq=STEP)
    return demand.reindex(grid)


@dataclass
class ForecastLoad:
    """Weather forecasts in long form, plus what was skipped while parsing."""

    table: pd.DataFrame
    skipped: list[str] = field(default_factory=list)


def load_forecasts(path: Path | str = FORECASTS_FILE) -> ForecastLoad:
    """Load forecast snapshots as one row per (snapshot, valid hour).

    Columns: ``as_of``, ``received_at``, ``valid_at``, ``lead_hours``,
    ``temperature_c``. Malformed lines or periods are skipped and listed in
    ``skipped`` rather than aborting the load.
    """
    records: list[dict[str, object]] = []
    skipped: list[str] = []
    with Path(path).open(encoding="utf-8") as file:
        for lineno, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                snapshot = json.loads(line)
                as_of = _utc(snapshot["as_of"])
                received_at = _utc(snapshot["received_at"])
                periods = snapshot["periods"]
            except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
                skipped.append(f"line {lineno}: {type(exc).__name__}: {exc}")
                continue
            for i, period in enumerate(periods):
                try:
                    valid_at = _utc(period["valid_at"])
                    temperature = float(period["temperature_c"])
                except (KeyError, ValueError, TypeError) as exc:
                    skipped.append(
                        f"line {lineno} period {i}: {type(exc).__name__}: {exc}"
                    )
                    continue
                records.append(
                    {
                        "as_of": as_of,
                        "received_at": received_at,
                        "valid_at": valid_at,
                        "lead_hours": (valid_at - as_of) / pd.Timedelta(hours=1),
                        "temperature_c": temperature,
                    }
                )

    columns = ["as_of", "received_at", "valid_at", "lead_hours", "temperature_c"]
    return ForecastLoad(table=pd.DataFrame(records, columns=columns), skipped=skipped)
