"""Write the 1 h - 1 week forecast curve for every building, for the dashboard.

uv run forecast-curve

Uses the models ``train-models`` saved (one per building and anchor horizon,
features.ANCHORS) and blends neighbouring anchors for the hours in between
(modeling.forecast_curve). Writes data/curves/latest.json (git-ignored):

  {"origin", "generated_at", "model_version",
   "forecasts": [{"building", "horizon_hours", "target_time", "demand_kw"}, ...]}

demand_kw is null where an input was missing. Never touches submissions.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.config import DATA_DIR
from energy_prediction.ridge.features import ANCHORS
from energy_prediction.ridge.modeling import forecast_curve
from energy_prediction.submission.submit import iso, write_json
from energy_prediction.training import load_current

CURVE_FILE = DATA_DIR / "curves" / "latest.json"


def anchor_models(models: dict[tuple[str, int], Any], building: str) -> dict[int, Any]:
    """{horizon: model} for one building; raises if a version predates the anchors."""
    found = {h: m for (b, h), m in models.items() if b == building}
    missing = sorted(set(ANCHORS) - set(found))
    if missing:
        raise ValueError(
            f"{building}: no model for horizons {missing}; rerun `train-models`"
        )
    return found


def build_curve(
    models: dict[tuple[str, int], Any],
    version: str,
    demand: pd.DataFrame,
    forecasts: pd.DataFrame,
    origin: pd.Timestamp,
) -> dict[str, Any]:
    """The JSON-ready curve for every building from one origin."""
    # Each of the 840 feature rows re-sorts its inputs, so keep only what the
    # features can use: 15 days of demand (two-week lag + 24 h mean) and the
    # snapshots from the last 2 days (only the newest by the cutoff is used).
    demand = demand[demand.index >= origin - pd.Timedelta(days=15)]
    forecasts = forecasts[forecasts["received_at"] >= origin - pd.Timedelta(days=2)]
    rows = []
    for building in BUILDINGS:
        curve = forecast_curve(
            anchor_models(models, building), demand, forecasts, building, origin
        )
        for r in curve.itertuples():
            kw = float(r.prediction_kw)
            rows.append(
                {
                    "building": building,
                    "horizon_hours": int(r.horizon),
                    "target_time": iso(r.target_time),
                    "demand_kw": round(kw, 2) if math.isfinite(kw) else None,
                }
            )
    return {
        "origin": iso(origin),
        "generated_at": iso(datetime.now(UTC)),
        "model_version": version,
        "forecasts": rows,
    }


def main(path: Path = CURVE_FILE) -> None:
    version, models, _ = load_current()
    origin = pd.Timestamp.now(tz="UTC").floor("h")
    curve = build_curve(models, version, load_demand(), load_forecasts().table, origin)
    write_json(path, curve)
    missing = sum(f["demand_kw"] is None for f in curve["forecasts"])
    print(
        f"Wrote {len(curve['forecasts'])} forecasts from {curve['origin']} "
        f"({version}, {missing} missing) to {path}"
    )


if __name__ == "__main__":
    main()
