"""Fit the live forecasting models on all collected data and save them.

uv run train-models [--model ridge]

Fits one model per building and horizon on every usable row from
``features.py`` (see ``modeling.training_rows``) and saves them to
``artifacts/models/<version>/``. ``artifacts/models/current.json`` points at the
newest version; ``submit-forecast`` loads whatever it points at.

Run it by hand after changing the model, or about once a week.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import BaseEstimator

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.config import ARTIFACTS_DIR
from energy_prediction.features import HORIZONS, FeatureBuilder
from energy_prediction.modeling import ACTIVE_MODEL, MODELS, TARGET, training_rows

MODELS_DIR = ARTIFACTS_DIR / "models"
CURRENT_FILE = "current.json"
MODEL_FILE = "models.joblib"
METADATA_FILE = "metadata.json"
MIN_TRAINING_ROWS = 48

Key = tuple[str, int]  # (building, horizon_hours)


def fit_models(
    builder: FeatureBuilder, model_name: str = ACTIVE_MODEL
) -> tuple[dict[Key, BaseEstimator], list[dict[str, Any]]]:
    """Fit ``MODELS[model_name]`` for every building and horizon.

    Returns the fitted models and one summary record per model.
    """
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}; choose from {sorted(MODELS)}")
    origins = builder.origins()
    models: dict[Key, BaseEstimator] = {}
    summary: list[dict[str, Any]] = []
    for building in BUILDINGS:
        for horizon in HORIZONS:
            rows = training_rows(builder.build(building, horizon, origins))
            if len(rows) < MIN_TRAINING_ROWS:
                raise ValueError(
                    f"{building} {horizon}h: only {len(rows)} usable rows "
                    f"(need {MIN_TRAINING_ROWS})"
                )
            model = MODELS[model_name]().fit(rows, rows[TARGET].to_numpy())
            models[(building, horizon)] = model
            summary.append(
                {
                    "building": building,
                    "horizon_hours": horizon,
                    "rows": len(rows),
                    "first_origin": rows["origin"].min().isoformat(),
                    "last_origin": rows["origin"].max().isoformat(),
                    "alpha": _ridge_alpha(model),
                }
            )
    return models, summary


def _ridge_alpha(model: BaseEstimator) -> float | None:
    """The penalty RidgeCV picked, if the model ends in one."""
    last = model.steps[-1][1] if hasattr(model, "steps") else model
    alpha = getattr(last, "alpha_", None)
    return None if alpha is None else float(alpha)


def save_models(
    models: dict[Key, BaseEstimator],
    summary: list[dict[str, Any]],
    model_name: str,
    trained_at: datetime,
    data_through: pd.Timestamp,
    models_dir: Path = MODELS_DIR,
) -> str:
    """Save a version folder and point ``current.json`` at it. Returns the version."""
    version = f"{model_name}-{trained_at:%Y%m%d-%H%M}"
    folder = models_dir / version
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(models, folder / MODEL_FILE)
    metadata = {
        "version": version,
        "model": model_name,
        "trained_at": trained_at.isoformat(),
        "data_through": data_through.isoformat(),
        "models": summary,
    }
    (folder / METADATA_FILE).write_text(json.dumps(metadata, indent=2))

    # Write the pointer atomically so a submission never reads half a file.
    tmp = models_dir / f".{CURRENT_FILE}.tmp"
    tmp.write_text(json.dumps({"version": version}, indent=2))
    os.replace(tmp, models_dir / CURRENT_FILE)
    return version


def load_current(
    models_dir: Path = MODELS_DIR,
) -> tuple[str, dict[Key, BaseEstimator], dict[str, Any]]:
    """Load the models ``current.json`` points at: (version, models, metadata)."""
    pointer = models_dir / CURRENT_FILE
    if not pointer.exists():
        raise FileNotFoundError(f"{pointer} not found; run `train-models` first")
    version = json.loads(pointer.read_text())["version"]
    folder = models_dir / version
    models = joblib.load(folder / MODEL_FILE)
    metadata = json.loads((folder / METADATA_FILE).read_text())
    return version, models, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=ACTIVE_MODEL, choices=sorted(MODELS))
    args = parser.parse_args()

    demand = load_demand()
    loaded = load_forecasts()
    if loaded.skipped:
        print(f"WARNING: skipped {len(loaded.skipped)} malformed forecast entries")
    builder = FeatureBuilder(demand, loaded.table)

    models, summary = fit_models(builder, args.model)
    version = save_models(
        models,
        summary,
        args.model,
        trained_at=datetime.now(UTC),
        data_through=demand.index.max(),
    )

    table = pd.DataFrame(summary)[
        ["building", "horizon_hours", "rows", "last_origin", "alpha"]
    ]
    print(table.to_string(index=False))
    print(f"\nSaved {len(models)} models as {version}")
    print(f"Data through {demand.index.max().isoformat()}")


if __name__ == "__main__":
    main()
