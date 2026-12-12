"""Fit the live forecasting models on all collected data and save them.

uv run train-models [--model ridge]

Saves one model per building and anchor horizon (features.ANCHORS) to artifacts/models/<version>/ and
points artifacts/models/current.json at it; submit-forecast uses that version.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import BaseEstimator

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.config import ARTIFACTS_DIR
from energy_prediction.ridge.features import ANCHORS, build_features, forecast_origins
from energy_prediction.ridge.modeling import ACTIVE_MODEL, MODELS, TARGET, training_rows

MODELS_DIR = ARTIFACTS_DIR / "models"
MIN_TRAINING_ROWS = 48

Key = tuple[str, int]  # (building, horizon_hours)


def fit_models(
    demand: pd.DataFrame, forecasts: pd.DataFrame, model_name: str = ACTIVE_MODEL
) -> tuple[dict[Key, BaseEstimator], list[dict[str, Any]]]:
    """Fit ``MODELS[model_name]`` for every building and anchor horizon
    (``ANCHORS``, which include the submitted 6 h and 24 h).

    Returns the fitted models and a summary record for each.
    """
    if model_name not in MODELS:
        raise ValueError(f"unknown model {model_name!r}; choose from {sorted(MODELS)}")
    origins = forecast_origins(demand)
    models = {}
    summary = []
    for building in BUILDINGS:
        for horizon in ANCHORS:
            table = build_features(demand, forecasts, building, horizon, origins)
            rows = training_rows(table)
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
                    "last_origin": rows["origin"].max().isoformat(),
                    "alpha": ridge_alpha(model),
                }
            )
    return models, summary


def ridge_alpha(model: BaseEstimator) -> float | None:
    """The penalty RidgeCV chose, for models that end in one."""
    last = model.steps[-1][1] if hasattr(model, "steps") else model
    alpha = getattr(last, "alpha_", None)
    return None if alpha is None else float(alpha)


def save_models(
    models: dict[Key, BaseEstimator],
    metadata: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> None:
    """Save ``models`` under ``metadata["version"]`` and make it the current one."""
    folder = models_dir / metadata["version"]
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(models, folder / "models.joblib")
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # Replace the pointer in one step so a submission never reads half a file.
    tmp = models_dir / "current.json.tmp"
    tmp.write_text(json.dumps({"version": metadata["version"]}))
    tmp.replace(models_dir / "current.json")


def load_current(
    models_dir: Path = MODELS_DIR,
) -> tuple[str, dict[Key, BaseEstimator], dict[str, Any]]:
    """The version current.json points at: (version, models, metadata)."""
    pointer = models_dir / "current.json"
    if not pointer.exists():
        raise FileNotFoundError(f"{pointer} not found; run `train-models` first")
    version = json.loads(pointer.read_text())["version"]
    folder = models_dir / version
    models = joblib.load(folder / "models.joblib")
    metadata = json.loads((folder / "metadata.json").read_text())
    return version, models, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=ACTIVE_MODEL, choices=sorted(MODELS))
    args = parser.parse_args()

    demand = load_demand()
    forecasts = load_forecasts()
    if forecasts.skipped:
        print(f"WARNING: skipped {len(forecasts.skipped)} malformed forecast entries")
    models, summary = fit_models(demand, forecasts.table, args.model)

    trained_at = datetime.now(UTC)
    metadata = {
        "version": f"{args.model}-{trained_at:%Y%m%d-%H%M}",
        "model": args.model,
        "trained_at": trained_at.isoformat(),
        "data_through": demand.index.max().isoformat(),
        "models": summary,
    }
    save_models(models, metadata)

    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nSaved {len(models)} models as {metadata['version']}")
    print(f"Data through {metadata['data_through']}")


if __name__ == "__main__":
    main()
