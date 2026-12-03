from datetime import UTC, datetime

import pandas as pd
import pytest

from energy_prediction.analysis.loaders import BUILDINGS
from energy_prediction.features import HORIZONS
from energy_prediction.training import fit_models, load_current, save_models

def test_fit_models_covers_every_building_and_horizon(make_builder) -> None:
    models, summary = fit_models(make_builder())
    assert set(models) == {(b, h) for b in BUILDINGS for h in HORIZONS}
    assert all(s["rows"] >= 48 for s in summary)
    assert all(s["alpha"] is not None for s in summary)


def test_fit_models_rejects_unknown_model(make_builder) -> None:
    with pytest.raises(ValueError):
        fit_models(make_builder(), "not_a_model")


def test_fit_models_needs_enough_rows(make_builder) -> None:
    with pytest.raises(ValueError, match="usable rows"):
        fit_models(make_builder(days=8))  # one day after the week-lag warm-up


def test_save_and_load_round_trip(tmp_path, make_builder) -> None:
    models, summary = fit_models(make_builder(), "seasonal_naive")
    trained_at = datetime(2026, 12, 2, 6, 20, tzinfo=UTC)
    version = save_models(
        models,
        summary,
        "seasonal_naive",
        trained_at=trained_at,
        data_through=pd.Timestamp("2026-12-02T06:00:00Z"),
        models_dir=tmp_path,
    )
    assert version == "seasonal_naive-20261202-0620"

    loaded_version, loaded, metadata = load_current(tmp_path)
    assert loaded_version == version
    assert set(loaded) == set(models)
    assert metadata["model"] == "seasonal_naive"
    assert len(metadata["models"]) == len(BUILDINGS) * len(HORIZONS)


def test_load_current_without_training(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="train-models"):
        load_current(tmp_path)
