import pytest

from energy_prediction.analysis.loaders import BUILDINGS
from energy_prediction.ridge.features import ANCHORS, HORIZONS
from energy_prediction.training import fit_models, load_current, save_models


def test_anchors_include_the_submitted_horizons() -> None:
    assert set(HORIZONS) <= set(ANCHORS)


def test_fit_models_covers_every_building_and_horizon(make_inputs) -> None:
    models, summary = fit_models(*make_inputs())
    assert set(models) == {(b, h) for b in BUILDINGS for h in HORIZONS}
    assert all(s["rows"] >= 48 for s in summary)
    assert all(s["alpha"] is not None for s in summary)


def test_fit_models_rejects_unknown_model(make_inputs) -> None:
    with pytest.raises(ValueError):
        fit_models(*make_inputs(), "not_a_model")


def test_fit_models_needs_enough_rows(make_inputs) -> None:
    with pytest.raises(ValueError, match="usable rows"):
        fit_models(*make_inputs(days=8))  # one day after the week-lag warm-up


def test_save_and_load_round_trip(tmp_path, make_inputs) -> None:
    models, summary = fit_models(*make_inputs(), "seasonal_naive")
    save_models(models, {"version": "seasonal_naive-test", "models": summary}, tmp_path)

    version, loaded, metadata = load_current(tmp_path)
    assert version == "seasonal_naive-test"
    assert set(loaded) == set(models)
    assert len(metadata["models"]) == len(BUILDINGS) * len(HORIZONS)


def test_load_current_without_training(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="train-models"):
        load_current(tmp_path)
