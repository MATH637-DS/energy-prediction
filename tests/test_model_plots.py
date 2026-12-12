from pathlib import Path

import numpy as np
import pandas as pd
from test_modeling import make_table

from energy_prediction.analysis.loaders import BUILDINGS
from energy_prediction.model_evaluation.model_plots import (
    accuracy_table,
    covariance_columns,
    feature_covariance,
    plot_accuracy_table,
    plot_feature_covariance,
    plot_ridge_accuracy,
    plot_ridge_accuracy_by_fold,
    summarize_folds,
)
from energy_prediction.ridge.modeling import backtest


def test_feature_covariance_matches_numpy_on_training_rows() -> None:
    table = make_table()
    table.loc[3, "temp_fc"] = np.nan  # dropped by training_rows
    table.loc[5, "target_scorable"] = False  # dropped too
    cov = feature_covariance(table)

    columns = covariance_columns(table)
    assert list(cov.columns) == columns and columns[-1] == "target_kw"
    kept = table.drop(index=[3, 5])[columns].to_numpy(dtype=float)
    np.testing.assert_allclose(cov.to_numpy(), np.cov(kept, rowvar=False))


def test_summarize_folds_gives_mean_min_max() -> None:
    results = pd.DataFrame(
        {
            "building": "classroom",
            "horizon": 6,
            "model": "ridge",
            "mae_kw": [1.0, 3.0],
            "rmse_kw": [2.0, 4.0],
        }
    )
    row = summarize_folds(results).iloc[0]
    assert (row["mae_kw_mean"], row["mae_kw_min"], row["mae_kw_max"]) == (2, 1, 3)
    assert row["rmse_kw_mean"] == 3


def test_figures_are_written(tmp_path: Path) -> None:
    tables = {b: make_table(seed=i) for i, b in enumerate(BUILDINGS)}
    plot_feature_covariance(tables, 24, tmp_path / "cov.png")

    results = pd.concat(
        [
            backtest(make_table(horizon=h, seed=i), n_splits=3, test_days=1).assign(
                building=b, horizon=h
            )
            for i, b in enumerate(BUILDINGS)
            for h in (6, 24)
        ],
        ignore_index=True,
    )
    plot_ridge_accuracy(summarize_folds(results), tmp_path / "acc.png")
    plot_ridge_accuracy_by_fold(results, tmp_path / "folds.png")
    plot_accuracy_table(summarize_folds(results), tmp_path / "table.png")
    table = accuracy_table(summarize_folds(results))
    assert len(table) == len(BUILDINGS) * 2
    assert table["MAE cut"].between(-1, 1).all()

    for name in ("cov.png", "acc.png", "folds.png", "table.png"):
        assert (tmp_path / name).stat().st_size > 0
