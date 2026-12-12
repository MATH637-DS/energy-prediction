import pandas as pd

from energy_prediction.model_evaluation.compare_temp_memory import (
    BASE,
    summarize,
    with_deltas,
)


def test_deltas_are_paired_by_fold() -> None:
    results = pd.DataFrame(
        {
            "variant": [BASE, BASE, "B 12h", "B 12h"],
            "building": "residence",
            "horizon": 6,
            "fold": [0, 1, 0, 1],
            "mae_kw": [10.0, 20.0, 9.0, 21.0],
            "rmse_kw": [12.0, 24.0, 11.0, 26.0],
        }
    )
    deltas = with_deltas(results)
    b = deltas[deltas["variant"] == "B 12h"].sort_values("fold")
    assert b["d_mae"].tolist() == [-1.0, 1.0]
    assert b["d_rmse"].tolist() == [-1.0, 2.0]

    row = summarize(deltas).set_index("variant").loc["B 12h"]
    assert (row["d_mae"], row["d_mae_min"], row["d_mae_max"]) == (0.0, -1.0, 1.0)
    assert (row["folds_better"], row["folds"]) == (1, 2)
