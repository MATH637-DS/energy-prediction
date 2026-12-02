"""Compare saved 6-hour-horizon tuned neural nets on identical test origins.

Run from repository root:
    uv run python -m src.models.tuning.compare_tuned_6h_lookbacks

Copy this file to: src/models/tuning/compare_tuned_6h_lookbacks.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.training.split_data import get_xy, load_saved_splits

ROOT = Path(__file__).resolve().parents[3]
HORIZON_HOURS = 6
LOOKBACKS = (6, 24)


class SimpleNN(nn.Module):
    """Same layer names and order as the saved 6-hour baseline/tuned NN."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))


def predict_checkpoint(lookback: int):
    # Load the saved test split, without re-fitting the scaler or retraining.
    _, test = load_saved_splits(
        lookback_hours=lookback,
        horizon_hours=HORIZON_HOURS,
    )
    test = test.copy()
    test["origin_time"] = pd.to_datetime(test["origin_time"], utc=True)
    if test["origin_time"].duplicated().any():
        raise ValueError(f"Duplicate test origins for {lookback}h lookback")
    test = test.sort_values("origin_time")

    X, y = get_xy(test)
    checkpoint_path = (
        ROOT / "artifacts" / "tuned"
        / f"neural_network_{HORIZON_HOURS}h_lookback_{lookback}h.pt"
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing model: {checkpoint_path}")

    # Only load .pt files that YOU created and trust. The checkpoint also
    # contains numpy scaler arrays, which may require weights_only=False.
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )

    if int(checkpoint["lookback_hours"]) != lookback:
        raise ValueError(f"Checkpoint lookback mismatch: {checkpoint_path}")
    if int(checkpoint["horizon_hours"]) != HORIZON_HOURS:
        raise ValueError(f"Checkpoint horizon mismatch: {checkpoint_path}")
    if list(X.columns) != list(checkpoint["feature_columns"]):
        raise ValueError(f"Feature ordering mismatch for {lookback}h")
    if list(y.columns) != list(checkpoint["target_columns"]):
        raise ValueError(f"Target ordering mismatch for {lookback}h")

    mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float64)
    scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float64)
    if mean.shape != (X.shape[1],) or scale.shape != (X.shape[1],):
        raise ValueError(f"Invalid saved scaler dimensions for {lookback}h")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f"Invalid saved scaler values for {lookback}h")

    model = SimpleNN(
        input_size=int(checkpoint["input_size"]),
        hidden_size=int(checkpoint["hidden_size"]),
        output_size=int(checkpoint["output_size"]),
        dropout=float(checkpoint["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    X_scaled = (X.to_numpy(dtype=np.float64) - mean) / scale
    with torch.no_grad():
        pred = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()

    return {
        "times": pd.DatetimeIndex(test["origin_time"]),
        "actual": y.to_numpy(dtype=np.float64),
        "pred": pred.astype(np.float64),
        "targets": list(y.columns),
    }


def main():
    outputs = {lookback: predict_checkpoint(lookback) for lookback in LOOKBACKS}

    common = outputs[LOOKBACKS[0]]["times"]
    for lookback in LOOKBACKS[1:]:
        common = common.intersection(outputs[lookback]["times"])
    common = common.sort_values()
    if len(common) == 0:
        raise ValueError("No common test forecast origins")

    actuals = []
    predictions = {}
    for lookback in LOOKBACKS:
        out = outputs[lookback]
        if out["targets"] != outputs[LOOKBACKS[0]]["targets"]:
            raise ValueError("Target columns differ across models")
        positions = out["times"].get_indexer(common)
        if (positions < 0).any():
            raise ValueError("Some common origins were not found")
        actuals.append(out["actual"][positions])
        predictions[lookback] = out["pred"][positions]

    actual = actuals[0]
    for other in actuals[1:]:
        if not np.allclose(actual, other, atol=1e-6, rtol=0):
            raise ValueError("Actual targets differ on common origins")

    print(f"Shared test origins: {len(common)}")
    print(f"First: {common.min()}")
    print(f"Last:  {common.max()}")
    print("\nMATCHED TEST PERFORMANCE (lower is better)")
    results = []
    errors = {}
    for lookback in LOOKBACKS:
        err = predictions[lookback] - actual
        errors[lookback] = np.abs(err)
        mae = float(np.abs(err).mean())
        rmse = float(np.sqrt(np.square(err).mean()))
        results.append({"Lookback": f"{lookback}h", "MAE (kW)": mae, "RMSE (kW)": rmse})
    print(pd.DataFrame(results).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nMAE BY BUILDING (kW)")
    building_rows = []
    for j, target in enumerate(outputs[LOOKBACKS[0]]["targets"]):
        row = {"Building": target.removeprefix("y_")}
        for lookback in LOOKBACKS:
            row[f"{lookback}h lookback"] = float(errors[lookback][:, j].mean())
        building_rows.append(row)
    print(pd.DataFrame(building_rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    first, second = LOOKBACKS
    first_err = errors[first].mean(axis=1)
    second_err = errors[second].mean(axis=1)
    print("\nWINNING FORECAST ORIGINS (mean absolute error over five buildings)")
    print(f"{first}h wins:  {int(np.sum(first_err < second_err))}")
    print(f"{second}h wins: {int(np.sum(second_err < first_err))}")
    print(f"Ties:       {int(np.sum(first_err == second_err))}")
    print("\nModels and test data were not modified.")


if __name__ == "__main__":
    main()
