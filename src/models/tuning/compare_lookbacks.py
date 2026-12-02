
# To run:
# uv run python -m src.models.tuning.compare_lookbacks

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from src.models.tuning.tune_neural_network import (
    LEARNING_RATE,
    SimpleNN,
)

from src.training.split_data import (
    get_xy,
    load_saved_splits,
)


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

HORIZON_HOURS = 6
SUBMISSION_OFFSET = pd.Timedelta(minutes=5)


# ==========================================
# CREATE MATCHED CROSS-VALIDATION FOLDS
# ==========================================

def create_matched_folds(
    dataset,
    common_origins,
    validation_windows,
):

    data = (
        dataset[
            dataset["origin_time"].isin(common_origins)
        ]
        .sort_values("origin_time")
        .reset_index(drop=True)
    )

    if data["origin_time"].duplicated().any():
        raise ValueError("Duplicate forecast origins")

    folds = []

    for fold_number, validation_origins in enumerate(
        validation_windows,
        start=1,
    ):

        validation_start = (
            validation_origins.min() - SUBMISSION_OFFSET
        )

        # Train only on targets already published
        # before the validation period begins
        fitting = data[
            (data["submission_time"] < validation_start)
            & (
                data["target_published_at"]
                <= validation_start
            )
        ].copy()

        # Use identical validation timestamps
        validation = data[
            data["origin_time"].isin(validation_origins)
        ].sort_values("origin_time").copy()

        if fitting.empty or len(validation) != len(validation_origins):
            raise ValueError(
                f"Missing rows in fold {fold_number}"
            )

        if not validation["origin_time"].reset_index(
            drop=True
        ).equals(
            pd.Series(validation_origins).reset_index(drop=True)
        ):
            raise ValueError(
                f"Validation origins do not match in fold {fold_number}"
            )

        if fitting["target_published_at"].max() > validation_start:
            raise ValueError("Future target leakage detected")

        X_fit, y_fit = get_xy(fitting)
        X_val, y_val = get_xy(validation)

        if (
            list(X_fit.columns) != list(X_val.columns)
            or list(y_fit.columns) != list(y_val.columns)
        ):
            raise ValueError("Feature or target ordering mismatch")

        if (
            X_fit.isna().any().any()
            or X_val.isna().any().any()
        ):
            raise ValueError("Missing input features")

        # Fit scaler on training data within this fold
        scaler = StandardScaler().fit(X_fit)

        folds.append({

            "X_fit": torch.tensor(
                scaler.transform(X_fit),
                dtype=torch.float32,
            ),

            "y_fit": torch.tensor(
                y_fit.to_numpy(),
                dtype=torch.float32,
            ),

            "X_val": torch.tensor(
                scaler.transform(X_val),
                dtype=torch.float32,
            ),

            "y_val": y_val.to_numpy(),

            "train_count": len(fitting),

            "validation_count": len(validation),

        })

    return folds


# ==========================================
# TRAIN AND EVALUATE ONE FOLD
# ==========================================

def evaluate_one_fold(
    fold,
    hidden_size,
    dropout,
    epochs,
    weight_decay,
    seed,
):

    # Control random initialization and dropout
    torch.manual_seed(seed)

    model = SimpleNN(
        input_size=fold["X_fit"].shape[1],
        hidden_size=hidden_size,
        dropout=dropout,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=weight_decay,
    )

    criterion = torch.nn.MSELoss()

    # Full-batch training
    for _ in range(epochs):

        model.train()
        optimizer.zero_grad()

        predictions = model(fold["X_fit"])

        loss = criterion(
            predictions,
            fold["y_fit"],
        )

        loss.backward()
        optimizer.step()

    # Evaluate without dropout
    model.eval()

    with torch.no_grad():
        predictions = model(
            fold["X_val"]
        ).numpy()

    mae = np.abs(
        fold["y_val"] - predictions
    ).mean()

    return float(mae)


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lookbacks",
        type=int,
        nargs="+",
        default=[6, 48, 96],
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--hidden-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1250,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.001,
    )

    args = parser.parse_args()

    # --------------------------------------
    # 1. VALIDATE ARGUMENTS
    # --------------------------------------

    if (
        len(set(args.lookbacks)) != len(args.lookbacks)
        or any(h < 1 for h in args.lookbacks)
    ):
        parser.error(
            "Lookbacks must be unique positive integers"
        )

    if (
        len(set(args.seeds)) != len(args.seeds)
        or any(seed < 0 for seed in args.seeds)
    ):
        parser.error(
            "Seeds must be unique nonnegative integers"
        )

    if (
        args.folds < 2
        or args.epochs < 1
        or args.hidden_size < 1
    ):
        parser.error(
            "Folds >= 2, epochs >= 1, "
            "and hidden size >= 1 are required"
        )

    if (
        not np.isfinite(args.dropout)
        or not 0 <= args.dropout < 1
    ):
        parser.error(
            "Dropout must be finite and in [0, 1)"
        )

    if (
        not np.isfinite(args.weight_decay)
        or args.weight_decay < 0
    ):
        parser.error(
            "Weight decay must be finite and nonnegative"
        )

    # --------------------------------------
    # 2. LOAD EXISTING TRAINING DATASETS
    # --------------------------------------

    datasets = {}

    for lookback in args.lookbacks:

        train, _ = load_saved_splits(
            lookback_hours=lookback,
            horizon_hours=HORIZON_HOURS,
        )

        actual_horizon = (
            train["target_time"]
            - train["origin_time"]
        )

        if not actual_horizon.eq(
            pd.Timedelta(hours=HORIZON_HOURS)
        ).all():
            raise ValueError(
                f"Incorrect prediction horizon for {lookback}h"
            )

        datasets[lookback] = train

    # --------------------------------------
    # 3. FIND COMMON FORECAST ORIGINS
    # --------------------------------------

    common_origins = pd.DatetimeIndex(
        sorted(
            set.intersection(
                *(
                    set(df["origin_time"])
                    for df in datasets.values()
                )
            )
        )
    )

    common_hourly = common_origins[
        common_origins.minute == 0
    ]

    if len(common_hourly) <= args.folds:
        raise ValueError(
            "Not enough shared hourly origins"
        )

    # --------------------------------------
    # 4. DEFINE SHARED VALIDATION WINDOWS
    # --------------------------------------

    splitter = TimeSeriesSplit(
        n_splits=args.folds
    )

    validation_windows = [
        common_hourly[val_indices]
        for _, val_indices in splitter.split(common_hourly)
    ]

    print("Prediction horizon:", HORIZON_HOURS)
    print("Lookbacks:", args.lookbacks)
    print("Random seeds:", args.seeds)
    print("Common origins:", len(common_origins))
    print("Common hourly origins:", len(common_hourly))
    print("Folds:", args.folds)

    print("\nHyperparameters:")
    print("Hidden size:", args.hidden_size)
    print("Dropout:", args.dropout)
    print("Epochs:", args.epochs)
    print("Weight decay:", args.weight_decay)
    print("Learning rate:", LEARNING_RATE)

    print("\nShared validation periods:")

    for i, window in enumerate(
        validation_windows,
        start=1
    ):
        print(
            f"Fold {i}: {window.min()} to {window.max()}"
        )

    # --------------------------------------
    # 5. PREPARE MATCHED FOLDS
    # --------------------------------------

    prepared = {
        lookback: create_matched_folds(
            dataset,
            common_origins,
            validation_windows,
        )
        for lookback, dataset in datasets.items()
    }

    # Verify that the validation targets are identical
    # across all lookback configurations
    reference_lookback = args.lookbacks[0]

    for lookback in args.lookbacks[1:]:

        for i in range(args.folds):

            if not np.allclose(
                prepared[lookback][i]["y_val"],
                prepared[reference_lookback][i]["y_val"],
                rtol=0,
                atol=1e-9,
            ):
                raise ValueError(
                    "Target mismatch across lookbacks"
                )

    # --------------------------------------
    # 6. EXPERIMENT WITH MULTIPLE SEEDS
    # --------------------------------------

    rows = []

    for seed in args.seeds:

        print(f"\n{'=' * 44}")
        print(f"SEED {seed}")
        print(f"{'=' * 44}")

        for lookback in args.lookbacks:

            for fold_number, fold in enumerate(
                prepared[lookback],
                start=1,
            ):

                # Preserve the original fold-based
                # seeding convention
                run_seed = seed + fold_number

                mae = evaluate_one_fold(
                    fold=fold,
                    hidden_size=args.hidden_size,
                    dropout=args.dropout,
                    epochs=args.epochs,
                    weight_decay=args.weight_decay,
                    seed=run_seed,
                )

                rows.append({
                    "seed": seed,
                    "lookback_hours": lookback,
                    "fold": fold_number,
                    "training_samples": fold["train_count"],
                    "validation_samples": fold["validation_count"],
                    "validation_mae_kw": mae,
                })

                print(
                    f"{lookback:>3}h | "
                    f"Fold {fold_number} | "
                    f"MAE {mae:.4f} kW"
                )

    # --------------------------------------
    # 7. ORGANIZE RESULTS BY SEED
    # --------------------------------------

    detail = pd.DataFrame(rows)

    per_seed = (
        detail.groupby(
            ["lookback_hours", "seed"],
            as_index=False,
        )
        .agg(
            mean_cv_mae_kw=(
                "validation_mae_kw",
                "mean",
            )
        )
    )

    # --------------------------------------
    # 8. SUMMARIZE ALL RANDOM SEEDS
    # --------------------------------------

    summary = (
        per_seed.groupby(
            "lookback_hours",
            as_index=False,
        )
        .agg(
            mean_cv_mae_kw=(
                "mean_cv_mae_kw",
                "mean",
            ),
            std_across_seeds_kw=(
                "mean_cv_mae_kw",
                "std",
            ),
            min_seed_mae_kw=(
                "mean_cv_mae_kw",
                "min",
            ),
            max_seed_mae_kw=(
                "mean_cv_mae_kw",
                "max",
            ),
        )
        .sort_values("mean_cv_mae_kw")
        .reset_index(drop=True)
    )

    # Count wins across the 15 paired seed-fold runs
    paired = detail.pivot(
        index=["seed", "fold"],
        columns="lookback_hours",
        values="validation_mae_kw",
    )

    winners = paired.idxmin(
        axis=1
    ).value_counts()

    summary["wins_out_of_seed_folds"] = (
        summary["lookback_hours"]
        .map(winners)
        .fillna(0)
        .astype(int)
    )

    # --------------------------------------
    # 9. DISPLAY RESULTS
    # --------------------------------------

    print("\n================================")
    print("MULTI-SEED LOOKBACK RESULTS")
    print("================================")

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nPER-SEED MEAN VALIDATION MAE (kW):")

    print(
        per_seed.pivot(
            index="seed",
            columns="lookback_hours",
            values="mean_cv_mae_kw",
        ).to_string(
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------
    # 10. SAVE RESULTS
    # --------------------------------------

    output_dir = (
        ROOT / "report" / "modeling"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    detail_path = (
        output_dir / "lookback_multiseed_6h_folds.csv"
    )

    summary_path = (
        output_dir / "lookback_multiseed_6h_summary.csv"
    )

    per_seed_path = (
        output_dir / "lookback_multiseed_6h_per_seed.csv"
    )

    detail.to_csv(
        detail_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    per_seed.to_csv(
        per_seed_path,
        index=False,
    )

    print("\nSaved:", detail_path)
    print("Saved:", summary_path)
    print("Saved:", per_seed_path)

    print(
        "\nBaseline and tuned model artifacts "
        "and test datasets were not modified."
    )


if __name__ == "__main__":
    main()
