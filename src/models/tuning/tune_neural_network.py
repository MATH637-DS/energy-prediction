
# To run:
# uv run python -m src.models.tuning.tune_neural_network --horizon-hours 24

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from src.training.split_data import (
    load_saved_splits,
    get_xy,
)


# ==========================================
# TUNING CONFIGURATION
# ==========================================

LEARNING_RATE = 0.01
NUM_EPOCHS = 1000
RANDOM_SEED = 0
OUTPUT_SIZE = 5


# ==========================================
# NEURAL NETWORK ARCHITECTURE
# ==========================================

class SimpleNN(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        dropout,
    ):
        super().__init__()

        self.fc1 = nn.Linear(
            input_size,
            hidden_size,
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(
            p=dropout
        )

        self.fc2 = nn.Linear(
            hidden_size,
            OUTPUT_SIZE,
        )

    def forward(self, x):

        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x


# ==========================================
# CHRONOLOGICAL CROSS-VALIDATION
# ==========================================

def create_folds(train, n_splits):

    # Sort all training observations chronologically
    train = train.sort_values(
        "origin_time"
    ).reset_index(drop=True)

    # Validation uses hourly forecast origins only
    hourly = train[
        train["origin_time"].dt.minute.eq(0)
    ].reset_index(drop=True)

    # Expanding-window chronological cross-validation
    splitter = TimeSeriesSplit(
        n_splits=n_splits
    )

    folds = []

    for fold_number, (_, val_indices) in enumerate(
        splitter.split(hourly),
        start=1
    ):

        validation = hourly.iloc[
            val_indices
        ].copy()

        # Beginning of the validation submission period
        val_start = validation[
            "submission_time"
        ].min()

        # Use all eligible 15-minute training windows
        # whose targets were available before validation
        fitting = train[
            (train["submission_time"] < val_start)
            & (train["target_published_at"] <= val_start)
        ].copy()

        if fitting.empty or validation.empty:
            raise ValueError(
                "Empty cross-validation fold"
            )

        # Prevent future target leakage
        if (
            fitting["target_published_at"].max()
            > val_start
        ):
            raise ValueError(
                "Future target leakage detected"
            )

        # Separate input features and target variables
        X_fit, y_fit = get_xy(fitting)
        X_val, y_val = get_xy(validation)

        # Ensure consistent feature and target ordering
        if (
            list(X_fit.columns) != list(X_val.columns)
            or list(y_fit.columns) != list(y_val.columns)
        ):
            raise ValueError(
                "Feature or target ordering mismatch"
            )

        # Fit the scaler ONLY on the fitting data
        scaler = StandardScaler().fit(X_fit)

        X_fit_scaled = scaler.transform(X_fit)
        X_val_scaled = scaler.transform(X_val)

        # Convert data to PyTorch tensors
        fold = {

            "X_fit": torch.tensor(
                X_fit_scaled,
                dtype=torch.float32,
            ),

            "y_fit": torch.tensor(
                y_fit.to_numpy(),
                dtype=torch.float32,
            ),

            "X_val": torch.tensor(
                X_val_scaled,
                dtype=torch.float32,
            ),

            "y_val": y_val.to_numpy(),

        }

        folds.append(fold)

        print(
            f"Fold {fold_number}: "
            f"{len(fitting)} training packets, "
            f"{len(validation)} validation packets"
        )

        print(
            "  Validation origins:",
            validation["origin_time"].min(),
            "to",
            validation["origin_time"].max(),
        )

    return folds


# ==========================================
# TRAIN AND EVALUATE ONE CONFIGURATION
# ==========================================

def evaluate_configuration(
    folds,
    hidden_size,
    dropout,
    num_epochs,
    weight_decay,
):

    fold_maes = []

    for fold_number, fold in enumerate(
        folds,
        start=1
    ):

        # Ensure reproducible model initialization
        torch.manual_seed(
            RANDOM_SEED + fold_number
        )

        # Initialize a fresh neural network for this fold
        model = SimpleNN(
            input_size=fold["X_fit"].shape[1],
            hidden_size=hidden_size,
            dropout=dropout,
        )

        # Mean squared error loss
        criterion = nn.MSELoss()

        # Adam optimizer with configurable weight decay
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=weight_decay,
        )

        # ----------------------------------
        # TRAINING
        # ----------------------------------

        for epoch in range(num_epochs):

            model.train()

            # Reset gradients
            optimizer.zero_grad()

            # Forward pass
            predictions = model(
                fold["X_fit"]
            )

            # Calculate training loss
            loss = criterion(
                predictions,
                fold["y_fit"]
            )

            # Backpropagation
            loss.backward()

            # Update model parameters
            optimizer.step()

        # ----------------------------------
        # VALIDATION
        # ----------------------------------

        model.eval()

        with torch.no_grad():

            predictions = model(
                fold["X_val"]
            ).numpy()

        # Calculate validation MAE
        mae = np.abs(
            fold["y_val"] - predictions
        ).mean()

        fold_maes.append(
            float(mae)
        )

        print(
            f"  Fold {fold_number}: "
            f"Validation MAE = {mae:.4f} kW"
        )

    return fold_maes


# ==========================================
# MAIN
# ==========================================

def main():

    # --------------------------------------
    # 1. COMMAND-LINE ARGUMENTS
    # --------------------------------------

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lookback-hours",
        type=int,
        default=24,
    )

    parser.add_argument(
        "--horizon-hours",
        type=int,
        choices=[6, 24],
        default=24,
    )

    parser.add_argument(
        "--hidden-sizes",
        type=int,
        nargs="+",
        default=[8, 16, 32],
    )

    parser.add_argument(
        "--dropouts",
        type=float,
        nargs="+",
        default=[0.0],
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=3,
    )

    # NEW: Allow multiple weight decay values
    parser.add_argument(
        "--weight-decays",
        type=float,
        nargs="+",
        default=[0.0],
    )

    args = parser.parse_args()


    # --------------------------------------
    # 2. VALIDATE ARGUMENTS
    # --------------------------------------

    if args.lookback_hours < 1:
        raise ValueError(
            "Lookback must be at least one hour"
        )

    if args.epochs < 1:
        raise ValueError(
            "Epochs must be positive"
        )

    if args.folds < 2:
        raise ValueError(
            "At least two cross-validation folds are required"
        )

    if any(
        size < 1
        for size in args.hidden_sizes
    ):
        raise ValueError(
            "Hidden sizes must be positive"
        )

    if any(
        not 0 <= p < 1
        for p in args.dropouts
    ):
        raise ValueError(
            "Dropout must be between 0 and 1"
        )

    if any(
        not np.isfinite(w) or w < 0
        for w in args.weight_decays
    ):
        raise ValueError(
            "Weight decay must be finite and nonnegative"
        )


    # --------------------------------------
    # 3. LOAD TRAINING DATA
    # --------------------------------------

    # Load existing training and testing datasets.
    # The testing dataset is NOT used for tuning.
    train, _ = load_saved_splits(
        lookback_hours=args.lookback_hours,
        horizon_hours=args.horizon_hours,
    )

    # Verify the prediction horizon
    actual_horizon = (
        train["target_time"]
        - train["origin_time"]
    )

    if not actual_horizon.eq(
        pd.Timedelta(hours=args.horizon_hours)
    ).all():
        raise ValueError(
            "Incorrect prediction horizon"
        )

    print(
        "Prediction horizon:",
        args.horizon_hours
    )

    print(
        "Historical lookback:",
        args.lookback_hours
    )

    print(
        "Cross-validation folds:",
        args.folds
    )

    print(
        "Training epochs:",
        args.epochs
    )


    # --------------------------------------
    # 4. CREATE CHRONOLOGICAL FOLDS
    # --------------------------------------

    print(
        "\nCreating chronological folds..."
    )

    folds = create_folds(
        train,
        args.folds,
    )


    # --------------------------------------
    # 5. HYPERPARAMETER SEARCH
    # --------------------------------------

    results = []

    for hidden_size in args.hidden_sizes:

        for dropout in args.dropouts:

            for weight_decay in args.weight_decays:

                print(
                    f"\nHidden size: {hidden_size}, "
                    f"Dropout: {dropout}, "
                    f"Weight decay: {weight_decay}"
                )

                # Train and evaluate on all folds
                fold_maes = evaluate_configuration(
                    folds=folds,
                    hidden_size=hidden_size,
                    dropout=dropout,
                    num_epochs=args.epochs,
                    weight_decay=weight_decay,
                )

                # Store cross-validation results
                results.append({

                    "Hidden size": hidden_size,

                    "Dropout": dropout,

                    "Weight decay": weight_decay,

                    "Mean CV MAE": np.mean(
                        fold_maes
                    ),

                    "Std CV MAE": np.std(
                        fold_maes
                    ),

                    **{
                        f"Fold {i + 1} MAE": mae
                        for i, mae in enumerate(fold_maes)
                    },

                })


    # --------------------------------------
    # 6. ORGANIZE RESULTS
    # --------------------------------------

    results_df = pd.DataFrame(
        results
    )

    # Rank configurations by lowest validation MAE
    results_df = results_df.sort_values(
        "Mean CV MAE"
    ).reset_index(drop=True)


    # --------------------------------------
    # 7. DISPLAY RESULTS
    # --------------------------------------

    print("\n================================")
    print("CROSS-VALIDATION RESULTS")
    print("================================")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


    # --------------------------------------
    # 8. BEST CONFIGURATION
    # --------------------------------------

    best = results_df.iloc[0]

    print("\nBest configuration:")

    print(
        "Hidden size:",
        int(best["Hidden size"])
    )

    print(
        "Dropout:",
        best["Dropout"]
    )

    print(
        "Weight decay:",
        best["Weight decay"]
    )

    print(
        "Training epochs:",
        args.epochs
    )

    print(
        "Mean validation MAE:",
        f"{best['Mean CV MAE']:.4f} kW"
    )

    print(
        "\nNo baseline models or test datasets were modified."
    )


if __name__ == "__main__":
    main()
