
"""Compare Ridge V2 historical lookbacks on identical chronological origins.

Save as: src/models/tuning/tune_ridge_v2.py

Run from the energy-prediction repository root:

    uv run python -m src.models.tuning.tune_ridge_v2

Or run one horizon:

    uv run python -m src.models.tuning.tune_ridge_v2 --horizons 6
    uv run python -m src.models.tuning.tune_ridge_v2 --horizons 24

All models use 15-minute historical data, weekly observations,
the existing calendar features, statistical summaries, detailed
calendar indicators, and direct Ridge regression.

For each horizon, TRAINING packet origins and VALIDATION hourly
origins are identical across all candidate lookbacks.

Only past, published labels are eligible for each training fold.

No existing model is overwritten or deployed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from src.models.tuning.tune_ridge_new_data import (
    ROOT,
    BUILDINGS,
    TARGET_COLS,
    SUBMISSION_OFFSET,
    load_observations,
    prepare_packets,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DEFAULT_LOOKBACKS = (12, 18, 24, 36, 48)

LAG_SIGNALS = list(BUILDINGS) + ["temperature_c"]


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================

def add_v2_features(
    packets: pd.DataFrame,
    base_columns: list[str],
    lookback_hours: int,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Preserve ALL 15-minute historical readings.

    Add Ridge V2 statistical and calendar features.

    For the 24h window, this reproduces the previous
    Ridge V2 summary_calendar feature recipe.

    For other lookbacks, full-window statistics adapt
    to the selected window length.
    """

    if lookback_hours < 6:
        raise ValueError(
            "Lookback must be at least 6 hours."
        )

    if packets.empty:
        raise ValueError(
            f"No packets for {lookback_hours}h lookback."
        )

    extra: dict[str, np.ndarray] = {}

    # Oldest to newest:
    # For 24h: lag 1440m, 1425m, ..., 15m.
    lag_minutes = range(
        60 * lookback_hours,
        0,
        -15,
    )

    for signal in LAG_SIGNALS:

        lag_columns = [
            f"x_{signal}_lag_{m}m"
            for m in lag_minutes
        ]

        missing = [
            name
            for name in lag_columns
            if name not in packets.columns
        ]

        if missing:
            raise KeyError(
                "Missing historical lag columns: "
                f"{missing[:3]}"
            )

        history = packets[
            lag_columns
        ].to_numpy(dtype=float)

        # Four 15-minute readings per hour.
        last_1h = history[:, -4:]
        last_3h = history[:, -12:]
        last_6h = history[:, -24:]
        prior_1h = history[:, -8:-4]

        prefix = f"x_{signal}_"

        # Recent demand/temperature levels.
        extra[prefix + "mean_1h"] = (
            last_1h.mean(axis=1)
        )

        extra[prefix + "mean_3h"] = (
            last_3h.mean(axis=1)
        )

        extra[prefix + "mean_6h"] = (
            last_6h.mean(axis=1)
        )

        # Entire historical window.
        extra[
            prefix + f"mean_{lookback_hours}h"
        ] = history.mean(axis=1)

        # Historical variation.
        extra[prefix + "std_6h"] = (
            last_6h.std(axis=1)
        )

        extra[
            prefix + f"std_{lookback_hours}h"
        ] = history.std(axis=1)

        # Historical minimum and maximum.
        extra[
            prefix + f"min_{lookback_hours}h"
        ] = history.min(axis=1)

        extra[
            prefix + f"max_{lookback_hours}h"
        ] = history.max(axis=1)

        # Change between the two most recent hours.
        extra[prefix + "recent_change_1h"] = (
            last_1h.mean(axis=1)
            - prior_1h.mean(axis=1)
        )

    # --------------------------------------------------------
    # Calendar features
    # --------------------------------------------------------

    # Target time is known at forecast submission.
    target_local = packets[
        "target_time"
    ].dt.tz_convert(
        "America/New_York"
    )

    hours = target_local.dt.hour.to_numpy(
        dtype=int
    )

    weekdays = (
        target_local.dt.day_of_week.to_numpy(
            dtype=int
        )
    )

    is_weekend = (
        weekdays >= 5
    ).astype(float)

    # Hour-of-day indicators and weekend interactions.
    for hour in range(24):

        hour_indicator = (
            hours == hour
        ).astype(float)

        extra[
            f"x_hour_{hour:02d}"
        ] = hour_indicator

        extra[
            f"x_weekend_hour_{hour:02d}"
        ] = (
            hour_indicator * is_weekend
        )

    # Day-of-week indicators.
    for weekday in range(7):

        extra[
            f"x_weekday_{weekday}"
        ] = (
            weekdays == weekday
        ).astype(float)

    # Add derived features together to avoid pandas
    # DataFrame fragmentation warnings.
    extras = pd.DataFrame(
        extra,
        index=packets.index,
    )

    engineered = pd.concat(
        [packets, extras],
        axis=1,
    )

    feature_columns = (
        list(base_columns)
        + list(extras.columns)
    )

    if len(feature_columns) != len(
        set(feature_columns)
    ):
        raise ValueError(
            "Duplicate feature names."
        )

    if engineered[
        feature_columns
    ].isna().any().any():
        raise ValueError(
            "Feature engineering produced missing values."
        )

    return engineered, feature_columns


# ============================================================
# 3. ALIGN TRAINING AND VALIDATION ORIGINS
# ============================================================

def align_all_origins(
    candidates: dict[int, dict],
) -> pd.DatetimeIndex:
    """
    Find forecast origins present in EVERY candidate.

    All windows will train and validate using these
    same timestamps, isolating lookback length.
    """

    common = None

    for lookback, item in candidates.items():

        origins = pd.DatetimeIndex(
            item["frame"]["origin_time"]
        )

        if origins.has_duplicates:
            raise ValueError(
                f"Duplicate origins for {lookback}h."
            )

        if common is None:
            common = origins
        else:
            common = common.intersection(
                origins
            )

    assert common is not None

    common = common.sort_values()

    if len(common) == 0:
        raise ValueError(
            "No common origins across lookbacks."
        )

    # Align every model on exactly the same origins.
    for lookback, item in candidates.items():

        aligned = (
            item["frame"]
            .set_index("origin_time")
            .loc[common]
            .reset_index()
        )

        item["aligned"] = aligned

        if len(aligned) != len(common):
            raise AssertionError(
                f"Alignment failed for {lookback}h."
            )

    # Verify target values are identical.
    first_lookback = next(
        iter(candidates)
    )

    control_targets = candidates[
        first_lookback
    ]["aligned"][
        TARGET_COLS
    ].to_numpy(dtype=float)

    for lookback, item in candidates.items():

        current_targets = item[
            "aligned"
        ][
            TARGET_COLS
        ].to_numpy(dtype=float)

        if not np.allclose(
            control_targets,
            current_targets,
            equal_nan=False,
        ):
            raise AssertionError(
                "Targets differ between lookbacks "
                f"at matched origins: {lookback}h"
            )

    return common


# ============================================================
# 4. MATCHED CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

def make_validation_folds(
    common_origins: pd.DatetimeIndex,
    n_folds: int,
    reserve_fraction: float,
) -> list[pd.DatetimeIndex]:
    """
    Create identical validation windows for all models.

    Only hourly forecast origins are evaluated.

    The most recent portion is excluded from tuning.
    """

    hourly = common_origins[
        common_origins.minute == 0
    ]

    reserve_count = max(
        10,
        int(
            np.ceil(
                len(hourly) * reserve_fraction
            )
        ),
    )

    available = hourly[
        :-reserve_count
    ]

    if len(available) < max(
        30,
        5 * (n_folds + 1),
    ):
        raise ValueError(
            "Not enough common hourly origins."
        )

    splitter = TimeSeriesSplit(
        n_splits=n_folds
    )

    folds = [
        available[val]
        for _, val in splitter.split(
            available
        )
    ]

    print(
        "Common 15-minute origins:",
        len(common_origins),
    )

    print(
        "Common hourly forecast origins:",
        len(hourly),
    )

    print(
        "Reserved from tuning:",
        reserve_count,
    )

    print(
        "Reserved period:",
        hourly[-reserve_count],
        "through",
        hourly[-1],
    )

    print(
        "Caution: reserved data may overlap "
        "with previously inspected results; "
        "this is not a fresh final test set."
    )

    for number, fold in enumerate(
        folds,
        start=1,
    ):

        print(
            f"  Fold {number}: "
            f"{len(fold)} validation origins; "
            f"{fold[0]} to {fold[-1]}"
        )

    return folds


# ============================================================
# 5. EVALUATE ONE LOOKBACK WINDOW
# ============================================================

def evaluate_lookback(
    frame: pd.DataFrame,
    features: list[str],
    folds: list[pd.DatetimeIndex],
    alphas: list[float],
) -> tuple[dict, list[dict]]:
    """
    Train Ridge on each chronological fold.

    Tune alpha independently for each building.

    All lookbacks use identical training origins and
    identical validation origins.
    """

    n_buildings = len(BUILDINGS)

    errors = np.empty(
        (
            len(alphas),
            len(folds),
            n_buildings,
        ),
        dtype=float,
    )

    train_counts = []

    for fold_idx, val_origins in enumerate(
        folds
    ):

        # First validation forecast submission deadline.
        cutoff = (
            val_origins[0]
            - SUBMISSION_OFFSET
        )

        # Prevent future information from entering training.
        training = frame.loc[
            (
                frame[
                    "submission_time"
                ] < cutoff
            )
            & (
                frame[
                    "target_published_at"
                ] <= cutoff
            )
        ]

        validation = (
            frame.loc[
                frame[
                    "origin_time"
                ].isin(val_origins)
            ]
            .sort_values(
                "origin_time"
            )
        )

        if len(training) < 30:
            raise ValueError(
                "Too few training packets "
                f"for fold {fold_idx + 1}: "
                f"{len(training)}"
            )

        actual_origins = pd.DatetimeIndex(
            validation["origin_time"]
        )

        if not actual_origins.equals(
            val_origins
        ):
            raise AssertionError(
                "Validation timestamps "
                "do not match shared fold."
            )

        # Fit normalization using training only.
        scaler = StandardScaler()

        x_train = scaler.fit_transform(
            training[features]
        )

        x_val = scaler.transform(
            validation[features]
        )

        y_train = training[
            TARGET_COLS
        ].to_numpy(dtype=float)

        y_val = validation[
            TARGET_COLS
        ].to_numpy(dtype=float)

        train_counts.append(
            len(training)
        )

        # Test regularization strengths.
        for alpha_idx, alpha in enumerate(
            alphas
        ):

            model = Ridge(
                alpha=alpha,
                solver="cholesky",
            )

            model.fit(
                x_train,
                y_train,
            )

            forecast = model.predict(
                x_val
            )

            errors[
                alpha_idx,
                fold_idx,
                :,
            ] = np.abs(
                forecast - y_val
            ).mean(axis=0)

    # --------------------------------------------------------
    # Choose the optimal alpha for each building.
    # --------------------------------------------------------

    avg_error = errors.mean(
        axis=1
    )

    best_indices = avg_error.argmin(
        axis=0
    )

    chosen_alphas = [
        float(alphas[index])
        for index in best_indices
    ]

    building_maes = avg_error[
        best_indices,
        np.arange(n_buildings),
    ]

    selected_fold_maes = np.column_stack(
        [
            errors[
                best_indices[b],
                :,
                b,
            ]
            for b in range(n_buildings)
        ]
    )

    summary = {
        "n_features": len(features),

        "cv_mae_kw": float(
            building_maes.mean()
        ),

        "train_packets_first_fold": (
            train_counts[0]
        ),

        "train_packets_last_fold": (
            train_counts[-1]
        ),
    }

    for b, building in enumerate(
        BUILDINGS
    ):

        summary[
            f"alpha_{building}"
        ] = chosen_alphas[b]

        summary[
            f"mae_{building}"
        ] = float(
            building_maes[b]
        )

    # --------------------------------------------------------
    # Individual fold report.
    # --------------------------------------------------------

    fold_details = []

    for i, fold in enumerate(folds):

        detail = {
            "fold": i + 1,

            "validation_origins": len(
                fold
            ),

            "validation_start": str(
                fold[0]
            ),

            "validation_end": str(
                fold[-1]
            ),

            "training_packets": (
                train_counts[i]
            ),

            "cv_mae_kw": float(
                selected_fold_maes[i].mean()
            ),
        }

        detail.update(
            {
                f"mae_{building}": float(
                    selected_fold_maes[i, j]
                )
                for j, building in enumerate(
                    BUILDINGS
                )
            }
        )

        fold_details.append(
            detail
        )

    return summary, fold_details


# ============================================================
# 6. FIT FINAL SELECTED MODEL
# ============================================================

def fit_selected_bundle(
    full_frame: pd.DataFrame,
    features: list[str],
    lookback_hours: int,
    horizon_hours: int,
    alphas_by_building: list[float],
) -> dict:
    """
    Refit selected configuration on all eligible
    finalized training packets for its lookback.

    This runs ONLY when --save is supplied.
    """

    scaler = StandardScaler()

    x = scaler.fit_transform(
        full_frame[features]
    )

    y = full_frame[
        TARGET_COLS
    ].to_numpy(dtype=float)

    coefficients = np.empty(
        (
            len(BUILDINGS),
            len(features),
        ),
        dtype=float,
    )

    intercepts = np.empty(
        len(BUILDINGS),
        dtype=float,
    )

    # Fit buildings with the same alpha together.
    for alpha in sorted(
        set(alphas_by_building)
    ):

        building_indices = [
            i
            for i, value in enumerate(
                alphas_by_building
            )
            if value == alpha
        ]

        model = Ridge(
            alpha=alpha,
            solver="cholesky",
        )

        model.fit(
            x,
            y[:, building_indices],
        )

        coefficients[
            building_indices
        ] = np.asarray(
            model.coef_
        ).reshape(
            len(building_indices),
            -1,
        )

        intercepts[
            building_indices
        ] = np.asarray(
            model.intercept_
        ).reshape(-1)

    return {
        "model_type": "ridge_v2",

        "lookback_hours": (
            lookback_hours
        ),

        "horizon_hours": (
            horizon_hours
        ),

        "feature_recipe": (
            "summary_calendar"
        ),

        "base_feature_recipe": (
            "calendar_weekly"
        ),

        "target_method": "direct",

        "historical_frequency_minutes": 15,

        "buildings": list(
            BUILDINGS
        ),

        "feature_columns": (
            features
        ),

        "target_columns": list(
            TARGET_COLS
        ),

        "alphas_by_building": dict(
            zip(
                BUILDINGS,
                alphas_by_building,
            )
        ),

        "scaler": scaler,

        "coefficients": (
            coefficients
        ),

        "intercepts": (
            intercepts
        ),

        "train_packets": len(
            full_frame
        ),

        "latest_training_origin": str(
            full_frame[
                "origin_time"
            ].max()
        ),

        "inference_note": (
            "Construct packets with prepare_packets "
            "using the saved lookback, horizon, "
            "and calendar_weekly recipe. "
            "Add V2 features before prediction. "
            "Deployment requires separate integration."
        ),
    }


# ============================================================
# 7. PREDICT WITH A SAVED BUNDLE
# ============================================================

def predict_bundle(
    bundle: dict,
    engineered_frame: pd.DataFrame,
) -> np.ndarray:
    """
    Return five-building predictions using
    a previously fitted Ridge V2 bundle.
    """

    x = bundle[
        "scaler"
    ].transform(
        engineered_frame[
            bundle[
                "feature_columns"
            ]
        ]
    )

    return (
        x
        @ bundle[
            "coefficients"
        ].T
        + bundle[
            "intercepts"
        ]
    )


# ============================================================
# 8. COMPARE LOOKBACK WINDOWS FOR ONE HORIZON
# ============================================================

def run_horizon(
    observations: pd.DataFrame,
    horizon: int,
    args,
) -> pd.DataFrame:

    print(
        "\n" + "=" * 72
    )

    print(
        f"RIDGE V2 LOOKBACK SEARCH: "
        f"{horizon}-HOUR FORECAST"
    )

    print(
        "=" * 72
    )

    print(
        "Lookbacks:",
        args.lookbacks,
        "hours",
    )

    print(
        "Historical sampling: 15 minutes"
    )

    print(
        "Features: calendar_weekly + summaries "
        "+ detailed calendar"
    )

    print(
        "Prediction method: direct Ridge"
    )

    # --------------------------------------------------------
    # Build each lookback's packet dataset.
    # --------------------------------------------------------

    candidates = {}

    for lookback in args.lookbacks:

        packets, base_features = prepare_packets(
            observations,
            lookback,
            horizon,
            "calendar_weekly",
        )

        frame, features = add_v2_features(
            packets,
            list(base_features),
            lookback,
        )

        candidates[lookback] = {
            "frame": frame,
            "features": features,
        }

        hourly_count = int(
            (
                frame[
                    "origin_time"
                ].dt.minute == 0
            ).sum()
        )

        print(
            f"  {lookback:>2}h: "
            f"{len(frame):>4} eligible packets, "
            f"{hourly_count:>3} hourly; "
            f"{len(features):>4} features"
        )

    # --------------------------------------------------------
    # Find identical training and validation origins.
    # --------------------------------------------------------

    common = align_all_origins(
        candidates
    )

    folds = make_validation_folds(
        common,
        args.folds,
        args.holdout_fraction,
    )

    summaries = []
    all_fold_details = []

    # --------------------------------------------------------
    # Evaluate each lookback.
    # --------------------------------------------------------

    for lookback in args.lookbacks:

        result, details = evaluate_lookback(
            candidates[
                lookback
            ]["aligned"],

            candidates[
                lookback
            ]["features"],

            folds,

            args.alphas,
        )

        result.update({
            "horizon_hours": horizon,

            "lookback_hours": lookback,
        })

        summaries.append(
            result
        )

        for detail in details:

            detail.update({
                "horizon_hours": horizon,

                "lookback_hours": lookback,
            })

            all_fold_details.append(
                detail
            )

        print(
            f"  CV {lookback:>2}h lookback: "
            f"{result['cv_mae_kw']:.4f} kW"
        )

    # --------------------------------------------------------
    # Rank all windows.
    # --------------------------------------------------------

    ranking = (
        pd.DataFrame(
            summaries
        )
        .sort_values(
            "cv_mae_kw"
        )
        .reset_index(
            drop=True
        )
    )

    control = ranking.loc[
        ranking[
            "lookback_hours"
        ] == 24
    ]

    print(
        "\nMATCHED-TIMESTAMP CV RANKING "
        "(lower is better):"
    )

    print(
        ranking[
            [
                "lookback_hours",
                "n_features",
                "cv_mae_kw",
            ]
        ].to_string(
            index=False,

            float_format=(
                lambda value: f"{value:.4f}"
            ),
        )
    )

    best = ranking.iloc[0]

    print(
        "\nBest lookback:",
        int(best["lookback_hours"]),
        "hours",
    )

    # Compare winner against the 24-hour V2 control.
    if not control.empty:

        control_mae = float(
            control.iloc[0][
                "cv_mae_kw"
            ]
        )

        best_mae = float(
            best[
                "cv_mae_kw"
            ]
        )

        gain = (
            control_mae - best_mae
        )

        gain_pct = (
            100 * gain / control_mae
        )

        print(
            f"24h Ridge V2 control: "
            f"{control_mae:.4f} kW"
        )

        print(
            f"Best window CV MAE:    "
            f"{best_mae:.4f} kW"
        )

        print(
            f"Gain vs matched 24h:  "
            f"{gain:.4f} kW "
            f"({gain_pct:.2f}%)"
        )

        print(
            "The 24h control may differ from "
            "earlier V2 results because these "
            "folds and training origins are shared "
            "across all lookback windows."
        )

    # --------------------------------------------------------
    # Save comparison reports.
    # --------------------------------------------------------

    report_dir = (
        ROOT
        / "report"
        / "modeling"
        / "ridge_v2_windows"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking_path = (
        report_dir
        / f"ridge_v2_{horizon}h_lookback_ranking.csv"
    )

    fold_path = (
        report_dir
        / f"ridge_v2_{horizon}h_lookback_folds.csv"
    )

    ranking.to_csv(
        ranking_path,
        index=False,
    )

    pd.DataFrame(
        all_fold_details
    ).to_csv(
        fold_path,
        index=False,
    )

    print(
        "Ranking report:",
        ranking_path,
    )

    print(
        "Fold report:",
        fold_path,
    )

    # --------------------------------------------------------
    # Optionally fit and save the selected window.
    # --------------------------------------------------------

    if args.save:

        winning_lookback = int(
            best[
                "lookback_hours"
            ]
        )

        chosen_alphas = [
            float(
                best[
                    f"alpha_{building}"
                ]
            )
            for building in BUILDINGS
        ]

        # Use all eligible finalized observations
        # for the winning lookback after selection.
        bundle = fit_selected_bundle(
            candidates[
                winning_lookback
            ]["frame"],

            candidates[
                winning_lookback
            ]["features"],

            winning_lookback,

            horizon,

            chosen_alphas,
        )

        artifact_dir = (
            ROOT
            / "artifacts"
            / "tuned"
        )

        artifact_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = artifact_dir / (
            f"ridge_v2_windowsearch_{horizon}h_"
            f"lookback_{winning_lookback}h_"
            f"summary_calendar_direct.joblib"
        )

        if path.exists():
            raise FileExistsError(
                "Not overwriting existing artifact: "
                f"{path}"
            )

        joblib.dump(
            bundle,
            path,
        )

        print(
            "Saved challenger:",
            path,
        )

        print(
            "Refitted on",
            bundle["train_packets"],
            "eligible packets."
        )

        print(
            "Saved model was NOT deployed."
        )

    return ranking


# ============================================================
# 9. COMMAND-LINE INTERFACE
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--jsonl",
        type=Path,
        default=(
            ROOT
            / "data"
            / "observations.jsonl"
        ),
    )

    parser.add_argument(
        "--old-json",
        type=Path,
        default=(
            ROOT
            / "data"
            / "observations.json"
        ),
    )

    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        choices=[6, 24],
        default=[6, 24],
    )

    parser.add_argument(
        "--lookbacks",
        nargs="+",
        type=int,
        default=list(
            DEFAULT_LOOKBACKS
        ),
    )

    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[
            10,
            30,
            100,
            300,
            1000,
            3000,
            10000,
            30000,
            100000,
        ],
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--holdout-fraction",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--save",
        action="store_true",
        help=(
            "Save separate winning model artifacts."
        ),
    )

    args = parser.parse_args()

    if len(set(args.lookbacks)) != len(
        args.lookbacks
    ):
        parser.error(
            "Lookbacks must be unique."
        )

    if any(
        hours < 6
        for hours in args.lookbacks
    ):
        parser.error(
            "Lookbacks must be at least 6h."
        )

    if args.folds < 2:
        parser.error(
            "Need at least two folds."
        )

    if not (
        0 < args.holdout_fraction < 0.5
    ):
        parser.error(
            "Holdout fraction must be "
            "between 0 and 0.5."
        )

    if any(
        not np.isfinite(alpha)
        or alpha <= 0
        for alpha in args.alphas
    ):
        parser.error(
            "All alpha values must be "
            "positive and finite."
        )

    # Read all currently available observations.
    observations = load_observations(
        args.jsonl,
        args.old_json,
    )

    # Run the same experiment separately for both horizons.
    for horizon in args.horizons:

        run_horizon(
            observations,
            horizon,
            args,
        )


if __name__ == "__main__":
    main()
