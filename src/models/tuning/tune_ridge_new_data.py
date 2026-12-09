
"""Tune Ridge regression using newly collected electricity observations.

Run from the repository root:

    uv run python -m src.models.tuning.tune_ridge_new_data --preview-only

    uv run python -m src.models.tuning.tune_ridge_new_data

Required packages:
    numpy, pandas, scikit-learn, joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

BUILDINGS = [
    "classroom",
    "residence",
    "laboratory",
    "recreation",
    "library",
]

DEMAND_COLS = [f"demand_kw.{b}" for b in BUILDINGS]

INPUT_COLS = DEMAND_COLS + [
    "weather.temperature_c",
    "is_stale",
]

INPUT_NAMES = BUILDINGS + [
    "temperature_c",
    "is_stale",
]

TARGET_COLS = [f"y_{b}" for b in BUILDINGS]

INTERVAL = pd.Timedelta(minutes=15)
SUBMISSION_OFFSET = pd.Timedelta(minutes=5)

LOCAL_TIMEZONE = "America/New_York"


# ============================================================
# 2. LOAD JSON AND JSONL OBSERVATIONS
# ============================================================

def records_from_payload(payload, source):
    """
    Accept an individual observation, an array of observations,
    or an envelope containing observations.
    """

    if isinstance(payload, list):
        values = payload

    elif isinstance(payload, dict) and "timestamp" in payload:
        values = [payload]

    elif isinstance(payload, dict):

        data = next(
            (
                payload[key]
                for key in (
                    "data",
                    "observations",
                    "observation",
                )
                if key in payload
            ),
            None,
        )

        if isinstance(data, list):
            values = data

        elif isinstance(data, dict) and "timestamp" in data:
            values = [data]

        else:
            raise ValueError(
                f"Unsupported observation envelope in {source}. "
                f"Keys: {list(payload)[:15]}"
            )

    else:
        raise ValueError(
            f"Expected JSON object or list in {source}"
        )

    if not all(
        isinstance(value, dict) and "timestamp" in value
        for value in values
    ):
        raise ValueError(
            f"Found records without timestamps in {source}"
        )

    return values


def read_jsonl(path):
    """Read newline-delimited JSON observations."""

    values = []

    with path.open("r", encoding="utf-8") as handle:

        for line_number, line in enumerate(
            handle,
            start=1,
        ):

            if not line.strip():
                continue

            try:
                payload = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} "
                    f"of {path}. If the server is writing "
                    "to this file, copy a complete snapshot first."
                ) from exc

            values.extend(
                records_from_payload(
                    payload,
                    f"{path}:{line_number}",
                )
            )

    return values


def load_observations(jsonl_path, old_json_path=None):
    """
    Load newly collected JSONL data.

    Optionally merge earlier observations.json data.
    Resolve duplicate timestamps using earliest publication.
    """

    if not jsonl_path.is_file():
        raise FileNotFoundError(
            f"New server observations not found: {jsonl_path}"
        )

    rows = []
    older_count = 0

    # Load earlier JSON observations if available.
    if (
        old_json_path is not None
        and old_json_path.is_file()
    ):

        with old_json_path.open(
            "r",
            encoding="utf-8",
        ) as handle:

            rows = records_from_payload(
                json.load(handle),
                str(old_json_path),
            )

        older_count = len(rows)

    # Load new server observations.
    new_rows = read_jsonl(jsonl_path)

    rows.extend(new_rows)

    if not rows:
        raise ValueError(
            "No observation records were found."
        )

    df = pd.json_normalize(rows)

    required = [
        "timestamp",
        "published_at",
        "weather.observed_at",
        "weather.received_at",
        "quality",
        "scorable",
    ] + DEMAND_COLS + [
        "weather.temperature_c",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Observation schema does not match the project. "
            f"Missing columns: {missing}. "
            f"Available fields: {list(df.columns)[:35]}"
        )

    # Convert all timestamps to UTC.
    for column in [
        "timestamp",
        "published_at",
        "weather.observed_at",
        "weather.received_at",
    ]:

        df[column] = pd.to_datetime(
            df[column],
            utc=True,
            errors="coerce",
        )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Missing or invalid observation timestamp."
        )

    if (
        df["timestamp"]
        != df["timestamp"].dt.floor("15min")
    ).any():
        raise ValueError(
            "Observation timestamps must follow "
            "the 15-minute grid."
        )

    # Convert demand and temperature to numeric.
    for column in DEMAND_COLS + [
        "weather.temperature_c",
    ]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Keep the earliest published record per timestamp.
    before = len(df)

    df = (
        df.sort_values(
            ["timestamp", "published_at"],
            na_position="last",
        )
        .drop_duplicates(
            "timestamp",
            keep="first",
        )
        .set_index("timestamp")
        .sort_index()
    )

    duplicate_count = before - len(df)

    if not df["quality"].isin(
        ["live", "stale"]
    ).all():
        raise ValueError(
            "Unexpected quality values."
        )

    if not df["scorable"].isin(
        [True, False]
    ).all():
        raise ValueError(
            "Unexpected scorable values."
        )

    df["is_stale"] = (
        df["quality"]
        .eq("stale")
        .astype(int)
    )

    print("\nOBSERVATION DATA")
    print("------------------------------")
    print("Old JSON records:", older_count)
    print("New JSONL records:", len(new_rows))
    print("Duplicate timestamps resolved:", duplicate_count)
    print("Unique timestamps:", len(df))
    print("First observation:", df.index.min())
    print("Last observation:", df.index.max())

    live_targets = (
        df["quality"].eq("live")
        & df["scorable"].eq(True)
    )

    print(
        "Live/scorable observations:",
        int(live_targets.sum()),
    )

    return df


# ============================================================
# 3. CALENDAR FEATURES
# ============================================================

def calendar_features(target_time):
    """
    Calendar information for the prediction target time.

    These features are known before prediction and therefore
    do not introduce future-observation leakage.
    """

    t = target_time.tz_convert(LOCAL_TIMEZONE)

    hour = t.hour + t.minute / 60.0
    weekday = t.dayofweek

    return {
        "x_target_hour_sin": float(
            np.sin(2 * np.pi * hour / 24)
        ),

        "x_target_hour_cos": float(
            np.cos(2 * np.pi * hour / 24)
        ),

        "x_target_dow_sin": float(
            np.sin(2 * np.pi * weekday / 7)
        ),

        "x_target_dow_cos": float(
            np.cos(2 * np.pi * weekday / 7)
        ),

        "x_target_weekend": float(
            weekday >= 5
        ),
    }


# ============================================================
# 4. PREPARE TRAINING PACKETS
# ============================================================

def prepare_packets(
    df,
    lookback_hours,
    horizon_hours,
    recipe,
):
    """
    Create historical input windows and future demand targets.

    Historical measurements retain 15-minute resolution.

    Recipes:
        lags
        calendar
        calendar_weekly
    """

    n_steps = 4 * lookback_hours

    horizon = pd.Timedelta(
        hours=horizon_hours
    )

    lag_cols = [
        f"x_{name}_lag_{lag_minutes}m"

        for lag_minutes in range(
            n_steps * 15,
            0,
            -15,
        )

        for name in INPUT_NAMES
    ]

    calendar_cols = list(
        calendar_features(
            pd.Timestamp(
                "2026-01-01",
                tz="UTC",
            )
        )
    )

    weekly_cols = [
        f"x_{building}_same_time_last_week"
        for building in BUILDINGS
    ]

    features = (
        lag_cols
        + (
            calendar_cols
            if recipe != "lags"
            else []
        )
        + (
            weekly_cols
            if recipe == "calendar_weekly"
            else []
        )
    )

    origin_start = (
        df.index.min()
        + pd.Timedelta(hours=lookback_hours)
    )

    origin_end = (
        df.index.max() - horizon
    )

    origins = pd.date_range(
        origin_start,
        origin_end,
        freq=INTERVAL,
    )

    rows = []

    skipped_history = 0
    skipped_target = 0
    skipped_weekly = 0

    for origin in origins:

        cutoff = origin - SUBMISSION_OFFSET

        target_time = origin + horizon

        # Use exactly the preceding lookback period.
        # Do not include the forecast origin itself.
        history_times = pd.date_range(
            end=origin - INTERVAL,
            periods=n_steps,
            freq=INTERVAL,
        )

        history = df.reindex(history_times)

        # Check that input observations were available
        # before the forecast submission deadline.
        valid_history = (
            history["published_at"].le(cutoff).all()
            and history["weather.observed_at"].le(cutoff).all()
            and history["weather.received_at"].le(cutoff).all()
        )

        if not valid_history:
            skipped_history += 1
            continue

        history_values = history[
            INPUT_COLS
        ].to_numpy(dtype=float)

        if not np.isfinite(
            history_values
        ).all():
            skipped_history += 1
            continue

        if target_time not in df.index:
            skipped_target += 1
            continue

        target = df.loc[target_time]

        y = target[
            DEMAND_COLS
        ].to_numpy(dtype=float)

        valid_target = (
            target["quality"] == "live"
            and target["scorable"] == True
            and pd.notna(
                target["published_at"]
            )
            and np.isfinite(y).all()
        )

        if not valid_target:
            skipped_target += 1
            continue

        # Optional same-time-last-week demand features.
        weekly = None

        if recipe == "calendar_weekly":

            weekly_time = (
                target_time
                - pd.Timedelta(days=7)
            )

            if weekly_time not in df.index:
                skipped_weekly += 1
                continue

            week_row = df.loc[weekly_time]

            weekly = week_row[
                DEMAND_COLS
            ].to_numpy(dtype=float)

            valid_weekly = (
                pd.notna(
                    week_row["published_at"]
                )
                and week_row["published_at"] <= cutoff
                and np.isfinite(weekly).all()
            )

            if not valid_weekly:
                skipped_weekly += 1
                continue

        record = {
            "origin_time": origin,
            "submission_time": cutoff,
            "target_time": target_time,
            "target_published_at": target[
                "published_at"
            ],
        }

        record.update(
            zip(
                lag_cols,
                history_values.flatten(),
            )
        )

        if recipe != "lags":
            record.update(
                calendar_features(target_time)
            )

        if weekly is not None:
            record.update(
                zip(weekly_cols, weekly)
            )

        record.update(
            zip(TARGET_COLS, y)
        )

        rows.append(record)

    if not rows:
        raise ValueError(
            f"No valid packets for horizon={horizon_hours}h, "
            f"lookback={lookback_hours}h, recipe={recipe}. "
            "Check data coverage and publication times."
        )

    packets = (
        pd.DataFrame.from_records(rows)
        .sort_values("origin_time")
        .reset_index(drop=True)
    )

    hourly_count = (
        packets["origin_time"].dt.minute == 0
    ).sum()

    print(
        f"  Lookback: {lookback_hours:>3}h | "
        f"Features: {recipe:<15} | "
        f"Packets: {len(packets):>5} | "
        f"Hourly: {hourly_count:>4}"
    )

    print(
        f"    Skipped history/target/week: "
        f"{skipped_history}/"
        f"{skipped_target}/"
        f"{skipped_weekly}"
    )

    return packets, features


# ============================================================
# 5. CHRONOLOGICAL CROSS-VALIDATION
# ============================================================

def selected_fold_data(
    packets,
    features,
    fold_val_origins,
):
    """Prepare one leakage-safe cross-validation fold."""

    cutoff = (
        fold_val_origins.min()
        - SUBMISSION_OFFSET
    )

    # Training targets must already have been published
    # before validation begins.
    train_mask = (
        packets["submission_time"].lt(cutoff)
        & packets["target_published_at"].le(cutoff)
    )

    val_mask = packets[
        "origin_time"
    ].isin(fold_val_origins)

    val = (
        packets.loc[val_mask]
        .sort_values("origin_time")
    )

    if (
        len(val) != len(fold_val_origins)
        or not np.array_equal(
            val["origin_time"].to_numpy(),
            fold_val_origins.to_numpy(),
        )
    ):
        raise ValueError(
            "Validation forecast origins do not match."
        )

    train = packets.loc[train_mask]

    if len(train) < 30:
        raise ValueError(
            f"Not enough training targets "
            f"published before {cutoff}: {len(train)}"
        )

    x_train = train[
        features
    ].to_numpy(dtype=float)

    x_val = val[
        features
    ].to_numpy(dtype=float)

    y_train = train[
        TARGET_COLS
    ].to_numpy(dtype=float)

    y_val = val[
        TARGET_COLS
    ].to_numpy(dtype=float)

    # Fit scaler on this fold's training observations only.
    scaler = StandardScaler().fit(
        x_train
    )

    return (
        scaler.transform(x_train),
        y_train,
        scaler.transform(x_val),
        y_val,
    )


# ============================================================
# 6. TUNE RIDGE REGULARIZATION
# ============================================================

def tune_candidate(
    packets,
    features,
    windows,
    alphas,
):
    """
    Test Ridge alpha values across chronological folds.

    Choose a separate alpha for each building based on
    its cross-validation MAE.
    """

    fold_errors = np.empty(
        (
            len(alphas),
            len(windows),
            len(BUILDINGS),
        ),
        dtype=float,
    )

    counts = []

    for fold_index, window in enumerate(windows):

        (
            x_fit,
            y_fit,
            x_val,
            y_val,
        ) = selected_fold_data(
            packets,
            features,
            window,
        )

        counts.append(
            (
                len(x_fit),
                len(x_val),
            )
        )

        for alpha_index, alpha in enumerate(alphas):

            model = Ridge(
                alpha=float(alpha),
                solver="cholesky",
            )

            model.fit(
                x_fit,
                y_fit,
            )

            predictions = model.predict(
                x_val
            )

            fold_errors[
                alpha_index,
                fold_index,
                :,
            ] = np.abs(
                y_val - predictions
            ).mean(axis=0)

    # Average errors across validation folds.
    mean_by_alpha_building = (
        fold_errors.mean(axis=1)
    )

    # Select best alpha independently for each building.
    best_indices = (
        mean_by_alpha_building.argmin(axis=0)
    )

    best_alphas = [
        float(alphas[index])
        for index in best_indices
    ]

    best_building_mae = (
        mean_by_alpha_building[
            best_indices,
            np.arange(len(BUILDINGS)),
        ]
    )

    overall_score = float(
        best_building_mae.mean()
    )

    # Store all individual fold results.
    records = [
        {
            "alpha": float(alpha),
            "fold": fold_index + 1,
            "building": building,
            "mae_kw": float(
                fold_errors[
                    alpha_index,
                    fold_index,
                    building_index,
                ]
            ),
        }

        for alpha_index, alpha in enumerate(alphas)
        for fold_index in range(len(windows))
        for building_index, building in enumerate(BUILDINGS)
    ]

    detail = pd.DataFrame(records)

    return (
        best_alphas,
        best_building_mae,
        overall_score,
        detail,
        counts,
    )


# ============================================================
# 7. FIT RIDGE MODELS
# ============================================================

def fit_grouped_ridge(
    train,
    features,
    alphas,
):
    """
    Fit Ridge using the selected alpha for each building.

    Buildings sharing an alpha are fitted together.
    """

    x_train = train[
        features
    ].to_numpy(dtype=float)

    targets = train[
        TARGET_COLS
    ].to_numpy(dtype=float)

    scaler = StandardScaler().fit(
        x_train
    )

    x_fit = scaler.transform(
        x_train
    )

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

    for alpha in sorted(set(alphas)):

        building_indices = [
            index
            for index, value in enumerate(alphas)
            if value == alpha
        ]

        model = Ridge(
            alpha=alpha,
            solver="cholesky",
        )

        model.fit(
            x_fit,
            targets[:, building_indices],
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

    return (
        scaler,
        coefficients,
        intercepts,
    )


def predict_ridge_bundle(
    bundle,
    feature_frame,
):
    """Generate predictions from a saved Ridge bundle."""

    features = bundle[
        "feature_columns"
    ]

    data = feature_frame.loc[
        :,
        features,
    ].to_numpy(dtype=float)

    scaled = bundle[
        "scaler"
    ].transform(data)

    predictions = (
        scaled @ bundle["coefficients"].T
        + bundle["intercepts"]
    )

    return predictions


# ============================================================
# 8. EVALUATE ON FINAL CHRONOLOGICAL HOLDOUT
# ============================================================

def train_evaluate_model(
    packets,
    features,
    alphas,
    holdout_origins,
):
    """
    Fit using earlier labeled observations.

    Evaluate on later hourly forecast origins that were
    not used for selecting hyperparameters.
    """

    cutoff = (
        holdout_origins.min()
        - SUBMISSION_OFFSET
    )

    train = packets.loc[
        packets["submission_time"].lt(cutoff)
        & packets["target_published_at"].le(cutoff)
    ]

    test = (
        packets.loc[
            packets["origin_time"].isin(
                holdout_origins
            )
        ]
        .sort_values("origin_time")
    )

    if len(test) != len(holdout_origins):
        raise ValueError(
            "Holdout timestamps do not match."
        )

    (
        scaler,
        coefficients,
        intercepts,
    ) = fit_grouped_ridge(
        train,
        features,
        alphas,
    )

    bundle = {
        "scaler": scaler,
        "coefficients": coefficients,
        "intercepts": intercepts,
        "feature_columns": features,
        "target_columns": TARGET_COLS,
        "buildings": BUILDINGS,

        "horizon_hours": int(
            (
                test["target_time"]
                - test["origin_time"]
            ).iloc[0]
            / pd.Timedelta(hours=1)
        ),

        "lookback_hours": (
            len(
                [
                    column
                    for column in features
                    if "_lag_" in column
                ]
            )
            // (4 * len(INPUT_NAMES))
        ),

        "alphas_by_building": dict(
            zip(BUILDINGS, alphas)
        ),

        "training_cutoff_utc": str(cutoff),

        "last_training_origin_utc": str(
            train["origin_time"].max()
        ),

        "train_packet_count": len(train),

        "test_hourly_count": len(test),

        "holdout_start_utc": str(
            test["origin_time"].min()
        ),

        "holdout_end_utc": str(
            test["origin_time"].max()
        ),
    }

    actual = test[
        TARGET_COLS
    ].to_numpy(dtype=float)

    predictions = predict_ridge_bundle(
        bundle,
        test,
    )

    errors = predictions - actual

    absolute_errors = np.abs(errors)

    rmse = np.sqrt(
        (errors ** 2).mean(axis=0)
    )

    metrics = pd.DataFrame({
        "building": BUILDINGS,
        "alpha": alphas,
        "holdout_mae_kw": absolute_errors.mean(axis=0),
        "holdout_rmse_kw": rmse,
    })

    # Add overall average across all buildings.
    metrics.loc[len(metrics)] = [
        "ALL",
        np.nan,
        float(absolute_errors.mean()),
        float(
            np.sqrt(
                (errors ** 2).mean()
            )
        ),
    ]

    return metrics, bundle


# ============================================================
# 9. REFIT SELECTED MODEL FOR FUTURE PREDICTIONS
# ============================================================

def refit_for_production(
    packets,
    features,
    alphas,
    holdout_bundle,
):
    """
    Refit selected Ridge configuration on all available
    finalized labeled observations.

    Holdout metrics remain associated with the earlier
    pre-refit evaluation model.
    """

    (
        scaler,
        coefficients,
        intercepts,
    ) = fit_grouped_ridge(
        packets,
        features,
        alphas,
    )

    production_bundle = dict(
        holdout_bundle
    )

    production_bundle.update({
        "scaler": scaler,
        "coefficients": coefficients,
        "intercepts": intercepts,

        "train_packet_count": len(packets),

        "last_training_origin_utc": str(
            packets["origin_time"].max()
        ),

        "refit_on_all_available_labels": True,

        "holdout_evaluation_is_from_pre_refit_model": True,
    })

    return production_bundle


# ============================================================
# 10. RUN TUNING FOR ONE FORECAST HORIZON
# ============================================================

def run_horizon(
    df,
    horizon_hours,
    args,
):

    print("\n" + "=" * 65)
    print(
        f"FORECAST HORIZON: {horizon_hours} HOURS"
    )
    print("=" * 65)

    candidates = {}

    # Generate lookback/feature combinations.
    for lookback in args.lookbacks:

        for recipe in args.features:

            packets, feature_cols = prepare_packets(
                df,
                lookback,
                horizon_hours,
                recipe,
            )

            candidates[
                (lookback, recipe)
            ] = (
                packets,
                feature_cols,
            )

    # Determine common forecast origins for all candidates.
    common_origins = set.intersection(
        *(
            set(packets["origin_time"])
            for packets, _ in candidates.values()
        )
    )

    common_hourly = pd.DatetimeIndex(
        sorted(
            timestamp
            for timestamp in common_origins
            if timestamp.minute == 0
        )
    )

    # Reserve the newest portion of the observations.
    n_holdout = max(
        10,
        int(
            np.ceil(
                len(common_hourly)
                * args.holdout_fraction
            )
        ),
    )

    if (
        len(common_hourly) - n_holdout
        < (args.folds + 1) * 10
    ):
        raise ValueError(
            f"Only {len(common_hourly)} common hourly origins. "
            "Reduce lookbacks/feature recipes or collect more data."
        )

    holdout_origins = common_hourly[
        -n_holdout:
    ]

    train_hourly = common_hourly[
        :-n_holdout
    ]

    splitter = TimeSeriesSplit(
        n_splits=args.folds
    )

    windows = [
        train_hourly[validation_indices]

        for _, validation_indices in splitter.split(
            train_hourly
        )
    ]

    print(
        "\nCommon hourly origins:",
        len(common_hourly),
    )

    print(
        "Final holdout forecast origins:",
        len(holdout_origins),
    )

    print(
        "Holdout period:",
        holdout_origins.min(),
        "through",
        holdout_origins.max(),
    )

    print("\nCross-validation periods:")

    for fold_number, window in enumerate(
        windows,
        start=1,
    ):
        print(
            f"  Fold {fold_number}: "
            f"{len(window)} predictions | "
            f"{window.min()} to {window.max()}"
        )

    # --------------------------------------------------------
    # Tune all candidate configurations.
    # --------------------------------------------------------

    result_rows = []
    cv_records = []

    for (
        lookback,
        recipe,
    ), (
        packets,
        features,
    ) in candidates.items():

        # Match training origins across configurations.
        packets = packets.loc[
            packets["origin_time"].isin(
                common_origins
            )
        ].copy()

        (
            alphas,
            per_building_mae,
            cv_mae,
            detail,
            counts,
        ) = tune_candidate(
            packets,
            features,
            windows,
            args.alphas,
        )

        detail.insert(
            0,
            "horizon_hours",
            horizon_hours,
        )

        detail.insert(
            1,
            "lookback_hours",
            lookback,
        )

        detail.insert(
            2,
            "recipe",
            recipe,
        )

        cv_records.append(
            detail
        )

        result_rows.append({
            "horizon_hours": horizon_hours,
            "lookback_hours": lookback,
            "recipe": recipe,
            "n_features": len(features),
            "mean_cv_mae_kw": cv_mae,

            **{
                f"alpha_{building}": alpha
                for building, alpha in zip(
                    BUILDINGS,
                    alphas,
                )
            },

            **{
                f"cv_mae_{building}": float(error)
                for building, error in zip(
                    BUILDINGS,
                    per_building_mae,
                )
            },
        })

        print(
            f"CV | lookback={lookback:>3}h | "
            f"{recipe:<15} | "
            f"MAE={cv_mae:>8.3f} kW | "
            f"features={len(features):>4} | "
            f"training packets={counts[-1][0]}"
        )

    # --------------------------------------------------------
    # Rank all configurations.
    # --------------------------------------------------------

    ranking = (
        pd.DataFrame(result_rows)
        .sort_values("mean_cv_mae_kw")
        .reset_index(drop=True)
    )

    print("\n" + "=" * 65)
    print("RIDGE CROSS-VALIDATION RANKING")
    print("=" * 65)

    print(
        ranking[
            [
                "lookback_hours",
                "recipe",
                "n_features",
                "mean_cv_mae_kw",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    winner = ranking.iloc[0]

    best_lookback = int(
        winner["lookback_hours"]
    )

    best_recipe = winner["recipe"]

    best_alphas = [
        float(
            winner[f"alpha_{building}"]
        )
        for building in BUILDINGS
    ]

    packets, features = candidates[
        (best_lookback, best_recipe)
    ]

    packets = packets.loc[
        packets["origin_time"].isin(
            common_origins
        )
    ].copy()

    # --------------------------------------------------------
    # Evaluate selected configuration on untouched holdout.
    # --------------------------------------------------------

    (
        holdout_metrics,
        bundle,
    ) = train_evaluate_model(
        packets,
        features,
        best_alphas,
        holdout_origins,
    )

    bundle["recipe"] = best_recipe

    bundle["cv_mae_kw"] = float(
        winner["mean_cv_mae_kw"]
    )

    print("\n" + "=" * 65)
    print("SELECTED RIDGE CONFIGURATION")
    print("=" * 65)

    print(
        "Historical lookback:",
        best_lookback,
        "hours",
    )

    print(
        "Feature recipe:",
        best_recipe,
    )

    print(
        "Input features:",
        len(features),
    )

    print("\nRegularization by building:")

    for building, alpha in zip(
        BUILDINGS,
        best_alphas,
    ):
        print(
            f"  {building:<12}: alpha={alpha:g}"
        )

    print(
        "\nCross-validation MAE:",
        f"{winner['mean_cv_mae_kw']:.4f} kW",
    )

    print("\n" + "=" * 65)
    print("FINAL CHRONOLOGICAL HOLDOUT")
    print("=" * 65)

    print(
        holdout_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    # --------------------------------------------------------
    # Save experiment reports.
    # --------------------------------------------------------

    output_dir = (
        ROOT
        / "report"
        / "modeling"
        / "ridge_new_data"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking_path = (
        output_dir
        / f"ridge_{horizon_hours}h_cv_ranking.csv"
    )

    folds_path = (
        output_dir
        / f"ridge_{horizon_hours}h_cv_folds.csv"
    )

    holdout_path = (
        output_dir
        / f"ridge_{horizon_hours}h_holdout.csv"
    )

    ranking.to_csv(
        ranking_path,
        index=False,
    )

    pd.concat(
        cv_records,
        ignore_index=True,
    ).to_csv(
        folds_path,
        index=False,
    )

    holdout_metrics.to_csv(
        holdout_path,
        index=False,
    )

    print(
        "\nReports saved in:",
        output_dir,
    )

    # --------------------------------------------------------
    # Save selected model without overwriting existing models.
    # --------------------------------------------------------

    if not args.no_save:

        artifact_dir = (
            ROOT
            / "artifacts"
            / "tuned"
        )

        artifact_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = (
            artifact_dir
            / (
                f"ridge_{horizon_hours}h_"
                f"lookback_{best_lookback}h_"
                f"{best_recipe}_newdata.joblib"
            )
        )

        if (
            path.exists()
            and not args.overwrite
        ):

            print(
                "\nExisting artifact preserved:",
                path,
            )

            print(
                "Use --overwrite only if you intend "
                "to replace that artifact."
            )

        else:

            production_bundle = refit_for_production(
                packets,
                features,
                best_alphas,
                bundle,
            )

            joblib.dump(
                production_bundle,
                path,
            )

            print(
                "\nModel saved:",
                path,
            )

            print(
                "Saved model was refit on all available "
                "finalized labeled observations."
            )

            print(
                "The printed holdout metrics belong "
                "to the pre-refit model."
            )


# ============================================================
# 11. COMMAND-LINE INTERFACE
# ============================================================

def main():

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
        help=(
            "Optional earlier JSON observations. "
            "Merged by timestamp; ignored if absent."
        ),
    )

    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[6, 24],
    )

    parser.add_argument(
        "--lookbacks",
        type=int,
        nargs="+",
        default=[24, 48, 96],
    )

    parser.add_argument(
        "--features",
        nargs="+",
        default=[
            "lags",
            "calendar",
            "calendar_weekly",
        ],
        choices=[
            "lags",
            "calendar",
            "calendar_weekly",
        ],
    )

    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[
            0.01,
            0.1,
            1,
            10,
            100,
            1000,
            10000,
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
        "--preview-only",
        action="store_true",
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validate arguments.
    # --------------------------------------------------------

    if (
        not args.horizons
        or any(
            horizon not in (6, 24)
            for horizon in args.horizons
        )
    ):
        parser.error(
            "Horizons must be 6 or 24 hours."
        )

    if (
        not args.lookbacks
        or any(
            lookback < 1
            for lookback in args.lookbacks
        )
    ):
        parser.error(
            "Lookbacks must be positive hours."
        )

    if (
        args.folds < 2
        or not (
            0 < args.holdout_fraction < 0.5
        )
    ):
        parser.error(
            "Need folds >= 2 and "
            "0 < holdout-fraction < 0.5."
        )

    if (
        not args.alphas
        or not all(
            np.isfinite(alpha) and alpha > 0
            for alpha in args.alphas
        )
    ):
        parser.error(
            "Alphas must be finite positive values."
        )

    # --------------------------------------------------------
    # Load observations.
    # --------------------------------------------------------

    df = load_observations(
        args.jsonl,
        args.old_json,
    )

    if args.preview_only:

        print(
            "\nPreview complete. "
            "No models trained or files modified."
        )

        return

    # --------------------------------------------------------
    # Tune each forecasting horizon.
    # --------------------------------------------------------

    for horizon in args.horizons:

        run_horizon(
            df,
            horizon,
            args,
        )


if __name__ == "__main__":
    main()
