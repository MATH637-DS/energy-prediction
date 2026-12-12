"""Does a longer temperature memory help Ridge? Paired backtest of window variants.

    uv run python -m energy_prediction.model_evaluation.compare_temp_memory [--out report/modeling/temp_memory]

Variants add a ``temp_long_{w}h`` column (``long_temperature`` below) to the
current features:
- A, "old forecast": one forecast snapshot collected by the window start
- B, "observed + latest": measured temperature for hours published by the
  cutoff, the newest forecast for the rest

Every variant is scored on the same rows (origins where all variants have every
input) and therefore the same CV folds, so per-fold differences are paired.

Writes folds.csv, summary.csv and two figures to ``--out``.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.analysis.plots import (
    INK_2,
    PRIMARY,
    SECONDARY,
    TITLES,
    apply_style,
    finish,
)
from energy_prediction.config import ROOT
from energy_prediction.model_evaluation.model_plots import plt, table_figure
from energy_prediction.ridge.features import (
    HORIZONS,
    MIN_COVERAGE,
    build_features,
    forecast_at,
    forecast_origins,
    forecast_series,
    latest_snapshot,
)
from energy_prediction.ridge.modeling import backtest, ridge_model, training_rows

BASE = "current"
# name -> (window hours, source); None = today's features
VARIANTS: dict[str, tuple[int, str] | None] = {
    BASE: None,
    "A 12h": (12, "old_forecast"),
    "A 24h": (24, "old_forecast"),
    "B 12h": (12, "observed"),
    "B 24h": (24, "observed"),
}
LABELS = {
    "A 12h": "A · old forecast, 12 h",
    "A 24h": "A · old forecast, 24 h",
    "B 12h": "B · observed + latest, 12 h",
    "B 24h": "B · observed + latest, 24 h",
}
# Categorical slots 1-4 in fixed order (reference palette, light mode).
COLORS = {"A 12h": PRIMARY, "A 24h": SECONDARY, "B 12h": "#00b894", "B 24h": "#f2a600"}


def long_temperature(demand, forecasts, table, hours, source):
    """Mean temperature over the ``hours`` hours before each target in ``table``.

    source "old_forecast": the newest snapshot collected by the window start
    (or by the cutoff, if that is earlier). source "observed": measured
    temperature where published by the cutoff, else the latest forecast.
    NaN where fewer than MIN_COVERAGE of the hours have a value.
    """
    target = pd.DatetimeIndex(table["target_time"])
    cutoff = pd.DatetimeIndex(table["cutoff"])
    temps = forecast_series(forecasts)
    times = [target - pd.Timedelta(hours=k) for k in range(1, hours + 1)]
    if source == "old_forecast":
        start = target - pd.Timedelta(hours=hours)
        old = latest_snapshot(temps, cutoff.where(cutoff <= start, start))
        columns = [forecast_at(temps, old, t) for t in times]
    elif source == "observed":
        snapshot = latest_snapshot(temps, cutoff)
        columns = []
        for t in times:
            observed = demand["temperature_c"].reindex(t).to_numpy(dtype=float)
            pub = demand["published_at"].reindex(t)
            known = pub.notna().to_numpy() & (pub.to_numpy() <= cutoff.to_numpy())
            use = known & ~np.isnan(observed)
            columns.append(np.where(use, observed, forecast_at(temps, snapshot, t)))
    else:
        raise ValueError(f"unknown source {source!r}")
    window = np.column_stack(columns)
    enough = np.isfinite(window).mean(axis=1) >= MIN_COVERAGE
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.where(enough, np.nanmean(window, axis=1), np.nan)


def variant_table(demand, forecasts, building, horizon, origins, spec):
    """The feature table plus the variant's long-temperature column, if any."""
    table = build_features(demand, forecasts, building, horizon, origins)
    if spec is not None:
        hours, source = spec
        table[f"temp_long_{hours}h"] = long_temperature(
            demand, forecasts, table, hours, source
        )
    return table


def paired_backtest(
    demand: pd.DataFrame,
    forecasts: pd.DataFrame,
    n_splits: int = 5,
    test_days: int = 2,
) -> pd.DataFrame:
    """Ridge backtest per variant, building and horizon, on shared rows and folds."""
    origins = forecast_origins(demand)
    frames = []
    for b in BUILDINGS:
        for h in HORIZONS:
            tables = {
                name: training_rows(variant_table(demand, forecasts, b, h, origins, spec))
                for name, spec in VARIANTS.items()
            }
            common = set.intersection(*(set(t["origin"]) for t in tables.values()))
            for name, table in tables.items():
                shared = table[table["origin"].isin(common)].reset_index(drop=True)
                result = backtest(
                    shared,
                    models={"ridge": ridge_model()},
                    n_splits=n_splits,
                    test_days=test_days,
                )
                frames.append(result.assign(variant=name, building=b, horizon=h))
    results = pd.concat(frames, ignore_index=True)
    starts = results.groupby(["building", "horizon", "fold"])["test_start"].nunique()
    if (starts != 1).any():
        raise RuntimeError("variants were not scored on the same folds")
    return results


def with_deltas(results: pd.DataFrame) -> pd.DataFrame:
    """Add each fold's MAE / RMSE change relative to the current features."""
    keys = ["building", "horizon", "fold"]
    base = results[results["variant"] == BASE].set_index(keys)[["mae_kw", "rmse_kw"]]
    out = results.merge(base.add_suffix("_base"), left_on=keys, right_index=True)
    out["d_mae"] = out["mae_kw"] - out["mae_kw_base"]
    out["d_rmse"] = out["rmse_kw"] - out["rmse_kw_base"]
    return out


def summarize(deltas: pd.DataFrame) -> pd.DataFrame:
    """Per variant x building x horizon: mean MAE/RMSE, mean change, folds improved."""
    g = deltas.groupby(["variant", "building", "horizon"])
    return pd.DataFrame(
        {
            "mae_kw": g["mae_kw"].mean(),
            "rmse_kw": g["rmse_kw"].mean(),
            "d_mae": g["d_mae"].mean(),
            "d_mae_min": g["d_mae"].min(),
            "d_mae_max": g["d_mae"].max(),
            "d_rmse": g["d_rmse"].mean(),
            "folds_better": g["d_mae"].apply(lambda d: int((d < 0).sum())),
            "folds": g.size(),
        }
    ).reset_index()


def plot_deltas(summary: pd.DataFrame, path: Path) -> None:
    """Change in MAE vs the current features, per building, one panel per horizon."""
    variants = [v for v in VARIANTS if v != BASE]
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(10.8, 3.6), sharey=True)
    x = np.arange(len(BUILDINGS))
    width = 0.8 / len(variants)
    indexed = summary.set_index(["variant", "horizon", "building"]).sort_index()
    for ax, h in zip(axes, HORIZONS):
        for k, v in enumerate(variants):
            s = indexed.loc[(v, h)].reindex(BUILDINGS)
            pos = x + (k - (len(variants) - 1) / 2) * width
            mean = s["d_mae"].to_numpy()
            err = np.vstack([mean - s["d_mae_min"], s["d_mae_max"] - mean])
            ax.bar(pos, mean, width * 0.9, color=COLORS[v], label=LABELS[v])
            ax.errorbar(
                pos,
                mean,
                yerr=err,
                fmt="none",
                ecolor=INK_2,
                elinewidth=0.8,
                capsize=1.5,
            )
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(x, [TITLES[b] for b in BUILDINGS], rotation=20, ha="right")
        ax.set_title(f"{h}-hour horizon")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Change in MAE (kW)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, -0.08),
    )
    finish(
        fig,
        "Does a longer temperature memory help?",
        "Change in Ridge MAE vs the current features (below 0 = better), paired on the same CV folds; "
        "whiskers span the best and worst fold.",
        path,
    )


def plot_table(summary: pd.DataFrame, path: Path) -> None:
    """MAE of every variant; the best per row in bold."""
    wide = summary.pivot_table(
        index=["building", "horizon"], columns="variant", values="mae_kw"
    )[list(VARIANTS)]
    wide = wide.reindex(pd.MultiIndex.from_product([BUILDINGS, HORIZONS]))
    cells, bold = [], set()
    for r, ((b, h), row) in enumerate(wide.iterrows(), start=1):
        cells.append([TITLES[b], f"{h} h", *[f"{v:.2f}" for v in row]])
        bold.add((r, 2 + int(np.argmin(row.to_numpy()))))
    table_figure(
        cells,
        ["Building", "Horizon", "Current", *[v for v in VARIANTS if v != BASE]],
        [0.2, 0.1, 0.14, 0.14, 0.14, 0.14, 0.14],
        "Ridge MAE (kW) by temperature-memory variant",
        "A = one old forecast for the whole window; B = observed temperature where known, latest "
        "forecast after. Bold = lowest in the row.",
        path,
        bold=bold,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=ROOT / "report" / "modeling" / "temp_memory"
    )
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--test-days", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    loaded = load_forecasts()
    if loaded.skipped:
        print(f"WARNING: skipped {len(loaded.skipped)} malformed forecast entries")
    results = paired_backtest(
        load_demand(), loaded.table, args.splits, args.test_days
    )
    deltas = with_deltas(results)
    summary = summarize(deltas)
    deltas.to_csv(args.out / "folds.csv", index=False)
    summary.round(3).to_csv(args.out / "summary.csv", index=False)

    pooled = deltas.groupby(["horizon", "variant"])[
        ["mae_kw", "d_mae", "d_rmse"]
    ].mean()
    pd.set_option("display.width", 140)
    print("Mean over buildings and folds:")
    print(pooled.round(2).to_string())

    apply_style()
    plot_deltas(summary, args.out / "01_mae_change.png")
    plot_table(summary, args.out / "02_mae_table.png")


if __name__ == "__main__":
    main()
