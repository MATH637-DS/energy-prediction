"""Figures for the Ridge model: feature correlation and backtest accuracy.

    uv run python -m energy_prediction.model_evaluation.model_plots [--out report/modeling] [--splits 5] [--test-days 2] [--until 2026-12-01T21:45Z]

Writes to ``--out``:
- figures/01_feature_correlation_6h.png, 02_feature_correlation_24h.png
- figures/03_ridge_accuracy.png          mean MAE / RMSE per building x horizon
- figures/04_ridge_accuracy_by_fold.png  MAE of each CV test window over time
- figures/05_accuracy_table.png          the MAE / RMSE numbers as a table
- figures/06_cv_splits.png              training and test spans of each backtest period
- backtest_folds.csv, backtest_summary.csv
- backtest_periods.csv                  per test period: mean MAE of each model and the
                                        week-over-week temperature change

Correlation uses the rows the model actually trains on (``training_rows``).
``--until`` drops observations and forecasts after that UTC time, so the
figures can be rebuilt on the same data the report used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

from energy_prediction.analysis.loaders import (  # noqa: E402
    BUILDINGS,
    load_demand,
    load_forecasts,
)
from energy_prediction.analysis.plots import (  # noqa: E402
    GRID,
    INK,
    INK_2,
    PRIMARY,
    SECONDARY,
    TITLES,
    apply_style,
    finish,
    panels,
)
from energy_prediction.config import ROOT  # noqa: E402
from energy_prediction.ridge.features import (  # noqa: E402
    HORIZONS,
    build_features,
    forecast_origins,
)
from energy_prediction.ridge.modeling import (  # noqa: E402
    LAG_COLUMNS,
    TARGET,
    backtest_all,
    temperature_columns,
    training_rows,
)

# Diverging pair (reference palette): red <- gray -> blue.
NEGATIVE = "#ec4647"
MIDPOINT = "#efefef"
POSITIVE = "#257de0"
DIVERGING = LinearSegmentedColormap.from_list("cov", [NEGATIVE, MIDPOINT, POSITIVE])
BASELINE = "#3d3c39"  # neutral ink for the seasonal-naive reference marks
HORIZON_COLORS = {6: PRIMARY, 24: SECONDARY}

SHORT_NAMES = {
    "temp_fc": "Temp fc",
    "demand_day_lag": "Day lag",
    "demand_week_lag": "Week lag",
    "demand_mean_24h": "24h mean",
    TARGET: "Target",
}


def short_name(column: str) -> str:
    if column.startswith("temp_fc_mean_"):
        return f"Temp fc {column.removeprefix('temp_fc_mean_')} mean"
    if column.startswith("temp_long_"):
        return f"Temp {column.removeprefix('temp_long_')} mean"
    return SHORT_NAMES.get(column, column)


# --------------------------------------------------------------------------- data


def covariance_columns(table: pd.DataFrame) -> list[str]:
    """Numeric model inputs plus the target, in a fixed reading order."""
    return [*temperature_columns(table), *LAG_COLUMNS, TARGET]


def feature_covariance(table: pd.DataFrame) -> pd.DataFrame:
    """Sample covariance of the model's numeric inputs and target over its training rows."""
    rows = training_rows(table)
    return rows[covariance_columns(table)].astype(float).cov()


def feature_correlation(table: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of the model's numeric inputs and target over its training rows."""
    rows = training_rows(table)
    return rows[covariance_columns(table)].astype(float).corr()


def summarize_folds(results: pd.DataFrame) -> pd.DataFrame:
    """Mean / min / max over folds per (building, horizon, model)."""
    stats = results.groupby(["building", "horizon", "model"])[["mae_kw", "rmse_kw"]]
    summary = stats.agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def week_over_week_change(demand: pd.DataFrame, start, end) -> float:
    """Mean |temperature - temperature one week earlier| over observations in [start, end]."""
    temp = demand["temperature_c"]
    now = temp.loc[start:end]
    week_ago = temp.shift(freq=pd.Timedelta(days=7)).reindex(now.index)
    return float((now - week_ago).abs().mean())


def summarize_periods(results: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    """One row per test period: MAE of each model averaged over buildings and
    horizons, and how far the target-hour temperature moved from a week earlier
    (the change the weekly baseline cannot follow), averaged over the horizons."""
    rows = []
    for fold, g in results.groupby("fold"):
        spans = g.drop_duplicates("horizon")
        mae = g.groupby("model")["mae_kw"].mean()
        rows.append(
            {
                "period": fold + 1,
                "target_start": spans["target_start"].min(),
                "target_end": spans["target_end"].max(),
                "temp_change_c": np.mean(
                    [
                        week_over_week_change(demand, s, e)
                        for s, e in zip(spans["target_start"], spans["target_end"])
                    ]
                ),
                "baseline_bias_kw": g.loc[
                    g["model"] == "seasonal_naive", "bias_kw"
                ].mean(),
                **{f"{name}_mae_kw": value for name, value in mae.items()},
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures


def _cell_text(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 10 else f"{value:.1f}"


def _heatmap(
    ax: Axes, cov: pd.DataFrame, show_ylabels: bool, limit: float | None = None
) -> None:
    limit = limit or float(np.nanmax(np.abs(cov.to_numpy()))) or 1.0
    norm = Normalize(-limit, limit)
    ax.imshow(cov.to_numpy(), cmap=DIVERGING, norm=norm)
    labels = [short_name(c) for c in cov.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels if show_ylabels else [])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, row in enumerate(cov.to_numpy()):
        for j, value in enumerate(row):
            strong = abs(norm(value) - 0.5) > 0.3
            ax.text(
                j,
                i,
                f"{value:.2f}" if limit == 1.0 else _cell_text(value),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if strong else INK,
            )


def plot_feature_covariance(
    tables: dict[str, pd.DataFrame], horizon: int, path: Path
) -> None:
    """One covariance heatmap per building for one horizon."""
    fig, axes = panels(len(tables), height=3.6)
    for k, (ax, (building, table)) in enumerate(zip(axes, tables.items())):
        cov = feature_covariance(table)
        _heatmap(ax, cov, show_ylabels=k % 3 == 0)
        ax.set_title(f"{TITLES[building]} (n={len(training_rows(table))})")
    finish(
        fig,
        f"Feature covariance, {horizon}-hour horizon",
        "Raw units (°C², kW·°C, kW²), so demand cells dominate; colour is scaled per panel. "
        "Red = negative, blue = positive.",
        path,
    )


def plot_feature_correlation(
    tables: dict[str, pd.DataFrame], horizon: int, path: Path
) -> None:
    """One correlation heatmap per building for one horizon, on a shared -1..1 scale."""
    fig, axes = panels(len(tables), height=3.6)
    for k, (ax, (building, table)) in enumerate(zip(axes, tables.items())):
        _heatmap(ax, feature_correlation(table), show_ylabels=k % 3 == 0, limit=1.0)
        ax.set_title(f"{TITLES[building]} (n={len(training_rows(table))})")
    finish(
        fig,
        f"Feature correlation, {horizon}-hour horizon",
        "Pearson r over the training rows; one shared scale from -1 (red) to +1 (blue).",
        path,
    )


def truncate(
    demand: pd.DataFrame, forecasts: pd.DataFrame, until: pd.Timestamp | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop observations after ``until`` and forecasts received after it."""
    if until is None:
        return demand, forecasts
    return demand[demand.index <= until], forecasts[forecasts["received_at"] <= until]


def plot_cv_splits(
    folds: pd.DataFrame, first_origin: dict[int, pd.Timestamp], path: Path
) -> None:
    """Expanding-window backtest layout: training span, purge gap and test span
    of each fold, one panel per horizon, on forecast-origin time."""
    ridge = folds[folds["model"] == "ridge"]
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(10.8, 2.9), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        rows = (
            ridge[ridge["horizon"] == h]
            .drop_duplicates("fold")
            .sort_values("fold")
            .reset_index(drop=True)
        )
        starts = pd.to_datetime(rows["test_start"], utc=True)
        ends = [*starts.iloc[1:], starts.iloc[-1] + pd.Timedelta(days=2)]
        gap = pd.Timedelta(hours=h)
        for k, (start, end, n) in enumerate(zip(starts, ends, rows["train_rows"])):
            y = len(rows) - 1 - k
            train_end = start - gap
            ax.barh(
                y,
                train_end - first_origin[h],
                left=first_origin[h],
                height=0.55,
                color=INK_2,
                alpha=0.55,
            )
            ax.barh(y, end - start, left=start, height=0.55, color=PRIMARY)
            ax.text(
                first_origin[h] + pd.Timedelta(hours=6),
                y,
                f"{n} rows",
                va="center",
                ha="left",
                fontsize=7.5,
                color="white",
            )
        ax.set_yticks(
            range(len(rows)), [f"Period {k + 1}" for k in range(len(rows))][::-1]
        )
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))
        ax.set_title(f"{h}-hour horizon (gap = {h} h)")
        ax.grid(axis="y", visible=False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=INK_2, alpha=0.55),
        plt.Rectangle((0, 0), 1, 1, color=PRIMARY),
    ]
    fig.legend(
        handles,
        ["Training examples", "Test: 48 hourly forecasts"],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.1),
    )
    finish(
        fig,
        "Expanding-window backtest",
        "Each period trains on everything whose target was observed before its first "
        "forecast, then tests the next 48 hourly forecasts.",
        path,
    )


def plot_ridge_accuracy(summary: pd.DataFrame, path: Path) -> None:
    """MAE and RMSE per building, Ridge bars per horizon, seasonal-naive reference marks."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.4), sharey=True)
    x = np.arange(len(BUILDINGS))
    width = 0.36
    indexed = summary.set_index(["model", "horizon", "building"]).sort_index()
    for ax, metric, label in (
        (axes[0], "mae_kw", "MAE"),
        (axes[1], "rmse_kw", "RMSE"),
    ):
        for k, h in enumerate(HORIZONS):
            offset = (k - (len(HORIZONS) - 1) / 2) * width
            ridge = indexed.loc[("ridge", h)].reindex(BUILDINGS)
            naive = indexed.loc[("seasonal_naive", h)].reindex(BUILDINGS)
            mean = ridge[f"{metric}_mean"].to_numpy()
            err = np.vstack(
                [mean - ridge[f"{metric}_min"], ridge[f"{metric}_max"] - mean]
            )
            ax.bar(
                x + offset,
                mean,
                width * 0.92,  # small surface gap between adjacent bars
                color=HORIZON_COLORS[h],
                label=f"Ridge · {h} h",
            )
            ax.errorbar(
                x + offset,
                mean,
                yerr=err,
                fmt="none",
                ecolor=INK_2,
                elinewidth=1,
                capsize=2,
            )
            ax.scatter(
                x + offset,
                naive[f"{metric}_mean"],
                marker="_",
                s=160,
                linewidths=2,
                color=BASELINE,
                zorder=3,
                label="Seasonal naive (1 week ago)" if k == 0 else None,
            )
        ax.set_xticks(x, [TITLES[b] for b in BUILDINGS], rotation=20, ha="right")
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("kW")
    finish(
        fig,
        "Ridge accuracy by building and horizon",
        "Mean over expanding-window CV folds; whiskers span the best and worst fold. "
        "Dashes: seasonal-naive baseline on the same folds.",
        path,
        legend=True,
    )


def plot_ridge_accuracy_by_fold(results: pd.DataFrame, path: Path) -> None:
    """Ridge MAE of each CV test window, per building, one line per horizon."""
    ridge = results[results["model"] == "ridge"]
    fig, axes = panels()
    for ax, b in zip(axes, BUILDINGS):
        for h in HORIZONS:
            r = ridge[(ridge["building"] == b) & (ridge["horizon"] == h)]
            r = r.sort_values("test_start")
            # Align horizons on what was predicted: the first target of the window.
            ax.plot(
                r["test_start"] + pd.Timedelta(hours=h),
                r["mae_kw"],
                color=HORIZON_COLORS[h],
                marker="o",
                markersize=4,
                label=f"{h}-hour",
            )
        ax.set_title(TITLES[b])
        ax.set_ylabel("MAE (kW)")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", rotation=30)
    finish(
        fig,
        "Ridge error by test window",
        "MAE of each CV fold, plotted at the first target time of its test window (UTC).",
        path,
        legend=True,
    )


def accuracy_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean MAE / RMSE per building x horizon, Ridge and seasonal naive side by side."""
    wide = summary.pivot_table(
        index=["building", "horizon"],
        columns="model",
        values=["mae_kw_mean", "rmse_kw_mean"],
    )
    table = pd.DataFrame(
        {
            "Ridge MAE": wide[("mae_kw_mean", "ridge")],
            "Ridge RMSE": wide[("rmse_kw_mean", "ridge")],
            "Naive MAE": wide[("mae_kw_mean", "seasonal_naive")],
            "Naive RMSE": wide[("rmse_kw_mean", "seasonal_naive")],
        }
    )
    table["MAE cut"] = 1 - table["Ridge MAE"] / table["Naive MAE"]
    order = pd.MultiIndex.from_product([BUILDINGS, HORIZONS])
    return table.reindex(order.intersection(table.index, sort=False))


def plot_accuracy_table(summary: pd.DataFrame, path: Path) -> None:
    """The accuracy numbers as a figure-ready table."""
    table = accuracy_table(summary)
    cells = [
        [TITLES[b], f"{h} h"]
        + [f"{v:.1f}" for v in row[:4]]
        + [f"{row['MAE cut']:.0%}"]
        for (b, h), row in table.iterrows()
    ]
    columns = ["Building", "Horizon", *table.columns[:4], "MAE cut"]
    table_figure(
        cells,
        columns,
        [0.2, 0.1, 0.13, 0.13, 0.13, 0.13, 0.12],
        "Ridge vs seasonal-naive accuracy (kW)",
        "Mean over expanding-window CV folds; both models scored on the same test windows. "
        "MAE cut = 1 − Ridge MAE / naive MAE.",
        path,
    )


def table_figure(
    cells: list[list[str]],
    columns: list[str],
    widths: list[float],
    title: str,
    subtitle: str,
    path: Path,
    label_columns: int = 2,
    bold: set[tuple[int, int]] | None = None,
) -> None:
    """A building x horizon table as a figure.

    The first ``label_columns`` are left-aligned labels, the rest right-aligned
    numbers. Rows are banded in pairs (one band per building). ``bold`` holds
    (row, column) positions of body cells to emphasise, rows counted from 1.
    """
    fig, ax = plt.subplots(figsize=(8.4, 0.3 * (len(cells) + 1) + 0.8))
    ax.axis("off")
    grid = ax.table(
        cellText=cells, colLabels=columns, colWidths=widths, bbox=(0, 0, 1, 1)
    )
    grid.auto_set_font_size(False)
    grid.set_fontsize(9)
    for (r, c), cell in grid.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.PAD = 0.06
        label = c < label_columns
        text = cell.get_text()
        text.set_color(INK if r == 0 or label else INK_2)
        text.set_ha("left" if label else "right")
        cell._loc = "left" if label else "right"
        if r == 0 or (bold and (r, c) in bold):
            text.set_fontweight("bold")
            text.set_color(INK)
        if r > 0 and (r - 1) // len(HORIZONS) % 2 == 0:
            cell.set_facecolor("#f3f2ee")  # band each building's rows
    finish(fig, title, subtitle, path)


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "modeling")
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--test-days", type=int, default=2)
    parser.add_argument("--until", type=pd.Timestamp, default=None)
    args = parser.parse_args()
    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    apply_style()
    loaded = load_forecasts()
    if loaded.skipped:
        print(f"WARNING: skipped {len(loaded.skipped)} malformed forecast entries")
    demand, forecasts = truncate(load_demand(), loaded.table, args.until)
    origins = forecast_origins(demand)

    first_origin = {}
    for k, h in enumerate(HORIZONS, start=1):
        tables = {
            b: build_features(demand, forecasts, b, h, origins) for b in BUILDINGS
        }
        plot_feature_correlation(
            tables, h, figures / f"{k:02d}_feature_correlation_{h}h.png"
        )
        first_origin[h] = min(training_rows(t)["origin"].min() for t in tables.values())

    results = backtest_all(
        demand, forecasts, n_splits=args.splits, test_days=args.test_days
    )
    summary = summarize_folds(results)
    results.to_csv(args.out / "backtest_folds.csv", index=False)
    summary.round(3).to_csv(args.out / "backtest_summary.csv", index=False)
    periods = summarize_periods(results, demand)
    periods.round(3).to_csv(args.out / "backtest_periods.csv", index=False)
    plot_ridge_accuracy(summary, figures / "03_ridge_accuracy.png")
    plot_ridge_accuracy_by_fold(results, figures / "04_ridge_accuracy_by_fold.png")
    plot_accuracy_table(summary, figures / "05_accuracy_table.png")
    plot_cv_splits(results, first_origin, figures / "06_cv_splits.png")


if __name__ == "__main__":
    main()
