"""Figures for the Ridge model: feature covariance and backtest accuracy.

    uv run python -m energy_prediction.model_evaluation.model_plots [--out report/modeling] [--splits 5] [--test-days 2]

Writes to ``--out``:
- figures/01_feature_covariance_6h.png, 02_feature_covariance_24h.png
- figures/03_ridge_accuracy.png          mean MAE / RMSE per building x horizon
- figures/04_ridge_accuracy_by_fold.png  MAE of each CV test window over time
- figures/05_accuracy_table.png          the MAE / RMSE numbers as a table
- backtest_folds.csv, backtest_summary.csv

Covariance uses the rows the model actually trains on (``training_rows``).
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


def summarize_folds(results: pd.DataFrame) -> pd.DataFrame:
    """Mean / min / max over folds per (building, horizon, model)."""
    stats = results.groupby(["building", "horizon", "model"])[["mae_kw", "rmse_kw"]]
    summary = stats.agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


# --------------------------------------------------------------------------- figures


def _cell_text(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 10 else f"{value:.1f}"


def _heatmap(ax: Axes, cov: pd.DataFrame, show_ylabels: bool) -> None:
    limit = float(np.nanmax(np.abs(cov.to_numpy()))) or 1.0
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
                _cell_text(value),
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
    args = parser.parse_args()
    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    apply_style()
    loaded = load_forecasts()
    if loaded.skipped:
        print(f"WARNING: skipped {len(loaded.skipped)} malformed forecast entries")
    demand, forecasts = load_demand(), loaded.table
    origins = forecast_origins(demand)

    for k, h in enumerate(HORIZONS, start=1):
        tables = {b: build_features(demand, forecasts, b, h, origins) for b in BUILDINGS}
        plot_feature_covariance(
            tables, h, figures / f"{k:02d}_feature_covariance_{h}h.png"
        )

    results = backtest_all(demand, forecasts, n_splits=args.splits, test_days=args.test_days)
    summary = summarize_folds(results)
    results.to_csv(args.out / "backtest_folds.csv", index=False)
    summary.round(3).to_csv(args.out / "backtest_summary.csv", index=False)
    plot_ridge_accuracy(summary, figures / "03_ridge_accuracy.png")
    plot_ridge_accuracy_by_fold(results, figures / "04_ridge_accuracy_by_fold.png")
    plot_accuracy_table(summary, figures / "05_accuracy_table.png")


if __name__ == "__main__":
    main()
