"""Figures for the exploratory analysis, saved as PNGs for the report and slides.

    uv run python -m energy_prediction.analysis.plots [--out report/eda/figures]

Layout convention: buildings are always separate panels (named in the panel
title). Within a panel, colour encodes the comparison (e.g. weekday vs weekend)
with the same two colours in every figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from energy_prediction.analysis import (  # noqa: E402
    residuals,
    seasonality,
    temperature_slopes,
    weather,
)
from energy_prediction.analysis.loaders import (  # noqa: E402
    BUILDINGS,
    STEPS_PER_HOUR,
    load_demand,
    load_forecasts,
    regular_grid,
    to_local,
)
from energy_prediction.config import ROOT  # noqa: E402

# Palette: validated categorical slots 1-2 plus neutral chrome (light mode).
PRIMARY = "#2a78d6"  # slot 1 (blue)
SECONDARY = "#eb6834"  # slot 2 (orange)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
LINE_W = 1.6
TITLES = {
    "classroom": "Gore Hall",
    "residence": "Brown Hall",
    "laboratory": "Building X",
    "recreation": "Lil Bob Gym",
    "library": "Morris Library",
}


def apply_style() -> None:
    """Recessive grid and axes, ink-coloured text, the chart surface as background."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK_2,
            "font.size": 9,
            "lines.linewidth": LINE_W,
            "figure.dpi": 150,
        }
    )


def panels(n: int = 5, cols: int = 3, height: float = 2.6) -> tuple[Figure, list[Axes]]:
    """A grid of small-multiple panels; unused slots are removed."""
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(3.6 * cols, height * rows), squeeze=False
    )
    flat = list(axes.flat)
    for ax in flat[n:]:
        ax.remove()
    return fig, flat[:n]


def label_ends(
    ax: Axes, ends: list[tuple[float, float, str]], min_gap: float = 0.09
) -> None:
    """Direct labels right of each line's last point, nudged apart so they never collide.

    ``min_gap`` is the minimum vertical spacing as a fraction of the y-range.
    """
    low, high = ax.get_ylim()
    gap = min_gap * (high - low)
    ordered = sorted(ends, key=lambda e: e[1])
    placed: list[float] = []
    for _, y, _ in ordered:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    overflow = placed[-1] - high if placed else 0
    if overflow > 0:  # pushed past the top: shift the whole stack down
        placed = [p - overflow for p in placed]
    for (x, _, text), y in zip(ordered, placed):
        ax.annotate(
            text,
            (x, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK_2,
        )


def finish(
    fig: Figure, title: str, subtitle: str, path: Path, legend: bool = False
) -> None:
    height = fig.get_figheight()
    fig.text(
        0.01,
        1 - 0.10 / height,
        title,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.01, 1 - 0.38 / height, subtitle, ha="left", va="top", fontsize=9, color=INK_2
    )
    if legend:
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper right",
            ncol=len(labels),
            bbox_to_anchor=(0.99, 1 - 0.02 / height),
        )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / height))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# --------------------------------------------------------------------------- figures


def plot_overview(demand: pd.DataFrame, path: Path) -> None:
    """Demand per building over the whole record, with temperature underneath (own axis)."""
    fig, axes = plt.subplots(6, 1, figsize=(10, 11), sharex=True)
    hourly = demand[BUILDINGS + ["temperature_c"]].resample("1h").mean()
    hourly.index = to_local(hourly.index)
    for ax, b in zip(axes, BUILDINGS):
        ax.plot(hourly.index, hourly[b], color=PRIMARY, linewidth=1.0)
        ax.set_title(TITLES[b])
        ax.set_ylabel("kW")
    axes[-1].plot(hourly.index, hourly["temperature_c"], color=INK_2, linewidth=1.0)
    axes[-1].set_title("Observed temperature")
    axes[-1].set_ylabel("°C")
    finish(
        fig,
        "Demand and temperature over the collection period",
        "Hourly means, local time. Cold spell from Nov 13 lifts demand at Brown Hall and Lil Bob Gym.",
        path,
    )


def plot_hourly_profile(demand: pd.DataFrame, path: Path) -> None:
    """Weekday vs weekend mean demand by local hour, one panel per building."""
    local = demand[BUILDINGS].copy()
    local.index = to_local(local.index)
    weekend = local.index.day_of_week >= 5
    fig, axes = panels()
    for ax, b in zip(axes, BUILDINGS):
        ends = []
        for mask, color, label in (
            (~weekend, PRIMARY, "Weekday"),
            (weekend, SECONDARY, "Weekend"),
        ):
            prof = local.loc[mask, b].groupby(local.index[mask].hour).mean()
            ax.plot(prof.index, prof.values, color=color, label=label)
            ends.append((prof.index[-1], prof.values[-1], label))
        label_ends(ax, ends)
        ax.set_title(TITLES[b])
        ax.set_xticks(range(0, 24, 6))
        ax.set_xlim(0, 27)
        ax.set_xlabel("Local hour")
        ax.set_ylabel("kW")
    finish(
        fig,
        "Daily schedule: mean demand by local hour",
        "Gore Hall and Morris Library follow class hours; Brown Hall and Lil Bob Gym rise on weekends.",
        path,
        legend=True,
    )


def plot_autocorrelation(
    demand: pd.DataFrame, path: Path, max_hours: int = 192
) -> None:
    """Autocorrelation curve per building; the forecast-relevant lags are marked."""
    grid = regular_grid(demand[BUILDINGS])
    lags = np.arange(1, max_hours + 1)
    fig, axes = panels()
    for ax, b in zip(axes, BUILDINGS):
        acf = [grid[b].autocorr(int(h * STEPS_PER_HOUR)) for h in lags]
        ax.plot(lags, acf, color=PRIMARY)
        marked = (6, 24, 168)
        ax.plot(
            marked,
            [acf[h - 1] for h in marked],
            "o",
            color=PRIMARY,
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
        )
        ax.text(
            0.98,
            0.04,
            "   ".join(f"{h}h: {acf[h - 1]:.2f}" for h in marked),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=INK,
        )
        ax.axhline(0, color=AXIS, linewidth=0.8)
        ax.set_title(TITLES[b])
        ax.set_xticks([0, 24, 48, 72, 96, 120, 144, 168, 192])
        ax.set_xlabel("Lag (hours)")
        ax.set_ylabel("Autocorrelation")
        ax.set_ylim(-1, 1.05)
    finish(
        fig,
        "Demand repeats daily and weekly, not over 6 hours",
        "Low correlation at a 6 h lag, peaks at 24 h and 168 h: forecast from schedule, not recent level.",
        path,
    )


def plot_dst_ramp(demand: pd.DataFrame, path: Path) -> None:
    """Weekday profile by UTC hour before vs after DST ended: a local schedule shifts one hour."""
    boundary = seasonality.DST_END_UTC
    weekday = demand[to_local(demand.index).day_of_week < 5]
    buildings = ("classroom", "library", "residence")
    fig, axes = panels(n=3, cols=3)
    for ax, b in zip(axes, buildings):
        for part, color, label in (
            (weekday[weekday.index < boundary], SECONDARY, "Before Nov 1 (EDT)"),
            (weekday[weekday.index >= boundary], PRIMARY, "After Nov 1 (EST)"),
        ):
            prof = part[b].groupby(part.index.hour).mean()
            ax.plot(prof.index, prof.values, color=color, label=label)
        ax.set_title(TITLES[b])
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("UTC hour")
        ax.set_ylabel("kW")
    finish(
        fig,
        "Schedules follow local time",
        "Weekday mean demand by UTC hour: the class-day ramp moves one UTC hour later after DST ends.",
        path,
        legend=True,
    )


def plot_temperature_response(demand: pd.DataFrame, path: Path) -> None:
    """Daily mean demand vs daily mean temperature with the OLS fit and its slope."""
    from energy_prediction.analysis.profile import daily_means

    daily = daily_means(demand)
    daily = daily[daily["coverage"] >= 0.9]
    fits = weather.daily_temperature_response(demand)
    x = daily["temperature_c"].to_numpy()
    xs = np.linspace(x.min(), x.max(), 50)
    fig, axes = panels()
    for ax, b in zip(axes, BUILDINGS):
        fit = fits.loc[b]
        ax.plot(
            xs,
            fit["intercept_kw"] + fit["slope_kw_per_c"] * xs,
            color=INK_2,
            linewidth=1.2,
        )
        ax.plot(
            x,
            daily[b],
            "o",
            color=PRIMARY,
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
        )
        ax.text(
            0.98,
            0.95,
            f"{fit['slope_kw_per_c']:+.1f} kW/°C\nR² {fit['r2']:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color=INK,
        )
        ax.set_title(TITLES[b])
        ax.set_xlabel("Daily mean temperature (°C)")
        ax.set_ylabel("Daily mean kW")
    finish(
        fig,
        "Colder days, more demand: heating drives Brown Hall and Lil Bob Gym",
        "One dot per complete local day; line is the least-squares fit.",
        path,
    )


def plot_forecast_error(
    forecasts: pd.DataFrame, demand: pd.DataFrame, path: Path
) -> None:
    """Weather-forecast MAE and bias by lead time, as two panels (no dual axis)."""
    leads = tuple(float(h) for h in range(1, 154))
    err = weather.forecast_error(forecasts, demand, leads).dropna()
    fig, (ax_mae, ax_bias) = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, column, title, unit in (
        (ax_mae, "mae_c", "Mean absolute error", "MAE (°C)"),
        (ax_bias, "bias_c", "Bias (forecast − observed)", "Bias (°C)"),
    ):
        ax.plot(err.index, err[column], color=PRIMARY)
        for h in (6, 24):
            ax.axvline(h, color=AXIS, linewidth=0.8, linestyle="--")
        ax.text(
            0.98,
            0.04 if column == "mae_c" else 0.96,
            "   ".join(f"{h}h: {err.loc[float(h), column]:.2f}" for h in (6, 24)),
            transform=ax.transAxes,
            ha="right",
            va="bottom" if column == "mae_c" else "top",
            fontsize=8,
            color=INK,
        )
        ax.set_title(title)
        ax.set_xlabel("Lead time (hours)")
        ax.set_ylabel(unit)
        ax.set_xticks(range(0, 169, 24))
    ax_bias.axhline(0, color=AXIS, linewidth=0.8)
    finish(
        fig,
        "Temperature forecasts are usable out to several days",
        "Error vs observed (whole-°C) temperature; dashed lines mark the 6 h and 24 h submission horizons.",
        path,
    )


def plot_residuals(demand: pd.DataFrame, path: Path) -> None:
    """Residual size and residual autocorrelation after profile + temperature."""
    summary, _ = residuals.profile_temperature_fit(demand)
    names = [TITLES[b] for b in BUILDINGS]
    y = np.arange(len(BUILDINGS))
    fig, (ax_err, ax_acf) = plt.subplots(1, 2, figsize=(10, 3.4))

    h = 0.36
    for offset, column, color, label in (
        (-h / 2, "resid_mae_kw", PRIMARY, "Residual MAE"),
        (h / 2, "mean_abs_15min_step_kw", SECONDARY, "Mean |15-min change|"),
    ):
        values = summary.loc[BUILDINGS, column].to_numpy()
        ax_err.barh(
            y + offset,
            values,
            height=h,
            color=color,
            edgecolor=SURFACE,
            linewidth=1.5,
            label=label,
        )
        for yi, v in zip(y + offset, values):
            ax_err.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=7.5, color=INK_2)
    ax_err.set_yticks(y, names)
    ax_err.invert_yaxis()
    ax_err.set_xlabel("kW")
    ax_err.set_title("Leftover error vs noise scale")
    ax_err.grid(axis="y", visible=False)
    ax_err.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax_err.set_xlim(0, summary["resid_mae_kw"].max() * 1.15)

    lag_cols = [c for c in summary.columns if c.startswith("resid_acf_")]
    lag_labels = [c.removeprefix("resid_acf_") for c in lag_cols]
    matrix = summary.loc[BUILDINGS, lag_cols].to_numpy()
    image = ax_acf.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(matrix):
        ax_acf.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="#ffffff" if v > 0.55 else INK,
        )
    ax_acf.set_xticks(range(len(lag_labels)), lag_labels)
    ax_acf.set_yticks(y, names)
    ax_acf.set_xlabel("Residual lag")
    ax_acf.set_title("Residual autocorrelation")
    ax_acf.grid(False)
    fig.colorbar(image, ax=ax_acf, fraction=0.04, pad=0.02)
    finish(
        fig,
        "What a schedule + temperature model leaves behind",
        "In-sample fit of hour×day-type profile + linear temperature. 24 h residual correlation = missed structure.",
        path,
    )


def plot_temperature_slope_by_hour(demand: pd.DataFrame, path: Path) -> None:
    """Pooled slope of demand on temperature per local hour, with 95% CI and block means."""
    from energy_prediction.ridge.features import BUILDING_BLOCKS

    slopes = temperature_slopes.hourly_temperature_slopes(demand).xs(
        "all", level="day_type"
    )
    blocks = temperature_slopes.block_slopes(demand, BUILDING_BLOCKS)
    fig, axes = panels()
    for ax, b in zip(axes, BUILDINGS):
        s = slopes.loc[b]
        ax.fill_between(
            s.index, s["ci_low"], s["ci_high"], color=PRIMARY, alpha=0.18, linewidth=0
        )
        ax.plot(
            s.index,
            s["slope_kw_per_c"],
            color=PRIMARY,
            marker="o",
            markersize=3,
            label="Hourly slope (95% CI)",
        )
        for i, (_, row) in enumerate(blocks.loc[b].reset_index().iterrows()):
            ax.hlines(
                row["slope_kw_per_c"],
                row["first_hour"] - 0.5,
                row["last_hour"] + 0.5,
                color=INK_2,
                linewidth=1.2,
                linestyles="--",
                label="Model block slope" if i == 0 else None,
            )
        ax.set_title(TITLES[b])
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(-0.5, 23.5)
        ax.set_xlabel("Local hour")
        ax.set_ylabel("kW per °C")
    finish(
        fig,
        "Temperature sensitivity changes through the day",
        "Slope of hourly demand on temperature at each local hour (weekend intercept shift). Dashed: the model's per-building blocks.",
        path,
        legend=True,
    )


def plot_temperature_slope_by_day_type(demand: pd.DataFrame, path: Path) -> None:
    """Weekday vs weekend hourly temperature slopes."""
    slopes = temperature_slopes.hourly_temperature_slopes(demand)
    fig, axes = panels()
    for ax, b in zip(axes, BUILDINGS):
        for day_type, color, label in (
            ("weekday", PRIMARY, "Weekday"),
            ("weekend", SECONDARY, "Weekend"),
        ):
            s = slopes.loc[(b, day_type)]
            ax.fill_between(
                s.index, s["ci_low"], s["ci_high"], color=color, alpha=0.12, linewidth=0
            )
            ax.plot(s.index, s["slope_kw_per_c"], color=color, label=label)
        ax.set_title(TITLES[b])
        ax.set_xticks(range(0, 24, 3))
        ax.set_xlim(-0.5, 23.5)
        ax.set_xlabel("Local hour")
        ax.set_ylabel("kW per °C")
    finish(
        fig,
        "Do weekends need their own temperature slopes?",
        "Separate fits per day type; bands are 95% CIs (weekend bands are wider: fewer days).",
        path,
        legend=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "eda" / "figures")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="PREFIX",
        help="draw only figures whose file name starts with one of these, e.g. --only 08 09",
    )
    parser.add_argument(
        "--until",
        type=pd.Timestamp,
        default=None,
        help="drop readings and forecasts after this UTC time, e.g. 2026-11-20T17:00Z",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    apply_style()
    demand = load_demand()
    forecasts = load_forecasts()
    if args.until is not None:
        demand = demand[demand.index <= args.until]
        forecasts.table = forecasts.table[forecasts.table["received_at"] <= args.until]
    if forecasts.skipped:
        print(f"WARNING: skipped {len(forecasts.skipped)} malformed forecast entries")

    figures = {
        "01_overview": lambda p: plot_overview(demand, p),
        "02_hourly_profile": lambda p: plot_hourly_profile(demand, p),
        "03_autocorrelation": lambda p: plot_autocorrelation(demand, p),
        "04_dst_ramp": lambda p: plot_dst_ramp(demand, p),
        "05_temperature_response": lambda p: plot_temperature_response(demand, p),
        "06_forecast_error": lambda p: plot_forecast_error(forecasts.table, demand, p),
        "07_residuals": lambda p: plot_residuals(demand, p),
        "08_temperature_slope_by_hour": lambda p: plot_temperature_slope_by_hour(
            demand, p
        ),
        "09_temperature_slope_by_day_type": lambda p: (
            plot_temperature_slope_by_day_type(demand, p)
        ),
    }
    for name, draw in figures.items():
        if args.only and not any(name.startswith(prefix) for prefix in args.only):
            continue
        draw(args.out / f"{name}.png")


if __name__ == "__main__":
    main()
