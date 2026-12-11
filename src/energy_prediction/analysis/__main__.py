"""Run the full exploratory analysis, print it, and save CSVs plus a Markdown summary.

uv run python -m energy_prediction.analysis [--out report/eda] [--no-save]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from energy_prediction.analysis import (
    profile,
    residuals,
    seasonality,
    temperature_slopes,
    weather,
)
from energy_prediction.analysis.loaders import (
    FORECASTS_FILE,
    OBSERVATIONS_FILE,
    load_demand,
    load_forecasts,
)
from energy_prediction.config import ROOT
from energy_prediction.ridge.features import BUILDING_BLOCKS


def markdown_table(frame: pd.DataFrame, digits: int = 2) -> str:
    """Render a DataFrame as a GitHub Markdown table (no tabulate dependency)."""
    frame = (
        frame.reset_index()
        if frame.index.name or not isinstance(frame.index, pd.RangeIndex)
        else frame
    )
    rounded = frame.round(digits) if digits is not None else frame
    header = "| " + " | ".join(map(str, rounded.columns)) + " |"
    rule = "|" + "|".join("---" for _ in rounded.columns) + "|"
    body = [
        "| " + " | ".join(map(str, row)) + " |"
        for row in rounded.itertuples(index=False)
    ]
    return "\n".join([header, rule, *body])


def build_tables(
    observations: Path = OBSERVATIONS_FILE, forecasts_path: Path = FORECASTS_FILE
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Compute every analysis table. Returns (title -> table, forecast parse warnings)."""
    demand = load_demand(observations)
    forecasts = load_forecasts(forecasts_path)
    fit_summary, _ = residuals.profile_temperature_fit(demand)
    slopes = temperature_slopes.hourly_temperature_slopes(demand)

    tables = {
        "coverage": profile.coverage(demand),
        "describe": profile.describe(demand),
        "daily_means": profile.daily_means(demand),
        "weekday_weekend": profile.weekday_weekend(demand),
        "hourly_profile": profile.hourly_profile(demand),
        "autocorrelation": seasonality.autocorrelations(demand),
        "dst_ramp_check": seasonality.ramp_hours(demand),
        "temperature_correlation": weather.temperature_correlation(demand).to_frame(),
        "daily_temperature_response": weather.daily_temperature_response(demand),
        "forecast_summary": weather.forecast_summary(forecasts.table),
        "forecast_error": weather.forecast_error(forecasts.table, demand),
        "profile_temperature_fit": fit_summary,
        "temperature_slope_by_hour": temperature_slopes.slope_matrix(slopes, "all"),
        "temperature_slope_by_hour_weekday": temperature_slopes.slope_matrix(
            slopes, "weekday"
        ),
        "temperature_slope_by_hour_weekend": temperature_slopes.slope_matrix(
            slopes, "weekend"
        ),
        "temperature_slope_by_block": temperature_slopes.block_slopes(
            demand, BUILDING_BLOCKS
        ),
    }
    return tables, forecasts.skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "report" / "eda")
    parser.add_argument("--no-save", action="store_true", help="print only")
    args = parser.parse_args()

    tables, skipped = build_tables()

    pd.set_option("display.width", 140)
    if skipped:
        print(f"WARNING: skipped {len(skipped)} malformed forecast entries:")
        for item in skipped:
            print("  ", item)
    for name, table in tables.items():
        print(f"\n== {name} ==")
        print(table.round(2).to_string())

    if args.no_save:
        return
    csv_dir = args.out / "outputs"
    csv_dir.mkdir(parents=True, exist_ok=True)
    sections = ["# Exploratory analysis\n"]
    if skipped:
        sections.append(
            "**Skipped forecast entries:**\n\n"
            + "\n".join(f"- {s}" for s in skipped)
            + "\n"
        )
    for name, table in tables.items():
        table.to_csv(csv_dir / f"{name}.csv")
        sections.append(
            f"## {name.replace('_', ' ').capitalize()}\n\n{markdown_table(table)}\n"
        )
    (args.out / "summary.md").write_text("\n".join(sections), encoding="utf-8")
    print(f"\nSaved {len(tables)} CSVs to {csv_dir} and summary.md to {args.out}")


if __name__ == "__main__":
    main()
