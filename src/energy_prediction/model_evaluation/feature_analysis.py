"""Evidence for the feature set and the choice of Ridge, from the CV backtest.

    uv run python -m energy_prediction.model_evaluation.feature_analysis [--out report/modeling/feature_analysis]

Three paired comparisons. Every variant is scored on the same rows and CV folds
as the live model ("full"), so per-fold differences are paired:

1. ablation: build the model up one feature group at a time
   schedule -> + temperature (one slope) -> + per-block slopes -> + demand lags
2. blocks: one temperature slope vs the chosen per-building blocks vs 24 hourly
   slopes, all with lags
3. models: OLS vs Ridge vs Lasso on the full feature set, plus the Ridge
   penalties chosen and how much the coefficients move between folds

``--until`` drops observations and forecasts after that UTC time; the report's
numbers use ``--until 2026-12-01T21:45Z``.

Writes CSVs, figures and summary.md to ``--out``.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from energy_prediction.analysis.loaders import BUILDINGS, load_demand, load_forecasts
from energy_prediction.analysis.plots import (
    INK_2,
    MUTED,
    PRIMARY,
    SECONDARY,
    TITLES,
    apply_style,
    finish,
)
from energy_prediction.config import ROOT
from energy_prediction.model_evaluation.model_plots import plt, truncate
from energy_prediction.ridge.features import HORIZONS, build_features, forecast_origins
from energy_prediction.ridge.modeling import (
    TARGET,
    PurgedTimeSeriesSplit,
    RidgeFeatures,
    SeasonalNaive,
    training_rows,
)

ALPHAS = np.logspace(-2, 4, 25)  # same grid as ridge_model()
BASE = "full"

# Block layouts for the temperature slopes. None = the chosen per-building blocks.
ONE_BLOCK = (("all", 0),)
HOURLY_BLOCKS = tuple((f"h{h:02d}", h) for h in range(24))

COLORS = [PRIMARY, SECONDARY, "#00b894", "#f2a600"]


def ridge(temperature=True, lags=True):
    return make_pipeline(
        RidgeFeatures(temperature=temperature, lags=lags),
        StandardScaler(),
        RidgeCV(alphas=ALPHAS),
    )


def ols():
    return make_pipeline(RidgeFeatures(), StandardScaler(), LinearRegression())


def lasso():
    # Inner CV is time-ordered too, so the penalty is never chosen on future rows.
    return make_pipeline(
        RidgeFeatures(),
        StandardScaler(),
        LassoCV(cv=TimeSeriesSplit(5), max_iter=50_000),
    )


# variant name -> (block layout, model factory)
ABLATION = {
    "schedule only": (None, lambda: ridge(temperature=False, lags=False)),
    "+ temperature (1 slope)": (ONE_BLOCK, lambda: ridge(lags=False)),
    "+ per-block slopes": (None, lambda: ridge(lags=False)),
    BASE: (None, ridge),
}
BLOCKS = {
    "1 slope": (ONE_BLOCK, ridge),
    BASE: (None, ridge),
    "24 hourly slopes": (HOURLY_BLOCKS, ridge),
}
MODELS = {
    "seasonal naive": (None, SeasonalNaive),
    "OLS": (None, ols),
    "Lasso": (None, lasso),
    BASE: (None, ridge),
}


def tables_for(demand, forecasts, building, horizon, origins):
    """Training rows for each block layout. The layout only changes the ``block``
    column, so every layout keeps exactly the same rows."""
    out = {}
    for blocks in (None, ONE_BLOCK, HOURLY_BLOCKS):
        table = build_features(demand, forecasts, building, horizon, origins, blocks)
        out[blocks] = training_rows(table)
    origins_kept = [tuple(t["origin"]) for t in out.values()]
    if len(set(origins_kept)) != 1:
        raise RuntimeError("block layouts kept different rows")
    return out


def run_folds(tables, variants, n_splits=5, test_days=2):
    """Fit every variant on every fold. One record per (variant, fold), with the
    error, and for Ridge-type models the chosen alpha and coefficients."""
    first = next(iter(tables.values()))
    cv = PurgedTimeSeriesSplit(first, n_splits=n_splits, test_size=24 * test_days)
    y = first[TARGET].to_numpy()
    records = []
    for fold, (train, test) in enumerate(cv.split(first)):
        for name, (blocks, make) in variants.items():
            rows = tables[blocks]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model = clone(make()).fit(rows.iloc[train], y[train])
            error = model.predict(rows.iloc[test]) - y[test]
            record = {
                "variant": name,
                "fold": fold,
                "test_start": first["origin"].iloc[test[0]],
                "mae_kw": np.abs(error).mean(),
                "rmse_kw": np.sqrt(np.mean(error**2)),
            }
            if hasattr(model, "steps"):
                last = model.steps[-1][1]
                record["alpha"] = getattr(last, "alpha_", np.nan)
                record["n_inputs"] = len(last.coef_)
                record["n_nonzero"] = int(np.sum(np.abs(last.coef_) > 1e-8))
                names = model.steps[0][1].transform(rows.iloc[:1]).columns
                record["coef"] = dict(zip(names, last.coef_))
            records.append(record)
    return records


def run_all(demand, forecasts, n_splits=5, test_days=2):
    """All three comparisons for every building and horizon, stacked."""
    origins = forecast_origins(demand)
    variants = {**ABLATION, **BLOCKS, **MODELS}
    frames = []
    for b in BUILDINGS:
        for h in HORIZONS:
            tables = tables_for(demand, forecasts, b, h, origins)
            records = run_folds(tables, variants, n_splits, test_days)
            frames.append(pd.DataFrame(records).assign(building=b, horizon=h))
            print(f"  {b} {h}h done")
    return pd.concat(frames, ignore_index=True)


def with_deltas(results):
    """Each fold's MAE change relative to the full model on the same fold."""
    keys = ["building", "horizon", "fold"]
    base = results[results["variant"] == BASE].set_index(keys)["mae_kw"]
    out = results.join(base.rename("mae_base"), on=keys)
    out["d_mae"] = out["mae_kw"] - out["mae_base"]
    return out


def summarize(deltas, variants):
    """Per variant x building x horizon: mean MAE, mean change vs full, folds where
    the variant beat full."""
    d = deltas[deltas["variant"].isin(list(variants))]
    g = d.groupby(["variant", "building", "horizon"])
    return pd.DataFrame(
        {
            "mae_kw": g["mae_kw"].mean(),
            "mae_min": g["mae_kw"].min(),
            "mae_max": g["mae_kw"].max(),
            "d_mae": g["d_mae"].mean(),
            "d_min": g["d_mae"].min(),
            "d_max": g["d_mae"].max(),
            "folds_better": g["d_mae"].apply(lambda s: int((s < 0).sum())),
            "folds": g.size(),
        }
    ).reset_index()


def pooled(summary, variants):
    """Mean over buildings, one row per variant and horizon, in variant order."""
    p = summary.groupby(["variant", "horizon"]).agg(
        mae_kw=("mae_kw", "mean"),
        d_mae=("d_mae", "mean"),
        folds_better=("folds_better", "sum"),
        folds=("folds", "sum"),
    )
    order = pd.MultiIndex.from_product([list(variants), HORIZONS])
    return p.reindex(order).rename_axis(["variant", "horizon"]).reset_index()


def coefficient_spread(results, models=("OLS", BASE)):
    """How much each coefficient moves between folds: the standard deviation over
    folds of each (standardized) coefficient, then the median over coefficients."""
    rows = []
    for (b, h, v), g in results[results["variant"].isin(models)].groupby(
        ["building", "horizon", "variant"]
    ):
        coefs = pd.DataFrame(list(g["coef"]))
        rows.append(
            {
                "building": b,
                "horizon": h,
                "variant": v,
                "median_coef_sd": coefs.std().median(),
                "max_coef_sd": coefs.std().max(),
            }
        )
    return pd.DataFrame(rows)


def plot_variants(summary, variants, title, subtitle, path):
    """MAE per building for each variant, one panel per horizon, fold whiskers."""
    names = list(variants)
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(10.8, 3.8), sharey=True)
    x = np.arange(len(BUILDINGS))
    width = 0.8 / len(names)
    indexed = summary.set_index(["variant", "horizon", "building"]).sort_index()
    for ax, h in zip(axes, HORIZONS):
        for k, v in enumerate(names):
            s = indexed.loc[(v, h)].reindex(BUILDINGS)
            pos = x + (k - (len(names) - 1) / 2) * width
            mean = s["mae_kw"].to_numpy()
            err = np.vstack([mean - s["mae_min"], s["mae_max"] - mean])
            ax.bar(pos, mean, width * 0.9, color=COLORS[k % len(COLORS)], label=v)
            ax.errorbar(
                pos,
                mean,
                yerr=err,
                fmt="none",
                ecolor=INK_2,
                elinewidth=0.8,
                capsize=1.5,
            )
        ax.set_xticks(x, [TITLES[b] for b in BUILDINGS], rotation=20, ha="right")
        ax.set_title(f"{h}-hour horizon")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE (kW)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, -0.08),
    )
    finish(fig, title, subtitle, path)


def plot_model_deltas(summary, alphas, path):
    """OLS and Lasso MAE minus Ridge MAE on the same folds (one panel per horizon),
    and the penalty Ridge chose (right panel). Paired differences, because the
    three methods are too close to tell apart on an MAE scale."""
    others = ["OLS", "Lasso"]
    fig, axes = plt.subplots(
        1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1, 0.8]}
    )
    x = np.arange(len(BUILDINGS))
    width = 0.8 / len(others)
    indexed = summary.set_index(["variant", "horizon", "building"]).sort_index()
    labels = [TITLES[b] for b in BUILDINGS]
    for ax, h in zip(axes[:2], HORIZONS):
        for k, v in enumerate(others):
            s = indexed.loc[(v, h)].reindex(BUILDINGS)
            pos = x + (k - (len(others) - 1) / 2) * width
            mean = s["d_mae"].to_numpy()
            err = np.vstack([mean - s["d_min"], s["d_max"] - mean])
            ax.bar(pos, mean, width * 0.9, color=COLORS[k], label=f"{v} − Ridge")
            ax.errorbar(
                pos, mean, yerr=err, fmt="none", ecolor=INK_2, elinewidth=0.8, capsize=1.5
            )
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_xticks(x, labels, rotation=20, ha="right")
        ax.set_title(f"{h}-hour horizon")
        ax.grid(axis="x", visible=False)
    lo = min(a.get_ylim()[0] for a in axes[:2])
    hi = max(a.get_ylim()[1] for a in axes[:2])
    for a in axes[:2]:
        a.set_ylim(lo, hi)
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel("MAE difference (kW)\nabove 0 = worse than Ridge")

    ax = axes[2]
    med = alphas["median"].unstack("horizon").reindex(BUILDINGS)
    for k, h in enumerate(HORIZONS):
        pos = x + (k - 0.5) * 0.4
        ax.bar(pos, med[h], 0.36, color=[INK_2, "#b8b6ad"][k], label=f"{h} h")
    ax.set_yscale("log")
    ax.set_ylim(ALPHAS[0], ALPHAS[-1])
    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_title("Penalty Ridge chose (α)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, names, loc="lower center", ncol=len(names), bbox_to_anchor=(0.35, -0.08)
    )
    finish(
        fig,
        "OLS matches Ridge; Lasso is slightly worse",
        "Left: MAE difference from Ridge on the same CV folds (bars = mean, whiskers = best "
        "and worst fold). Right: median α over folds, on the grid's full range (log scale).",
        path,
    )


MODEL_MARKS = {  # variant -> (legend label, colour, marker)
    "seasonal naive": ("Weekly baseline", MUTED, "s"),
    "OLS": ("OLS", SECONDARY, "D"),
    BASE: ("Ridge", PRIMARY, "o"),
    "Lasso": ("Lasso", "#00b894", "^"),
}


def plot_model_mae(summary, path):
    """Mean MAE per building for the weekly baseline, OLS, Ridge and Lasso on the
    same folds: one panel per horizon, buildings as rows. Plain MAE, so the reader
    sees the three linear models stack up against the baseline."""
    fig, axes = plt.subplots(
        1, len(HORIZONS), figsize=(10.8, 3.4), sharey=True, sharex=True
    )
    indexed = summary.set_index(["variant", "horizon", "building"]).sort_index()
    y = np.arange(len(BUILDINGS))[::-1]
    offsets = np.linspace(-0.24, 0.24, len(MODEL_MARKS))
    for ax, h in zip(axes, HORIZONS):
        for off, (v, (label, color, marker)) in zip(offsets, MODEL_MARKS.items()):
            mae = indexed.loc[(v, h)].reindex(BUILDINGS)["mae_kw"].to_numpy()
            ax.scatter(
                mae,
                y + off,
                s=42,
                color=color,
                marker=marker,
                label=label,
                edgecolors="white",
                linewidths=1.2,
                zorder=3,
            )
        ax.set_yticks(y, [TITLES[b] for b in BUILDINGS])
        ax.set_xlim(0, None)
        ax.set_xlabel("MAE (kW)")
        ax.set_title(f"{h}-hour horizon")
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, -0.1),
    )
    finish(
        fig,
        "The three linear models are almost indistinguishable",
        "Mean MAE over the five test periods; every method scored on the same targets.",
        path,
    )


def markdown(frame, digits=2):
    frame = frame.round(digits)
    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = [
        "| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)
    ]
    return "\n".join([head, rule, *body])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=ROOT / "report" / "modeling" / "feature_analysis"
    )
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--test-days", type=int, default=2)
    parser.add_argument("--until", type=pd.Timestamp, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    loaded = load_forecasts()
    if loaded.skipped:
        print(f"WARNING: skipped {len(loaded.skipped)} malformed forecast entries")
    demand, forecasts = truncate(load_demand(), loaded.table, args.until)
    results = run_all(demand, forecasts, args.splits, args.test_days)
    starts = results.groupby(["building", "horizon", "fold"])["test_start"].nunique()
    if (starts != 1).any():
        raise RuntimeError("variants were not scored on the same folds")

    deltas = with_deltas(results)
    deltas.drop(columns="coef").to_csv(args.out / "folds.csv", index=False)

    sections = []
    for name, variants in [
        ("ablation", ABLATION),
        ("blocks", BLOCKS),
        ("models", MODELS),
    ]:
        summary = summarize(deltas, variants)
        summary.round(3).to_csv(args.out / f"{name}_summary.csv", index=False)
        sections.append((name, variants, summary, pooled(summary, variants)))

    ridge_fits = results[results["variant"] == BASE]
    alphas = ridge_fits.groupby(["building", "horizon"])["alpha"].agg(
        ["min", "median", "max"]
    )
    alphas.to_csv(args.out / "ridge_alphas.csv")
    spread = coefficient_spread(results)
    spread.round(3).to_csv(args.out / "coefficient_spread.csv", index=False)
    lasso_fits = results[results["variant"] == "Lasso"]
    sparsity = lasso_fits.groupby(["building", "horizon"])[
        ["n_nonzero", "n_inputs"]
    ].mean()

    lines = [
        "# Feature and model analysis",
        "",
        f"Data through {demand.index.max():%Y-%m-%d %H:%M} UTC. "
        f"{args.splits} expanding-window folds of {args.test_days} days. "
        "d_mae = MAE change vs the full Ridge model on the same fold (negative = better); "
        "folds_better counts folds (of 50 per horizon pooled) where the variant beat full.",
    ]
    for name, _, _, pool in sections:
        lines += ["", f"## {name} (mean over buildings)", "", markdown(pool)]
    lines += [
        "",
        "## Ridge penalties chosen (alpha, grid 1e-2 to 1e4)",
        "",
        markdown(alphas.reset_index(), 3),
        "",
        "## Coefficient spread across folds (standardized units)",
        "",
        markdown(
            spread.pivot_table(
                index=["building", "horizon"],
                columns="variant",
                values="median_coef_sd",
            ).reset_index(),
            3,
        ),
        "",
        "## Lasso: inputs kept (mean over folds)",
        "",
        markdown(sparsity.reset_index(), 1),
    ]
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    apply_style()
    by_name = {name: (variants, summary) for name, variants, summary, _ in sections}
    plot_variants(
        by_name["ablation"][1],
        ABLATION,
        "What each feature group adds",
        "Ridge MAE as feature groups are added, on the same CV folds; whiskers span the best "
        "and worst fold.",
        args.out / "01_ablation.png",
    )
    plot_variants(
        by_name["blocks"][1],
        BLOCKS,
        "How many temperature slopes?",
        "One slope per building vs the chosen time-of-day blocks vs one slope per hour, "
        "all with demand lags.",
        args.out / "02_blocks.png",
    )
    plot_model_deltas(by_name["models"][1], alphas, args.out / "03_models.png")
    plot_model_mae(by_name["models"][1], args.out / "04_model_mae.png")


if __name__ == "__main__":
    main()
