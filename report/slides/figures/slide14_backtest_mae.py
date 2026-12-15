"""Slide 14: backtest MAE of the weekly baseline and ridge regression, averaged
over five buildings and five test periods beginning November 21.

Data: report/modeling/backtest_folds.csv (one row per model, building,
horizon and test period).
"""

import numpy as np
import pandas as pd

import style

folds = pd.read_csv(style.ROOT / "report/modeling/backtest_folds.csv")
# Mean over the five test periods per building, then over the five buildings.
per_building = folds.groupby(["model", "horizon", "building"])["mae_kw"].mean()
mae = per_building.groupby(["model", "horizon"]).mean().unstack("model")
print(mae.round(2).to_string())

MODELS = {
    "seasonal_naive": ("Same hour last week", style.GREY),
    "ridge": ("Ridge regression", style.GREEN),
}
fig, ax = style.figure(11.56, 3.83, 15)
x = np.arange(2)
width = 0.34
for i, (model, (label, color)) in enumerate(MODELS.items()):
    bars = ax.bar(
        x + (i - 0.5) * width, mae.loc[[6, 24], model], width, label=label, color=color
    )
    style.bar_labels(ax, bars)
ax.set_xticks(x, ["6 hours ahead", "24 hours ahead"])
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 40)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, handlelength=0.8)
fig.tight_layout()
style.save(fig, __file__)
