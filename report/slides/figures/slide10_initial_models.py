"""Slide 10: MAE of the weekly baseline, linear regression and the neural network
on targets from November 15-20, across all five buildings.

Data: the saved models in artifacts/baseline/ scored on their test splits in
data/training/lookback_24h_horizon_{6,24}h/ by
energy_prediction.model_evaluation.compare_baselines. As in the report, only
rounds whose week-ago reading was live are kept (100 of 105 rounds at 6 h,
98 of 101 at 24 h), so the weekly baseline has a real reading to repeat.
"""

import numpy as np
import pandas as pd

import style
from energy_prediction.analysis.loaders import load_demand
from energy_prediction.model_evaluation.compare_baselines import compare

MODELS = {
    "seasonal_naive": ("Weekly baseline", style.GREY),
    "linear_regression": ("Linear regression", style.GREEN),
    "neural_network": ("Neural network", style.OLIVE),
}

predictions = compare(lookback_hours=24)
predictions = predictions[predictions["model"].isin(MODELS)]
demand = load_demand()
week_ago = pd.to_datetime(predictions["origin"], utc=True) + pd.to_timedelta(
    predictions["horizon"] - 168, unit="h"
)
live = (demand["quality"].reindex(week_ago) == "live").to_numpy()
predictions = predictions[live]

abs_err = (predictions["prediction"] - predictions["actual"]).abs()
mae = abs_err.groupby([predictions["horizon"], predictions["model"]]).mean().unstack()
counts = abs_err.groupby(predictions["horizon"]).size() // len(MODELS)
print(mae.round(2).to_string())
print("predictions per model:", counts.to_dict())

fig, ax = style.figure(11.56, 3.83, 15)
x = np.arange(2)
width = 0.27
for i, (model, (label, color)) in enumerate(MODELS.items()):
    bars = ax.bar(
        x + (i - 1) * width, mae.loc[[6, 24], model], width, label=label, color=color
    )
    style.bar_labels(ax, bars)
ax.set_xticks(x, ["6 hours ahead", "24 hours ahead"])
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 50)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, handlelength=0.8)
fig.tight_layout()
style.save(fig, __file__)
