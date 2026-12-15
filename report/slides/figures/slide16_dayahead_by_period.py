"""Slide 16: ridge day-ahead MAE for Brown Hall and Building X in each of the
five backtest periods, labelled by the first target date of the period.

Data: report/modeling/backtest_folds.csv.
"""

import pandas as pd

import style

BUILDINGS = {
    "residence": ("Brown Hall", style.GREEN),
    "laboratory": ("Building X", style.RUST),
}

folds = pd.read_csv(style.ROOT / "report/modeling/backtest_folds.csv")
rows = folds[
    (folds["model"] == "ridge")
    & (folds["horizon"] == 24)
    & folds["building"].isin(BUILDINGS)
]
mae = rows.pivot(index="test_start", columns="building", values="mae_kw")
# test_start is the first forecast round; its day-ahead target is 24 h later.
first_target = pd.to_datetime(mae.index, utc=True) + pd.Timedelta(hours=24)
labels = [f"{d:%b} {d.day}" for d in first_target.tz_convert("America/New_York")]
print(mae.round(2).set_axis(labels).to_string())

fig, ax = style.figure(11.62, 3.89, 15)
for building, (label, color) in BUILDINGS.items():
    values = mae[building].to_numpy()
    ax.plot(labels, values, color=color, lw=2.2, marker="o", ms=7, label=label)
    offset = 9 if building == "residence" else -18
    for x, v in zip(labels, values):
        ax.annotate(
            f"{v:.2f}",
            (x, v),
            textcoords="offset points",
            xytext=(0, offset),
            ha="center",
            color=color,
            fontweight="bold",
        )
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 25)
ax.margins(x=0.06)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2, handlelength=1.5)
fig.tight_layout()
style.save(fig, __file__)
