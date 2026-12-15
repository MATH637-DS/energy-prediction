"""Slide 4: hourly demand at Gore Hall and Brown Hall, November 2-15 (campus time),
with each day's mean temperature under its date.

Data: data/observations.jsonl via energy_prediction.analysis.loaders.load_demand.
"""

import numpy as np

import style
from energy_prediction.analysis.loaders import load_demand

START, END = "2026-11-02", "2026-11-15"

demand = load_demand().tz_convert("America/New_York")
hourly = demand[["classroom", "residence"]].resample("1h").mean()[START:END]
daily_temp = demand["temperature_c"].resample("1D").mean()[START:END]

fig, ax = style.figure(12.15, 4.15, 11.5)
x = np.arange(len(hourly))
ax.plot(x, hourly["classroom"], color=style.GREEN, lw=1.6, label="Gore Hall")
ax.plot(x, hourly["residence"], color=style.BLUE, lw=1.6, label="Brown Hall")

# One labelled block per day: "Mon 2" over the day's mean temperature.
days = hourly.index.normalize().unique()
ax.set_xticks([24 * i + 12 for i in range(len(days))])
ax.set_xticklabels(
    [f"{d:%a} {d.day}\n{t:.0f}°C" for d, t in zip(days, daily_temp.round(0))]
)
ax.tick_params(axis="x", length=0)
for i in range(len(days) + 1):
    ax.axvline(
        24 * i - 0.5, ymin=-0.12, ymax=0, color=style.AXIS, lw=0.8, clip_on=False
    )
ax.set_xlim(-0.5, len(hourly) - 0.5)
ax.set_ylim(0, 350)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, handlelength=1.5)
fig.tight_layout()
style.save(fig, __file__)
