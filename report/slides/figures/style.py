"""Shared look for the slide charts: the deck's fonts and colors.

Each slideNN_*.py script in this folder imports this, reads the saved data,
and writes slideNN_*.png next to itself. Run from the repository root, e.g.

    uv run python report/slides/figures/slide04_hourly_demand.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:  # lets the scripts import src.models
    sys.path.insert(0, str(ROOT))

# Deck colors
DARK_GREEN = "#143C2B"
GREEN = "#24543D"
GREY = "#A5ABA6"
OLIVE = "#817541"
BLUE = "#5B7FA6"
RUST = "#B4622D"
TEXT = "#2B2C30"
AXIS = "#AEBDB4"
GRID = "#D7E1DB"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.dpi": 200,
    }
)


def figure(width_in, height_in, font_pt):
    """A figure the size of the chart frame it replaces on the slide."""
    plt.rcParams["font.size"] = font_pt
    return plt.subplots(figsize=(width_in, height_in))


def save(fig, script_file):
    """Write the PNG next to the script, named after it."""
    out = HERE / (Path(script_file).stem + ".png")
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")
    return out


def bar_labels(ax, bars, color=DARK_GREEN):
    ax.bar_label(bars, fmt="%.2f", padding=3, color=color, fontweight="bold")
