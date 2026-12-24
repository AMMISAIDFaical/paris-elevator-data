"""Shared matplotlib style for notebooks (reference dataviz palette, light mode)."""

import matplotlib as mpl

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MISSING = "#efefef"

# Status (reserved: only for working / down)
GOOD = "#0aac23"
CRITICAL = "#dc3c3d"

# Categorical slots, always assigned in this order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "lines.linewidth": 2, "legend.frameon": False, "legend.labelcolor": TEXT_2,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "figure.dpi": 110,
    })
