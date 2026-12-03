"""
One shared look for every chart in results/, so they all match.

Colors are the first three slots of a colorblind-safe categorical palette.
Safe is always blue and Phishing always orange, in every chart.
"""
import matplotlib

matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt

BLUE = "#257de0"     # Safe / first model
ORANGE = "#f47230"   # Phishing / second model
AQUA = "#00b894"     # third model

SAFE_COLOR = BLUE
PHISHING_COLOR = ORANGE
MODEL_COLORS = [BLUE, ORANGE, AQUA]

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Sequential blue scale (light = few, dark = many), for the confusion matrix
BLUE_SCALE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def subtitle(ax, text):
    """Grey line under the chart title explaining what it shows."""
    ax.text(0, 1.02, text, transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=10)
