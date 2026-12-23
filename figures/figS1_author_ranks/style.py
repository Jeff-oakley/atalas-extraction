"""Shared plotting style of the paper figures."""
import matplotlib as mpl
import matplotlib.pyplot as plt

# Categorical slots (validated reference palette): three base models or three model groups.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
ACCENT = "#1f6f5c"
GRID = "#e3e7e4"
MUTED = "#5d6a63"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": "#1d2420", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, stem):
    """Saves a figure as PDF and PNG next to the notebook.

    Args:
        fig (matplotlib.figure.Figure): figure to save.
        stem (str): file name without extension.
    """
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png")
