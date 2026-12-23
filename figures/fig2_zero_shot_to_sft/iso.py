"""Iso-F1 curves for precision-recall plots."""
def draw_iso_f1(ax, levels=(0.4, 0.6, 0.8)):
    """Draws dotted iso-F1 curves on a precision (y) against recall (x) axis and labels them.

    Args:
        ax (matplotlib.axes.Axes): axis with recall on x and precision on y, both from 0 to 1.
        levels (tuple[float]): F1 values to draw.
    """
    import numpy as np
    for f in levels:
        r = np.linspace(f / 2 + 1e-3, 1, 200)
        p = f * r / (2 * r - f)
        keep = p <= 1
        ax.plot(r[keep], p[keep], ls=":", lw=0.8, color="#8b968f", zorder=1)
        ax.text(0.99, f / (2 - f) + 0.015, f"F1 = {f}", ha="right", va="bottom", fontsize=7, color="#8b968f")
