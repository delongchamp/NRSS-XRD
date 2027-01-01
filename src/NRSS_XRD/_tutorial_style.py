"""Matplotlib defaults for the self-contained teaching notebooks."""

import matplotlib.pyplot as plt
from IPython.display import display
from matplotlib_inline.backend_inline import set_matplotlib_formats


def notebook_style():
    """Configure legible boxed axes and dual-format inline figures."""
    set_matplotlib_formats("svg", "png")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelsize": 10, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "axes.linewidth": .8, "lines.linewidth": 1.5,
        "svg.hashsalt": "nrss-xrd", "figure.facecolor": "white",
        "savefig.facecolor": "white", "figure.constrained_layout.use": True,
    })


def show(figure):
    """Publish the current figure once in both supported formats."""
    display(figure)
    plt.close(figure)
