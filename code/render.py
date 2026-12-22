import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "mathtext.fontset": "stix",
})

SOGAN_DARK = "#3b2314"
SOGAN_MID = "#8a5a2b"
CREAM = "#efe2c4"


def draw_poly(ax, p, face=CREAM, edge=SOGAN_DARK, lw=0.8, alpha=1.0, z=2):
    xy = p.xy() if hasattr(p, "xy") else p
    ax.add_patch(Polygon(xy, closed=True, facecolor=face, edgecolor=edge, linewidth=lw, alpha=alpha, zorder=z))


def draw_dots(ax, pts, r, color=SOGAN_DARK, z=3):
    for (x, y) in pts:
        ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="none", zorder=z))


def setup(ax, lim=None, bg=None, axes=False):
    ax.set_aspect("equal")
    if lim is not None:
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
    if bg:
        ax.set_facecolor(bg)
    if not axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
