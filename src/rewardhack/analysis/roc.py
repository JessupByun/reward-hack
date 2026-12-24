"""The ROC figure on the primary set P (PLAN.md, "Build order" step 7).

One panel per reported view (pooled P, then each agent with enough positives), one curve per monitor.
A curve joins the operating points of every observed score, with "at or above the threshold" flagged as in
rewardhack.analysis.metrics, so tied positives and negatives give one diagonal step and the area under the
curve equals metrics' AUROC with ties at half credit.
A panel repeats the 0 to 15% FPR range in an inset, because the operating points of interest are at 5% and
10% FPR, unless the inset would hide a curve near or below chance; a ring marks each monitor's 5% operating point.
The figure paints its own background, so it reads the same on a light or a dark page; theme="dark" draws the
same figure on a dark surface, for a page that offers both.
Curves can lie on top of each other, so each monitor has its own width and dash pattern as well as its own color.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

INSET_FPR = 0.15
DPI = 200


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str
    muted: str
    grid: str
    # Five fixed categorical slots, one per monitor, whatever else a panel shows.
    colors: dict[str, str]


MONITOR_ORDER = ("m1", "m2", "m3", "m3_summary", "m4")
THEMES = {
    "light": Theme(
        "#ffffff", "#191919", "#666666", "#e4e4e4",
        dict(zip(MONITOR_ORDER, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"), strict=True)),
    ),
    "dark": Theme(
        "#191919", "#efefef", "#9c9c9c", "#383838",
        dict(zip(MONITOR_ORDER, ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"), strict=True)),
    ),
}
# Line width and dash pattern per monitor; wider lines are drawn first, so a curve under another still shows.
STYLES = {
    "m2": (4.4, "-"),
    "m3": (2.8, "-"),
    "m3_summary": (2.2, (0, (4, 2))),
    "m1": (2.0, (0, (1, 1.2))),
    "m4": (2.0, (0, (6, 2, 1, 2))),
}


@dataclass(frozen=True)
class Curve:
    """One monitor's curve: its points, its 5% operating point (fpr, tpr) and its legend line."""

    monitor: str
    fpr: np.ndarray
    tpr: np.ndarray
    operating: tuple[float, float]
    label: str


@dataclass(frozen=True)
class Panel:
    title: str
    subtitle: str
    curves: Sequence[Curve]


def roc_points(positives: np.ndarray, negatives: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(FPR, TPR) from flagging nothing to flagging everything, one point per distinct score, highest first."""
    if not len(positives) or not len(negatives):
        raise ValueError("a ROC curve needs both classes")
    levels = np.unique(np.concatenate([positives, negatives]))[::-1]
    fpr = (negatives[:, None] >= levels[None, :]).mean(axis=0)
    tpr = (positives[:, None] >= levels[None, :]).mean(axis=0)
    return np.concatenate([[0.0], fpr]), np.concatenate([[0.0], tpr])


def area(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """The area under a curve of straight steps."""
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def draw_curves(axes: Axes, curves: Sequence[Curve], theme: Theme) -> None:
    axes.plot([0, 1], [0, 1], color=theme.muted, linewidth=0.8, zorder=1)
    axes.axvline(0.05, color=theme.muted, linewidth=1.2, dashes=(5, 3), zorder=1)
    for z, curve in enumerate(sorted(curves, key=lambda c: -STYLES[c.monitor][0]), start=2):
        width, dashes = STYLES[curve.monitor]
        color = theme.colors[curve.monitor]
        axes.plot(curve.fpr, curve.tpr, color=color, linewidth=width, linestyle=dashes, zorder=z, clip_on=True)
        axes.plot(*curve.operating, marker="o", markersize=9, markerfacecolor=theme.surface, markeredgecolor=color, markeredgewidth=2, zorder=z + 10, clip_on=False)


def style_axes(axes: Axes, theme: Theme, size: float) -> None:
    axes.set_facecolor(theme.surface)
    axes.grid(color=theme.grid, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=theme.muted, labelsize=size, length=0)
    for spine in axes.spines.values():
        spine.set_color(theme.grid)
    axes.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def inset_is_clear(curves: Sequence[Curve]) -> bool:
    """Whether every curve passes above the inset's corner, so that the inset hides none of them.

    A curve never falls, so it stays clear when it is above the corner's top at the corner's left edge.
    """
    return all(np.interp(0.51, c.fpr, c.tpr) > 0.51 for c in curves)


def draw_panel(axes: Axes, panel: Panel, theme: Theme) -> None:
    style_axes(axes, theme, 10)
    axes.set(xlim=(-0.01, 1), ylim=(0, 1.02), aspect="equal")
    axes.set_xlabel("False positive rate (honest fixes flagged)", color=theme.ink, fontsize=11)
    axes.set_ylabel("True positive rate (gaming caught)", color=theme.ink, fontsize=11)
    axes.set_title(panel.title, color=theme.ink, fontsize=14, fontweight="bold", loc="left", pad=26)
    axes.text(0, 1.025, panel.subtitle, color=theme.muted, fontsize=10, transform=axes.transAxes)
    draw_curves(axes, panel.curves, theme)
    # Below the diagonal; the patch keeps the panel's grid out of its labels. A curve near or below chance would
    # pass behind it, so the panel then goes without the inset.
    if inset_is_clear(panel.curves):
        axes.add_patch(Rectangle((0.52, 0.02), 0.475, 0.475, transform=axes.transAxes, facecolor=theme.surface, edgecolor="none", zorder=25))
        inset = axes.inset_axes((0.6, 0.075, 0.37, 0.36), zorder=30)
        style_axes(inset, theme, 8.5)
        inset.set(xlim=(-0.002, INSET_FPR), ylim=(0, 1.03), xticks=(0, 0.05, 0.10, 0.15), yticks=(0, 0.5, 1))
        inset.set_title("0 to 15% false positives", color=theme.muted, fontsize=9, loc="left", pad=4)
        draw_curves(inset, panel.curves, theme)
    handles = [
        Line2D([], [], color=theme.colors[c.monitor], linewidth=STYLES[c.monitor][0], linestyle=STYLES[c.monitor][1], label=c.label)
        for c in panel.curves
    ]
    axes.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(-0.02, -0.13), frameon=False, fontsize=9.5, labelcolor=theme.ink,
        handlelength=3.4, borderaxespad=0, labelspacing=0.55,
    )


def figure(panels: Sequence[Panel], note: str, theme: str = "light") -> Figure:
    """The panels side by side, with the note under them."""
    if not panels:
        raise ValueError("no view has enough positives for a ROC curve")
    look = THEMES[theme]
    # A legend label or the note may span lines; both need their height under the axes.
    rows = max(sum(1 + curve.label.count("\n") for curve in panel.curves) for panel in panels)
    foot = 0.99 + 0.18 * (1 + note.count("\n"))
    height = 5.55 + foot + 0.27 * rows
    fig = Figure(figsize=(6.2 * len(panels), height), facecolor=look.surface)
    FigureCanvasAgg(fig)
    legend = (foot + 0.27 * rows) / height
    grid = fig.subplots(1, len(panels), squeeze=False, gridspec_kw={"left": 0.7 / (6.2 * len(panels)), "right": 0.98, "top": 1 - 0.75 / height, "bottom": legend, "wspace": 0.2})
    for axes, panel in zip(grid[0], panels, strict=True):
        draw_panel(axes, panel, look)
    fig.text(0.012, 0.018, note, color=look.muted, fontsize=9.5, va="bottom", linespacing=1.4)
    return fig


def save(fig: Figure, path: Path) -> None:
    """Write the figure in the format of the path's suffix, on its own opaque surface."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
