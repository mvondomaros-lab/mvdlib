"""Axis labels, line labels, panel labels, and tick counts."""

from collections.abc import Iterable
from string import ascii_lowercase

import numpy as np
import matplotlib as mpl
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.ticker import MaxNLocator

LINE_LABEL_PAD = 3.0
"""Space between a line and its direct label, in points."""


def axis_label(quantity: str, unit: str | None = None) -> str:
    """
    Format an axis label as quantity divided by unit, e.g. ``E / kJ mol⁻¹``.

    Dividing the quantity by its unit (ISO 80000-1) turns the tick labels into
    pure numbers.

    Parameters
    ----------
    quantity
        Quantity symbol in math syntax, e.g. ``"E"`` or ``r"\\rho"``. Typeset
        in italics.
    unit
        Unit in math syntax, e.g. ``"kJ mol^{-1}"``. Typeset upright, with
        spaces rendered as thin spaces. Omit for dimensionless quantities.

    Returns
    -------
    str
        The label, ready to pass to ``Axes.set_xlabel`` or ``Axes.set_ylabel``.
    """
    if unit is None:
        return f"${quantity}$"
    unit = r"\,".join(unit.split())
    return rf"${quantity}\ /\ \mathrm{{{unit}}}$"


def label_lines(
    ax: Axes, lines: Iterable[Line2D] | None = None, **kwargs
) -> list[Annotation]:
    """
    Label lines directly at their right ends, instead of in a legend.

    Each line's ``label`` is written next to its rightmost visible point, in
    the colour of the line. Labels that would overlap are moved apart
    vertically. Call this last, when the data and the axis limits are final.

    In a figure from :func:`subplots`, the figure grows to fit the labels.

    Parameters
    ----------
    ax
        Panel that contains the lines.
    lines
        Lines to label. Defaults to all lines of the panel. Lines without a
        label, or entirely outside the axis limits, are skipped.
    **kwargs
        Additional keyword arguments passed to ``Axes.annotate``, such as
        ``fontsize``, which defaults to that of legends.

    Returns
    -------
    list
        The labels, from bottom to top.
    """
    kwargs = {"fontsize": mpl.rcParams["legend.fontsize"], "va": "center_baseline", **kwargs}
    ax.get_xlim(), ax.get_ylim()  # apply pending autoscaling to the transforms
    labels = []
    for line in ax.get_lines() if lines is None else lines:
        label = str(line.get_label())
        if not label or label.startswith("_") or not line.get_visible():
            continue
        end = _right_end(ax, line)
        if end is None:
            continue
        labels.append(
            ax.annotate(
                label,
                xy=ax.transData.inverted().transform(end),
                xytext=(LINE_LABEL_PAD, 0.0),
                textcoords="offset points",
                annotation_clip=False,
                **{"color": line.get_color(), **kwargs},
            )
        )
    if not labels:
        return []
    # Spread the labels now, and again whenever the panel is drawn, in case a
    # layout engine has resized it since.
    spreader = _LabelSpreader(labels)
    ax.add_artist(spreader)
    spreader.spread(ax.figure._get_renderer())
    return sorted(labels, key=lambda text: ax.transData.transform(text.xy)[1])


class _LabelSpreader(Artist):
    """Invisible artist that keeps direct labels apart, drawn before them."""

    def __init__(self, labels: list[Annotation]) -> None:
        super().__init__()
        self.labels = labels
        self.set_zorder(-np.inf)
        self.set_in_layout(False)

    def draw(self, renderer) -> None:
        self.spread(renderer)

    def spread(self, renderer) -> None:
        to_points = 72.0 / self.axes.figure.dpi
        y = np.array([self.axes.transData.transform(t.xy)[1] for t in self.labels]) * to_points
        heights = np.array(
            [max(t.get_window_extent(renderer).height * to_points, 1.1 * t.get_fontsize()) for t in self.labels]
        )
        order = np.argsort(y, kind="stable")
        offsets = np.empty_like(y)
        offsets[order] = _spread(y[order], heights[order]) - y[order]
        for text, offset in zip(self.labels, offsets):
            # Only move labels that changed, so that drawing does not mark the
            # figure as stale again.
            if abs(text.xyann[1] - offset) > 1e-3:
                text.xyann = (LINE_LABEL_PAD, offset)


def _right_end(ax: Axes, line: Line2D) -> np.ndarray | None:
    """Return a line's rightmost visible point in pixels."""
    xy = np.ma.filled(np.ma.asarray(line.get_xydata(), dtype=float), np.nan)
    points = np.ma.filled(line.get_transform().transform(xy), np.nan)
    box = ax.bbox.padded(0.5)
    x, y = points.T
    # Comparisons with NaN are false, so gaps count as invisible.
    points = points[(x >= box.x0) & (x <= box.x1) & (y >= box.y0) & (y <= box.y1)]
    return points[np.argmax(points[:, 0])] if len(points) else None


def _spread(y: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """
    Move sorted positions apart so that boxes of the given heights do not overlap.

    Minimises the sum of squared shifts (isotonic regression by pooling).
    """
    offsets = np.concatenate([[0.0], np.cumsum((heights[:-1] + heights[1:]) / 2.0)])
    pools: list[tuple[float, int]] = []  # mean and size
    for value in y - offsets:
        mean, size = float(value), 1
        while pools and pools[-1][0] > mean:
            previous, n = pools.pop()
            mean = (previous * n + mean * size) / (n + size)
            size += n
        pools.append((mean, size))
    return np.repeat([m for m, _ in pools], [n for _, n in pools]) + offsets


def panel_labels(
    axes: Axes | Iterable[Axes],
    labels: Iterable[str] = ascii_lowercase,
    fmt: str = "({})",
) -> None:
    """
    Label the panels of a figure, e.g. ``(a)``, ``(b)``, ...

    The label goes into the left title slot of each axis, before any title
    already there, and therefore shares the bold title style.

    Parameters
    ----------
    axes
        Axes to label, in order. Arrays from ``plt.subplots`` are flattened
        row by row.
    labels
        Labels to use, in order.
    fmt
        Format string applied to each label.
    """
    for ax, label in zip(np.ravel(axes), labels):
        title = ax.get_title(loc="left")
        ax.set_title(f"{fmt.format(label)} {title}".rstrip(), loc="left")


def set_nticks(ax: Axes, n: int = 6, axis: str = "both") -> None:
    """
    Limit the number of major ticks to at most ``n`` at round values.

    Parameters
    ----------
    ax
        Axis to modify. Shared axes are modified together.
    n
        Maximum number of tick intervals.
    axis
        ``"x"``, ``"y"``, or ``"both"``.
    """
    if axis not in ("x", "y", "both"):
        raise ValueError("axis must be 'x', 'y', or 'both'")
    if axis in ("x", "both"):
        ax.xaxis.set_major_locator(MaxNLocator(n))
    if axis in ("y", "both"):
        ax.yaxis.set_major_locator(MaxNLocator(n))
