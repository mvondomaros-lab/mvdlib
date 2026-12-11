"""
The lab's colour system.

Colours have roles rather than meanings:

- ``INK`` draws structure: text, axes, ticks, and reference lines.
- ``BASE`` draws the primary data. Most figures need no other colour.
- ``H1``, ``H2``, and ``H3`` highlight data against the base, in this order.
- ``GRID`` draws grid lines.
- ``SHADE`` marks a region of an axis, such as a fit window or an excluded
  range, as a light tint of ``BASE``: ``ax.axvspan(a, b, **SHADE)``.

The line colours differ in lightness (``H1`` < ``BASE`` < ``H2`` < ``H3``) so
that they remain distinguishable in greyscale and for readers with colour
vision deficiencies. Each has a contrast ratio of at least 3:1 against white.

``SEQ`` and ``DIV`` are a sequential and a diverging colormap for fields, such
as maps and contours. ``SEQ_TRIMMED`` is ``SEQ`` trimmed to the lightness range
of the line colours, from ``H3`` to ``H1``: its light end is too faint for
lines, bars, and points, and its dark end is as dark as ``INK``. Use it to
colour discrete marks by a value. They are registered with Matplotlib as
``mvdlib_seq``, ``mvdlib_div``, and ``mvdlib_seq_trimmed`` (and reversed with
the suffix ``_r``).
"""

from collections.abc import Sequence

import matplotlib as mpl
import numpy as np
from matplotlib.colors import ListedColormap, to_rgba_array

from mvdlib.style._luts import DIV_LUT, SEQ_LUT

INK = "#30343A"
GRID = "#E9E9E9"

BASE = "#236DA6"
H1 = "#8E274B"
H2 = "#079281"
H3 = "#BC8C06"

LINES = (BASE, H1, H2, H3)

SHADE = {"color": BASE, "alpha": 0.1, "linewidth": 0}


def lightness(colors: Sequence | np.ndarray) -> np.ndarray:
    """
    Return the CIE L* lightness (0 to 100) of sRGB colours.
    """
    rgb = to_rgba_array(colors)[:, :3]
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = rgb @ (0.2126, 0.7152, 0.0722)
    f = np.where(y > 0.008856, np.cbrt(y), 7.787 * y + 16 / 116)
    return 116 * f - 16


def _trim(cmap: ListedColormap, lightest: str, darkest: str) -> np.ndarray:
    """
    Resample a colormap that darkens monotonically between two colours' lightness.
    """
    x = np.linspace(0.0, 1.0, cmap.N)
    l = lightness(cmap(x))
    # Allow the small plateaus and steps that 8-bit rounding leaves in a LUT.
    if np.any(np.diff(l) > 0.1):
        raise ValueError(f"{cmap.name} does not darken monotonically")
    l = np.minimum.accumulate(l)
    start, stop = np.interp(lightness([lightest, darkest]), l[::-1], x[::-1])
    return cmap(np.linspace(start, stop, cmap.N))


def _register(name: str, lut: Sequence | np.ndarray) -> ListedColormap:
    cmap = ListedColormap(lut, name)
    for c in (cmap, cmap.reversed()):
        if c.name not in mpl.colormaps:
            mpl.colormaps.register(c)
    return mpl.colormaps[name]


SEQ = _register("mvdlib_seq", SEQ_LUT)
DIV = _register("mvdlib_div", DIV_LUT)

SEQ_TRIMMED = _register("mvdlib_seq_trimmed", _trim(SEQ, H3, H1))
