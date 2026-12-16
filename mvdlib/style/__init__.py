"""
The lab's plotting style and its colour system.

Importing this package registers the bundled fonts and colormaps with
Matplotlib. Activate the style with::

    plt.style.use("mvdlib.style.default")
"""

from mvdlib.style.colors import (
    BASE,
    BASE_LIGHT,
    DIV,
    GRID,
    H1,
    H2,
    H3,
    INK,
    LINES,
    MARKERS,
    SEQ,
    SEQ_TRIMMED,
    SHADE,
)
from mvdlib.style.cvd import check_colors, simulate_cvd
from mvdlib.style._fonts import register_fonts
from mvdlib.style._mathtext import patch_prime

register_fonts()
patch_prime()

__all__ = [
    "INK",
    "GRID",
    "BASE",
    "BASE_LIGHT",
    "H1",
    "H2",
    "H3",
    "LINES",
    "MARKERS",
    "SEQ",
    "SEQ_TRIMMED",
    "DIV",
    "SHADE",
    "simulate_cvd",
    "check_colors",
]
