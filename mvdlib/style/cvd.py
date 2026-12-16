"""
Colour vision deficiency (CVD): simulate it and check colours against it.

Deficiencies are simulated at full severity with the matrices of Machado,
Oliveira, and Fernandes (2009, doi:10.1109/TVCG.2009.113).
"""

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
from matplotlib.colors import to_rgba_array
from numpy.typing import ArrayLike

from mvdlib.style.colors import LUMINANCE, to_linear

# Act on linear sRGB.
SIMULATIONS = {
    "normal": np.eye(3),
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ]
    ),
    "greyscale": np.tile(LUMINANCE, (3, 1)),
}

_SRGB_TO_XYZ = np.array([[0.4124, 0.3576, 0.1805], LUMINANCE, [0.0193, 0.1192, 0.9505]])
_WHITE = _SRGB_TO_XYZ.sum(axis=1)


def simulate_cvd(colors: ArrayLike | Sequence, deficiency: str) -> np.ndarray:
    """
    Return colours or an image as seen with a colour vision deficiency.

    Parameters
    ----------
    colors
        Matplotlib colours, or a numeric array of sRGB values whose last axis
        has length 3 or 4, such as an image: floats from 0 to 1, or 8- or
        16-bit unsigned integers. Transparency is dropped.
    deficiency
        ``"protanopia"``, ``"deuteranopia"``, ``"tritanopia"``, or
        ``"greyscale"``; ``"normal"`` leaves the colours unchanged.

    Returns
    -------
    numpy.ndarray
        sRGB values from 0 to 1. The last axis has length 3.
    """
    if deficiency not in SIMULATIONS:
        raise ValueError(f"deficiency must be one of {', '.join(SIMULATIONS)}")
    linear = _simulate(_to_rgb(colors), deficiency)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def check_colors(colors: Sequence | Mapping) -> dict[str, tuple[float, object, object]]:
    """
    Find the two most similar colours, for each type of colour vision.

    Use it for palettes that the style does not provide, such as the colours of
    molecules. The distance is the Euclidean distance in CIELAB (CIE 1976).
    Below about 10, change a colour or add a second cue, such as a label.
    Pairs below this rule of thumb, as the lab's own line colours are in
    greyscale, rely on that second cue.

    Parameters
    ----------
    colors
        At least two Matplotlib colours, or a mapping from names to colours.

    Returns
    -------
    dict
        For normal vision, each deficiency, and greyscale: the smallest
        distance and the two colours (or their names) it belongs to.
    """
    if isinstance(colors, Mapping):
        names, values = list(colors), list(colors.values())
    else:
        names = values = list(colors)
    if len(values) < 2:
        raise ValueError("at least two colors are required")
    rgb = np.concatenate([to_rgba_array(c)[:, :3] for c in values])

    closest = {}
    for deficiency in SIMULATIONS:
        lab = _to_lab(_simulate(rgb, deficiency))
        closest[deficiency] = min(
            (
                (float(np.linalg.norm(lab[i] - lab[j])), names[i], names[j])
                for i, j in combinations(range(len(names)), 2)
            ),
            key=lambda pair: pair[0],
        )
    return closest


def _to_rgb(colors: ArrayLike | Sequence) -> np.ndarray:
    """Convert colours or an image to sRGB values from 0 to 1."""
    if isinstance(colors, str):
        return to_rgba_array(colors)[0, :3]
    try:
        values = np.asarray(colors)
    except ValueError:  # a mix of names and tuples
        values = np.empty(0, dtype=object)
    if values.dtype.kind not in "fiu":
        return to_rgba_array(colors)[:, :3]
    if values.ndim == 0 or values.shape[-1] not in (3, 4):
        raise ValueError("the last axis of an array of colors must have length 3 or 4")
    return to_unit_range(values)[..., :3]


def to_unit_range(values: np.ndarray) -> np.ndarray:
    """
    Scale 8- or 16-bit unsigned integer colour values to 0 to 1.

    Floats are returned unchanged. Other integer types are rejected, since
    their range is ambiguous.
    """
    if values.dtype.kind == "f":
        return values
    if values.dtype in (np.uint8, np.uint16):
        return values / np.iinfo(values.dtype).max
    raise ValueError(
        f"integer colours must be uint8 or uint16, not {values.dtype}; "
        "convert them to floats from 0 to 1"
    )


def _simulate(rgb: np.ndarray, deficiency: str) -> np.ndarray:
    """Return linear sRGB values as seen with a deficiency."""
    return np.clip(to_linear(rgb) @ SIMULATIONS[deficiency].T, 0.0, 1.0)


def _to_lab(linear: np.ndarray) -> np.ndarray:
    xyz = linear @ _SRGB_TO_XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)
