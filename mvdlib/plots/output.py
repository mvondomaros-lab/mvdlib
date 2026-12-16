"""
Display figures and save them at their final size.

:func:`show` makes a notebook cell the single source of a figure: it displays
the figure as it will print, and, when an output folder is configured, also
writes it to that folder. Readers who run the notebook see the figure; the
author's build, which sets the folder, also gets the files for the article.

:func:`show_cvd` previews a figure for readers with colour vision deficiencies.
"""

import os
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends import BackendFilter, backend_registry
from matplotlib.figure import Figure

from mvdlib.plots.layout import ACS_DOUBLE_COLUMN
from mvdlib.style.cvd import SIMULATIONS, simulate_cvd, to_unit_range

CVD_GAP = 0.1
"""Space between the previews of :func:`show_cvd`, in inches."""

CVD_PPI = 600.0
"""Pixels per inch of a preview at which :func:`show_cvd` renders figures."""

OUTPUT_DIR_VARIABLE = "MVDLIB_FIGURE_DIR"
"""Environment variable that sets the output folder of :func:`show`."""

_output_dir: Path | None = None


def set_output_dir(path: str | os.PathLike | None) -> None:
    """
    Set the folder that :func:`show` saves figures to.

    Overrides the ``MVDLIB_FIGURE_DIR`` environment variable. Pass ``None`` to
    fall back to the variable again.

    Parameters
    ----------
    path
        Output folder. It is created when the first figure is saved.
    """
    global _output_dir
    _output_dir = None if path is None else Path(path)


def get_output_dir() -> Path | None:
    """
    Return the folder that :func:`show` saves figures to.

    Returns
    -------
    pathlib.Path or None
        The folder set with :func:`set_output_dir`, else the value of the
        ``MVDLIB_FIGURE_DIR`` environment variable, else ``None``: figures
        are displayed but not saved.
    """
    if _output_dir is not None:
        return _output_dir
    value = os.environ.get(OUTPUT_DIR_VARIABLE)
    return Path(value) if value else None


def show(
    fig: Figure,
    name: str | None = None,
    *,
    formats: Sequence[str] = ("pdf",),
    dpi: float | None = None,
) -> None:
    """
    Display a figure and, if an output folder is configured, save it.

    In a notebook, the figure is displayed exactly as it is saved, at its full
    size and without cropping, and then closed, so that it is not displayed a
    second time at the end of the cell. Elsewhere, ``plt.show`` is called
    unless the backend is non-interactive.

    The figure is saved, at its final size, when both ``name`` and an output
    folder are given (see :func:`get_output_dir`), as
    ``<folder>/<name>.<format>``.

    Returns nothing, so a notebook cell that ends with ``show(...)`` prints no
    output below the figure.

    Parameters
    ----------
    fig
        The figure.
    name
        File name without extension, e.g. ``"fig2-diffusion"``.
    formats
        File formats to save, as extensions.
    dpi
        Display resolution in a notebook, in pixels per inch of the printed
        figure. Defaults to the style's ``figure.dpi``. The image is rendered
        at twice this resolution, so it stays sharp on high-resolution
        screens.
    """
    folder = get_output_dir()
    if name is not None and folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            path = folder / f"{name}.{fmt.lstrip('.')}"
            fig.savefig(path)

    if _in_notebook():
        _display_inline(fig, mpl.rcParams["figure.dpi"] if dpi is None else dpi)
        plt.close(fig)
    elif _interactive_backend():
        plt.show()


def show_cvd(
    source: Figure | str | os.PathLike | np.ndarray,
    *,
    width: float = ACS_DOUBLE_COLUMN,
) -> Figure:
    """
    Preview a figure as seen with colour vision deficiencies and in greyscale.

    Shows the original, protanopia, deuteranopia, tritanopia, and greyscale
    side by side in one row. Check that every series, region, or component
    can still be identified. Also works for images made elsewhere, such as
    renders of molecules.

    The previews are scaled to fit the row, so they show a figure at its
    printed size only if ``width`` is about five times the figure's width.

    Parameters
    ----------
    source
        A figure, which is left unchanged, or the path or the pixels of a
        raster image (greyscale, RGB, or RGBA; floats from 0 to 1, or 8- or
        16-bit unsigned integers).
    width
        Width of the row in inches. Defaults to the width of a double-column
        ACS figure. A figure is rendered at a resolution that stays sharp
        at this width.

    Returns
    -------
    matplotlib.figure.Figure
        The previews. A notebook displays them when this is the last
        expression of a cell; elsewhere, save them with ``savefig``. The
        figure is not managed by pyplot.
    """
    n = len(SIMULATIONS)
    gap = CVD_GAP * (n - 1)
    if width <= gap:
        raise ValueError(f"width must be larger than {gap:g} in")
    preview = (width - gap) / n  # width of each preview, in inches

    if isinstance(source, Figure):
        buffer = BytesIO()
        # Render with CVD_PPI pixels per inch of the preview.
        scale = preview / source.get_size_inches()[0]
        size = source.get_size_inches().copy()
        source.savefig(buffer, format="png", dpi=max(CVD_PPI * scale, 72.0))
        # A layout engine may have resized the figure for this resolution.
        if not np.allclose(source.get_size_inches(), size):
            source.set_size_inches(size, forward=False)
        buffer.seek(0)
        image = plt.imread(buffer)
    else:
        image = source if isinstance(source, np.ndarray) else plt.imread(source)
    image = _opaque(image)

    title = 2.0 * mpl.rcParams["font.size"] / 72.0  # room for the titles, in inches
    height = preview * image.shape[0] / image.shape[1]
    size = (width, height + title)
    fig = Figure(figsize=size, dpi=mpl.rcParams["figure.dpi"], layout="none")
    for i, name in enumerate(SIMULATIONS):
        left = i * (preview + CVD_GAP)
        ax = fig.add_axes((left / width, 0.0, preview / width, height / size[1]))
        ax.imshow(simulate_cvd(image, name), aspect="auto")
        ax.set_axis_off()
        ax.set_title("normal vision" if name == "normal" else name, loc="center")
    return fig


def _opaque(image: np.ndarray) -> np.ndarray:
    """Convert an image to RGB values from 0 to 1 on a white background."""
    image = to_unit_range(np.asarray(image))
    if image.ndim == 2:
        image = np.repeat(image[..., np.newaxis], 3, axis=-1)
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError("an image must be greyscale, RGB, or RGBA")
    if image.shape[-1] == 4:
        alpha = image[..., 3:]
        image = image[..., :3] * alpha + (1.0 - alpha)
    return image


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and getattr(shell, "kernel", None) is not None


def _interactive_backend() -> bool:
    backend = mpl.get_backend().lower()
    return backend not in backend_registry.list_builtin(BackendFilter.NON_INTERACTIVE)


def _display_inline(fig: Figure, dpi: float) -> None:
    from IPython.display import Image, display

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=2.0 * dpi)
    width, height = fig.get_size_inches()
    display(Image(data=buffer.getvalue(), width=round(width * dpi), height=round(height * dpi)))
