"""
Display figures and save them at their final size.

:func:`show` makes a notebook cell the single source of a figure: it displays
the figure as it will print, and, when an output folder is configured, also
writes it to that folder. Readers who run the notebook see the figure; the
author's build, which sets the folder, also gets the files for the article.
"""

import os
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends import BackendFilter, backend_registry
from matplotlib.figure import Figure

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
) -> list[Path]:
    """
    Display a figure and, if an output folder is configured, save it.

    In a notebook, the figure is displayed exactly as it is saved, at its full
    size and without cropping, and then closed, so that it is not displayed a
    second time at the end of the cell. Elsewhere, ``plt.show`` is called
    unless the backend is non-interactive.

    The figure is saved, at its final size, when both ``name`` and an output
    folder are given (see :func:`get_output_dir`).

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

    Returns
    -------
    list of pathlib.Path
        The files written, if any.
    """
    paths = []
    folder = get_output_dir()
    if name is not None and folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        for fmt in formats:
            path = folder / f"{name}.{fmt.lstrip('.')}"
            fig.savefig(path)
            paths.append(path)

    if _in_notebook():
        _display_inline(fig, mpl.rcParams["figure.dpi"] if dpi is None else dpi)
        plt.close(fig)
    elif _interactive_backend():
        plt.show()
    return paths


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
