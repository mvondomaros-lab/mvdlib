"""
Bundled fonts.

The style uses Fira Sans (SIL Open Font License 1.1, see ``fonts/OFL.txt``).
The font files ship with the package and are registered with Matplotlib on
import, so figures render identically on every machine.

Registered fonts take precedence over installed fonts of the same family.
Matplotlib picks the first of equally good matches, and installed fonts come
first, so an installed Fira Sans, possibly an older release, would otherwise
be used instead of the bundled one.
"""

from importlib.resources import files
from pathlib import Path

from matplotlib import font_manager


def _bundled_paths() -> list[str]:
    folder = files("mvdlib.style").joinpath("fonts")
    return sorted(str(path) for path in folder.iterdir() if path.name.endswith(".ttf"))


def register_fonts() -> None:
    """
    Register the bundled fonts with Matplotlib, ahead of installed fonts.
    """
    manager = font_manager.fontManager
    paths = _bundled_paths()
    bundled = {Path(p).resolve() for p in paths}

    # Drop earlier registrations, so registering again does not duplicate them.
    manager.ttflist = [f for f in manager.ttflist if Path(f.fname).resolve() not in bundled]
    others = manager.ttflist
    manager.ttflist = []
    for path in paths:
        manager.addfont(path)
    manager.ttflist = manager.ttflist + others

    # Matplotlib caches font lookups; clear them so the new order applies.
    cached = getattr(manager, "_findfont_cached", None)
    if cached is not None and hasattr(cached, "cache_clear"):
        cached.cache_clear()
