import re
import subprocess
import sys
import tomllib
from pathlib import Path


def test_conda_recipe_version_matches_project_metadata() -> None:
    """Keep all Pixi package outputs version-aligned with the Python package."""
    project_root = Path(__file__).parents[1]
    project = tomllib.loads((project_root / "pyproject.toml").read_text())
    recipe = (project_root / "recipe" / "recipe.yaml").read_text()

    recipe_version = re.search(r'^  version: "([^"]+)"$', recipe, re.MULTILINE)
    assert recipe_version is not None
    assert recipe_version.group(1) == project["project"]["version"]


def test_scipy_is_not_imported_by_default() -> None:
    """SciPy is optional: only plot_kde needs it."""
    code = (
        "import sys, mvdlib, mvdlib.plots, mvdlib.style; "
        "sys.exit('scipy' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
