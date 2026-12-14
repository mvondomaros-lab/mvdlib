import sys
import types

import matplotlib.pyplot as plt
import pytest

from mvdlib.plots import ACS_SINGLE_COLUMN, get_output_dir, set_output_dir, show, subplots
from mvdlib.plots import output


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(output.OUTPUT_DIR_VARIABLE, raising=False)
    set_output_dir(None)
    with plt.style.context("mvdlib.style.default"):
        yield
    set_output_dir(None)
    plt.close("all")


def test_no_output_dir_saves_nothing(tmp_path) -> None:
    fig, ax = subplots()
    assert get_output_dir() is None
    assert show(fig, "figure") is None
    assert not list(tmp_path.iterdir())


def test_saves_at_final_size(tmp_path) -> None:
    set_output_dir(tmp_path / "figures")
    fig, ax = subplots(width=ACS_SINGLE_COLUMN)
    ax.plot([0, 1], [0, 1])

    show(fig, "figure", formats=("pdf", "png"))

    folder = tmp_path / "figures"
    assert sorted(p.name for p in folder.iterdir()) == ["figure.pdf", "figure.png"]
    pdf = (folder / "figure.pdf").read_bytes()
    width_pt = round(ACS_SINGLE_COLUMN * 72.0, 2)
    assert f"{width_pt:g}".encode() in pdf


def test_environment_variable(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(output.OUTPUT_DIR_VARIABLE, str(tmp_path))
    fig, _ = subplots()
    show(fig, "figure")
    assert [p.name for p in tmp_path.iterdir()] == ["figure.pdf"]

    set_output_dir(tmp_path / "other")
    assert get_output_dir() == tmp_path / "other"


def test_without_name_saves_nothing(tmp_path) -> None:
    set_output_dir(tmp_path)
    fig, _ = subplots()
    show(fig)
    assert not list(tmp_path.iterdir())


def test_notebook_display(monkeypatch) -> None:
    shown = []
    display_module = types.SimpleNamespace(
        Image=lambda data, width, height: (data, width, height),
        display=shown.append,
    )
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    monkeypatch.setattr(output, "_in_notebook", lambda: True)

    fig, _ = subplots(width=ACS_SINGLE_COLUMN)
    show(fig, dpi=100)

    (data, width, height), = shown
    assert data.startswith(b"\x89PNG")
    assert width == round(ACS_SINGLE_COLUMN * 100)
    assert not plt.fignum_exists(fig.number)
