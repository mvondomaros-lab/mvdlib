import sys
import types
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from mvdlib.plots import ACS_DOUBLE_COLUMN, ACS_SINGLE_COLUMN, get_output_dir, set_output_dir, show, show_cvd, subplots
from mvdlib.plots import output
from mvdlib.style import H1, simulate_cvd
from mvdlib.style.cvd import SIMULATIONS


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


def rendered(fig) -> np.ndarray:
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=50)
    buffer.seek(0)
    return plt.imread(buffer)


def previews(fig) -> list[np.ndarray]:
    return [np.asarray(ax.get_images()[0].get_array()) for ax in fig.axes]


def test_show_cvd_leaves_the_figure_unchanged() -> None:
    fig, ax = subplots()
    ax.plot([0, 1], [0, 1], color=H1)
    before = rendered(fig)
    size, dpi = fig.get_size_inches().copy(), fig.dpi

    preview = show_cvd(fig)

    assert fig.get_size_inches() == pytest.approx(size)
    assert fig.dpi == dpi
    assert np.array_equal(rendered(fig), before)
    assert preview not in map(plt.figure, plt.get_fignums())
    titles = [ax.get_title(loc="center") for ax in preview.axes]
    assert titles == ["normal vision", "protanopia", "deuteranopia", "tritanopia", "greyscale"]


def test_show_cvd_shows_one_row_at_the_given_width() -> None:
    fig, _ = subplots()

    preview = show_cvd(fig)

    assert preview.get_size_inches()[0] == pytest.approx(ACS_DOUBLE_COLUMN)
    boxes = [ax.get_position() for ax in preview.axes]
    assert len({round(b.y0, 6) for b in boxes}) == 1
    assert all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))
    assert boxes[0].x0 == pytest.approx(0.0) and boxes[-1].x1 == pytest.approx(1.0)
    renderer = FigureCanvasAgg(preview).get_renderer()
    preview.draw(renderer)
    titles = [ax.title.get_window_extent(renderer) for ax in preview.axes]
    assert all(a.x1 < b.x0 for a, b in zip(titles, titles[1:]))
    assert all(t.y1 <= preview.bbox.y1 for t in titles)


def test_show_cvd_renders_sharp_at_larger_widths() -> None:
    fig, _ = subplots()
    small, large = previews(show_cvd(fig))[0], previews(show_cvd(fig, width=15.0))[0]

    preview_width = (15.0 - 4 * output.CVD_GAP) / 5
    # The layout may differ by a few pixels at the rendering resolution.
    assert large.shape[1] == pytest.approx(output.CVD_PPI * preview_width, rel=0.02)
    assert large.shape[1] > small.shape[1]
    with pytest.raises(ValueError, match="width must be larger"):
        show_cvd(fig, width=0.2)


def test_show_cvd_simulates_each_deficiency() -> None:
    image = np.zeros((4, 6, 3))
    image[..., 0] = 1.0

    preview = show_cvd(image, width=5.4)

    for shown, name in zip(previews(preview), SIMULATIONS):
        assert shown.shape == (4, 6, 3)
        assert np.allclose(shown, simulate_cvd(image, name))
    assert preview.axes[0].get_position().width * 5.4 == pytest.approx(1.0)


def test_show_cvd_reads_image_files(tmp_path) -> None:
    path = tmp_path / "render.png"
    rgba = np.zeros((4, 8, 4))
    rgba[..., 2] = 1.0
    rgba[:, :4, 3] = 1.0  # left half opaque blue, right half transparent
    plt.imsave(path, rgba)

    for source in (path, str(path)):
        shown = previews(show_cvd(source))[0]
        assert shown.shape == (4, 8, 3)
        assert shown[0, 0] == pytest.approx([0.0, 0.0, 1.0], abs=0.01)
        assert shown[0, -1] == pytest.approx([1.0, 1.0, 1.0], abs=0.01)


def test_show_cvd_reads_greyscale_and_integer_images() -> None:
    grey = np.linspace(0.0, 1.0, 12).reshape(3, 4)
    shown = previews(show_cvd(grey))[1]
    assert shown.shape == (3, 4, 3)
    assert np.allclose(shown, grey[..., np.newaxis], atol=0.01)

    for dtype in (np.uint8, np.uint16):
        pixels = np.full((3, 4, 3), np.iinfo(dtype).max, dtype=dtype)
        pixels[0, 0] = 0
        shown = previews(show_cvd(pixels))[2]
        assert np.allclose(shown[1:], 1.0, atol=0.01)
        assert np.allclose(shown[0, 0], 0.0, atol=0.01)

    with pytest.raises(ValueError, match="greyscale, RGB, or RGBA"):
        show_cvd(np.zeros((3, 4, 2)))
    with pytest.raises(ValueError, match="uint8 or uint16"):
        show_cvd(np.zeros((3, 4, 3), dtype=np.int64))
