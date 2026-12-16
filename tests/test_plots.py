import numpy as np
import pytest
from matplotlib.figure import Figure

import mvdlib.plots as plots
from mvdlib.style import INK


def test_plots_wildcard_exports() -> None:
    namespace: dict[str, object] = {}

    exec("from mvdlib.plots import *", namespace)

    for name in plots.__all__:
        assert namespace[name] is getattr(plots, name)


@pytest.mark.parametrize(
    "quantity, unit, expected",
    [
        ("E", "kJ mol^{-1}", r"$E\ /\ \mathrm{kJ\,mol^{-1}}$"),
        ("t", "ns", r"$t\ /\ \mathrm{ns}$"),
        (r"\rho", None, r"$\rho$"),
    ],
)
def test_axis_label(quantity: str, unit: str | None, expected: str) -> None:
    assert plots.axis_label(quantity, unit) == expected


def test_panel_labels_prefix_existing_titles() -> None:
    axes = Figure().subplots(2, 2)
    axes[0, 1].set_title("system", loc="left")

    plots.panel_labels(axes)

    titles = [ax.get_title(loc="left") for ax in axes.flat]
    assert titles == ["(a)", "(b) system", "(c)", "(d)"]


def test_set_nticks() -> None:
    ax = Figure().subplots()
    xlocator = ax.xaxis.get_major_locator()

    plots.set_nticks(ax, 4, axis="y")

    assert ax.yaxis.get_major_locator()._nbins == 4
    assert ax.xaxis.get_major_locator() is xlocator
    with pytest.raises(ValueError, match="axis must be"):
        plots.set_nticks(ax, axis="z")


def test_plot_contour_smoke() -> None:
    ax = Figure().subplots()
    coordinates = np.linspace(-1.0, 1.0, 8)
    x, y = np.meshgrid(coordinates, coordinates)
    z = x**2 + y**2

    mesh, contourset = plots.plot_contour(ax, x, y, z)

    assert mesh.axes is ax
    assert mesh.get_alpha() == 0.5
    assert contourset.axes is ax
    assert contourset.labelTexts
    assert np.allclose(contourset.get_edgecolor()[0][:3], np.array([0x30, 0x34, 0x3A]) / 255)
    assert INK == "#30343A"


def test_plot_contour_without_labels() -> None:
    ax = Figure().subplots()
    x, y = np.meshgrid(np.arange(4.0), np.arange(4.0))

    _, contourset = plots.plot_contour(ax, x, y, x * y, clabels=False)

    assert not contourset.labelTexts


def test_plot_kde_decays_to_zero() -> None:
    ax = Figure().subplots()
    rng = np.random.default_rng(0)

    line = plots.plot_kde(ax, rng.normal(size=100))

    y = line.get_ydata()
    assert line.axes is ax
    assert y.size == 250
    assert y[0] < 0.02 * y.max() and y[-1] < 0.02 * y.max()


def test_plot_kde_fill() -> None:
    ax = Figure().subplots()

    plots.plot_kde(ax, np.arange(10.0), fill=True)

    assert len(ax.collections) == 1


@pytest.fixture
def lab_style():
    import matplotlib.pyplot as plt

    with plt.style.context("mvdlib.style.default"):
        yield
    plt.close("all")


def label_boxes(fig: Figure, labels) -> list:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return [t.get_window_extent(renderer) for t in labels]


def test_label_lines_do_not_overlap(lab_style) -> None:
    fig, ax = plots.subplots()
    t = np.linspace(0.0, 1.0, 50)
    for i in range(5):
        ax.plot(t, t + 0.01 * i, label=f"system {i + 1}")

    labels = plots.label_lines(ax)

    assert [t.get_text() for t in labels] == [f"system {i + 1}" for i in range(5)]
    boxes = label_boxes(fig, labels)
    for lower, upper in zip(boxes, boxes[1:]):
        assert lower.y1 <= upper.y0 + 1e-6
    for text, line in zip(labels, ax.get_lines()):
        assert text.get_color() == line.get_color()
        assert text.xy[0] == pytest.approx(1.0)


def test_label_lines_fit_the_saved_figure(lab_style) -> None:
    from io import BytesIO

    import matplotlib.pyplot as plt

    fig, ax = plots.subplots()
    t = np.linspace(0.0, 1.0, 50)
    ax.plot(t, t, label="a long label for a line")
    ax.plot(t, 1.0 - t, label="another")
    ax.set_xlabel("t")
    width = fig.get_size_inches()[0]

    labels = plots.label_lines(ax)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=100)
    saved = fig.get_size_inches().copy()
    buffer.seek(0)

    assert saved[0] > width
    assert plt.imread(buffer).shape[1] == round(saved[0] * 100)
    figure = fig.bbox
    for box in label_boxes(fig, labels):
        assert figure.x0 <= box.x0 and box.x1 <= figure.x1
        assert figure.y0 <= box.y0 and box.y1 <= figure.y1


def test_label_lines_stay_apart_after_a_layout_change(lab_style) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.0, 1.5))
    t = np.linspace(0.0, 1.0, 50)
    for i in range(3):
        ax.plot(t, t + 0.02 * i, label=f"system {i + 1}")
    labels = plots.label_lines(ax)

    fig.set_size_inches(3.0, 4.0)
    boxes = label_boxes(fig, labels)

    for lower, upper in zip(boxes, boxes[1:]):
        assert lower.y1 <= upper.y0 + 1e-6
    fig.canvas.draw()
    assert not fig.stale


def test_label_lines_skips_hidden_labels(lab_style) -> None:
    ax = Figure().subplots()
    ax.plot([0, 1], [0, 1], label="_hidden")
    ax.plot([0, 1], [1, 0])
    ax.plot([0, 1], [0.5, 0.5], label="shown")

    labels = plots.label_lines(ax)

    assert [t.get_text() for t in labels] == ["shown"]


def test_label_lines_uses_the_last_finite_point(lab_style) -> None:
    ax = Figure().subplots()
    ax.plot([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, np.nan, np.nan], label="tail")
    ax.plot([0.0, 3.0], [0.0, 0.0], label="full")

    labels = {t.get_text(): t for t in plots.label_lines(ax)}

    assert labels["tail"].xy == pytest.approx((1.0, 1.0))
    assert labels["full"].xy == pytest.approx((3.0, 0.0))


def test_label_lines_respects_the_axis_limits(lab_style) -> None:
    ax = Figure().subplots()
    t = np.linspace(0.0, 10.0, 11)
    ax.plot(t, t, label="clipped")
    ax.plot(t + 20.0, t, label="outside")
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(0.0, 10.0)

    labels = plots.label_lines(ax)

    assert [t.get_text() for t in labels] == ["clipped"]
    assert labels[0].xy == pytest.approx((5.0, 5.0))


def test_label_lines_on_log_axes(lab_style) -> None:
    fig, ax = plots.subplots()
    t = np.logspace(-2, 3, 30)
    ax.loglog(t, t, label="linear")
    ax.loglog(t, 1.1 * t, label="shifted")

    labels = plots.label_lines(ax)

    assert [t.get_text() for t in labels] == ["linear", "shifted"]
    assert labels[1].xy == pytest.approx((1e3, 1.1e3))
    boxes = label_boxes(fig, labels)
    assert boxes[0].y1 <= boxes[1].y0 + 1e-6


def test_label_lines_explicit_lines_and_text_options(lab_style) -> None:
    ax = Figure().subplots()
    first, = ax.plot([0, 1], [0, 1], label="first")
    ax.plot([0, 1], [1, 0], label="second")

    labels = plots.label_lines(ax, [first], fontsize=5)

    assert [t.get_text() for t in labels] == ["first"]
    assert labels[0].get_fontsize() == 5
    assert plots.label_lines(Figure().subplots()) == []
