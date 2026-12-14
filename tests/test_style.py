import re
from importlib.resources import files
from itertools import combinations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import font_manager
from matplotlib.colors import to_rgb

import mvdlib.style.colors as colors
from mvdlib.style import BASE, DIV, GRID, H1, H2, H3, INK, LINES, SEQ, SEQ_TRIMMED, SHADE

STYLE = files("mvdlib.style").joinpath("default.mplstyle")

# Colour vision deficiency simulation matrices for linear sRGB at full
# severity (Machado, Oliveira, and Fernandes, 2009).
CVD = {
    "deuteranopia": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
    "protanopia": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "tritanopia": [
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ],
}
SRGB_TO_XYZ = np.array(
    [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
)
WHITE = np.array([0.9505, 1.0, 1.089])


def linear(color: str) -> np.ndarray:
    c = np.array(to_rgb(color))
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(rgb: np.ndarray) -> np.ndarray:
    xyz = SRGB_TO_XYZ @ np.clip(rgb, 0.0, 1.0) / WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def min_distance(simulation: np.ndarray) -> float:
    points = [lab(simulation @ linear(c)) for c in LINES]
    return min(np.linalg.norm(a - b) for a, b in combinations(points, 2))


def test_style_loads() -> None:
    with plt.style.context("mvdlib.style.default"):
        assert tuple(plt.rcParams["axes.prop_cycle"].by_key()["color"]) == LINES
        assert plt.rcParams["image.cmap"] == "mvdlib_seq"


def test_style_colours_match_colour_system() -> None:
    palette = {c.upper() for c in (INK, GRID, *LINES)}
    used = {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}", STYLE.read_text())}
    assert used == palette


def test_line_colours_are_ordered_by_lightness() -> None:
    lightness = [lab(linear(c))[0] for c in (H1, BASE, H2, H3)]
    assert np.all(np.diff(lightness) >= 6.0)


@pytest.mark.parametrize("color", [BASE, H1, H2, H3, INK])
def test_colours_contrast_with_white(color: str) -> None:
    luminance = (SRGB_TO_XYZ @ linear(color))[1]
    assert 1.05 / (luminance + 0.05) >= 3.0


@pytest.mark.parametrize(
    "deficiency, threshold",
    [("normal", 40.0), ("deuteranopia", 15.0), ("protanopia", 15.0), ("tritanopia", 10.0)],
)
def test_line_colours_remain_distinguishable(deficiency: str, threshold: float) -> None:
    simulation = np.eye(3) if deficiency == "normal" else np.array(CVD[deficiency])
    assert min_distance(simulation) >= threshold


def test_colormaps_are_registered() -> None:
    assert SEQ == mpl.colormaps["mvdlib_seq"]
    assert DIV == mpl.colormaps["mvdlib_div"]
    assert mpl.colormaps["mvdlib_seq_r"].N == SEQ.N == 256
    assert mpl.colormaps["mvdlib_div_r"].N == DIV.N == 256


def test_seq_trimmed_spans_the_line_colours_lightness() -> None:
    assert SEQ_TRIMMED == mpl.colormaps["mvdlib_seq_trimmed"]
    assert mpl.colormaps["mvdlib_seq_trimmed_r"].N == SEQ_TRIMMED.N == SEQ.N

    samples = SEQ_TRIMMED(np.linspace(0.0, 1.0, SEQ_TRIMMED.N))[:, :3]
    lightness = np.array([lab(linear(c))[0] for c in samples])
    assert np.all(np.diff(lightness) < 0.1)
    assert lightness[0] == pytest.approx(lab(linear(H3))[0], abs=0.5)
    assert lightness[-1] == pytest.approx(lab(linear(H1))[0], abs=0.5)
    assert lightness[-1] > lab(linear(INK))[0] + 10.0

    luminance = np.array([(SRGB_TO_XYZ @ linear(c))[1] for c in samples])
    assert np.all(1.05 / (luminance + 0.05) >= 3.0 - 0.02)


def test_colormap_registration_is_idempotent() -> None:
    assert colors._register("mvdlib_seq", ("#000000", "#FFFFFF")) == SEQ


def test_bundled_fonts_are_registered() -> None:
    bundled = files("mvdlib.style").joinpath("fonts")
    names = {f.fname for f in font_manager.fontManager.ttflist}
    for path in bundled.iterdir():
        if path.name.endswith(".ttf"):
            assert str(path) in names


def test_style_resolves_text_and_math_to_fira_sans() -> None:
    with plt.style.context("mvdlib.style.default"):
        for prop in (
            font_manager.FontProperties(family=["sans-serif"]),
            plt.rcParams["mathtext.rm"],
            plt.rcParams["mathtext.it"],
        ):
            path = font_manager.findfont(prop, fallback_to_default=False)
            assert "FiraSans" in path.replace(" ", "")


def test_style_exports_editable_text() -> None:
    with plt.style.context("mvdlib.style.default"):
        assert plt.rcParams["pdf.fonttype"] == 42
        assert plt.rcParams["ps.fonttype"] == 42
        assert plt.rcParams["svg.fonttype"] == "none"
        assert plt.rcParams["savefig.dpi"] >= 300


@pytest.fixture
def pdf_fonts(tmp_path):
    def render(label: str) -> set[str]:
        with plt.style.context("mvdlib.style.default"):
            fig = plt.figure(figsize=(1.0, 1.0))
            fig.text(0.1, 0.5, label)
            path = tmp_path / "label.pdf"
            fig.savefig(path)
            plt.close(fig)
        return set(re.findall(rb"/FontName /\w+\+([\w-]+)", path.read_bytes()))

    return render


@pytest.mark.parametrize("label", [r"$k'$", r"$f''(x)$", r"$x'_i$", r"$x'^2$"])
def test_math_primes_render_in_fira_sans(pdf_fonts, label: str) -> None:
    fonts = {f.decode() for f in pdf_fonts(label)}
    assert fonts and all(f.startswith("FiraSans") for f in fonts), fonts


def test_math_prime_matches_modifier_letter_prime() -> None:
    """``$k'$`` renders like the manual workaround ``$kʹ$``."""
    from matplotlib.mathtext import MathTextParser

    parser = MathTextParser("path")
    with plt.style.context("mvdlib.style.default"):
        prime = parser.parse(r"$k'$", dpi=72)
        modifier = parser.parse("$kʹ$", dpi=72)
    assert prime.width == pytest.approx(modifier.width)
    assert prime.height == pytest.approx(modifier.height)


def test_math_prime_is_unchanged_in_fonts_with_u2032() -> None:
    """Fonts that have U+2032, such as DejaVu Sans, keep the superscript prime."""
    from matplotlib.mathtext import MathTextParser

    parser = MathTextParser("path")
    with plt.style.context("default"):
        prime = parser.parse(r"$k'$", dpi=72)
        superscript = parser.parse(r"$k^{\prime}$", dpi=72)
    assert prime.width == pytest.approx(superscript.width)


def test_shade_tints_base() -> None:
    assert SHADE == {"color": BASE, "alpha": 0.1, "linewidth": 0}


FACES = [("normal", "normal"), ("bold", "normal"), ("normal", "italic"), ("bold", "italic")]


def bundled_font_dir():
    return files("mvdlib.style").joinpath("fonts")


@pytest.mark.parametrize("weight, style", FACES)
def test_bundled_fonts_take_precedence(weight: str, style: str) -> None:
    """An installed Fira Sans must not replace the bundled one."""
    from pathlib import Path

    from mvdlib.style._fonts import register_fonts

    manager = font_manager.fontManager
    original = list(manager.ttflist)
    try:
        # Simulate an installed copy, listed first as Matplotlib lists them.
        bundled = [f for f in manager.ttflist if "mvdlib" in f.fname]
        manager.ttflist = [
            *(type(f)(**{**f.__dict__, "fname": "/installed/" + Path(f.fname).name}) for f in bundled),
            *manager.ttflist,
        ]
        register_fonts()

        prop = font_manager.FontProperties(family="Fira Sans", weight=weight, style=style)
        found = Path(manager.findfont(prop, fallback_to_default=False))
        assert found.parent == Path(str(bundled_font_dir()))
        assert len([f for f in manager.ttflist if "mvdlib" in f.fname]) == len(bundled)
    finally:
        manager.ttflist = original
        register_fonts()


def test_saving_pdf_logs_no_font_warnings(caplog) -> None:
    from io import BytesIO

    with plt.style.context("mvdlib.style.default"), caplog.at_level("WARNING"):
        fig, ax = plt.subplots()
        ax.set_title("Title", fontweight="bold")
        ax.set_xlabel("$k'$ italic", fontstyle="italic")
        fig.savefig(BytesIO(), format="pdf")
        plt.close(fig)

    assert not [r for r in caplog.records if r.name.startswith("fontTools")]
