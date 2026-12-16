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
from mvdlib.style import BASE, BASE_LIGHT, DIV, GRID, H1, H2, H3, INK, LINES, MARKERS, SEQ, SEQ_TRIMMED, SHADE
from mvdlib.style import check_colors, simulate_cvd
from mvdlib.style.cvd import SIMULATIONS

STYLE = files("mvdlib.style").joinpath("default.mplstyle")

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


def min_distance(simulation: np.ndarray, palette=(*LINES, INK)) -> float:
    points = [lab(simulation @ linear(c)) for c in palette]
    return min(np.linalg.norm(a - b) for a, b in combinations(points, 2))


def test_style_loads() -> None:
    with plt.style.context("mvdlib.style.default"):
        assert tuple(plt.rcParams["axes.prop_cycle"].by_key()["color"]) == LINES
        assert plt.rcParams["image.cmap"] == "mvdlib_seq"


def test_style_colours_match_colour_system() -> None:
    palette = {c.upper() for c in (INK, GRID, *LINES)}
    used = {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}", STYLE.read_text())}
    assert used == palette


def test_base_is_the_darkest_line_colour() -> None:
    """BASE carries the primary data, so it stands out most against white."""
    lightness = {c: lab(linear(c))[0] for c in LINES}
    assert min(lightness, key=lightness.get) == BASE


@pytest.mark.parametrize("color", [BASE, H1, H2, H3, INK])
def test_colours_contrast_with_white(color: str) -> None:
    luminance = (SRGB_TO_XYZ @ linear(color))[1]
    assert 1.05 / (luminance + 0.05) >= 3.0


@pytest.mark.parametrize(
    "deficiency, threshold",
    [("normal", 40.0), ("deuteranopia", 20.0), ("protanopia", 20.0), ("tritanopia", 20.0)],
)
def test_line_colours_remain_distinguishable(deficiency: str, threshold: float) -> None:
    assert min_distance(SIMULATIONS[deficiency], LINES) >= threshold


@pytest.mark.parametrize(
    "deficiency, threshold",
    [("normal", 25.0), ("deuteranopia", 20.0), ("protanopia", 20.0), ("tritanopia", 20.0)],
)
def test_line_colours_remain_distinguishable_from_ink(deficiency: str, threshold: float) -> None:
    assert min_distance(SIMULATIONS[deficiency]) >= threshold


def test_each_line_colour_has_a_marker() -> None:
    assert len(MARKERS) == len(LINES)
    assert len(set(MARKERS)) == len(MARKERS)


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
    lines = [lab(linear(c))[0] for c in LINES]
    assert lightness[0] == pytest.approx(max(lines), abs=0.5)
    assert lightness[-1] == pytest.approx(min(lines), abs=0.5)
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


@pytest.mark.parametrize("deficiency", list(SIMULATIONS))
def test_simulate_cvd_keeps_greys_grey(deficiency: str) -> None:
    greys = np.linspace(0.0, 1.0, 11)[:, np.newaxis].repeat(3, axis=1)

    simulated = simulate_cvd(greys, deficiency)

    assert simulated == pytest.approx(greys, abs=0.01)


def test_simulate_cvd_keeps_the_shape_of_images() -> None:
    rng = np.random.default_rng(0)
    image = rng.random((5, 7, 4))

    simulated = simulate_cvd(image, "deuteranopia")

    assert simulated.shape == (5, 7, 3)
    assert np.all((simulated >= 0.0) & (simulated <= 1.0))
    assert simulate_cvd(image, "normal") == pytest.approx(image[..., :3])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_simulate_cvd_reads_integer_images_and_colour_names(dtype) -> None:
    top = np.iinfo(dtype).max
    image = np.full((2, 2, 3), top, dtype=dtype)
    image[0, 0] = np.round(np.array(to_rgb(H1)) * top)

    simulated = simulate_cvd(image, "protanopia")

    assert simulated[1, 1] == pytest.approx([1.0, 1.0, 1.0], abs=0.01)
    assert simulated[0, 0] == pytest.approx(simulate_cvd(H1, "protanopia"), abs=0.01)
    assert simulate_cvd([H1, "white"], "protanopia").shape == (2, 3)
    assert simulate_cvd([H1, (1.0, 1.0, 1.0)], "protanopia")[1] == pytest.approx([1.0] * 3, abs=0.01)


def test_simulate_cvd_rejects_ambiguous_integers() -> None:
    with pytest.raises(ValueError, match="uint8 or uint16"):
        simulate_cvd(np.array([[255, 0, 0]]), "protanopia")


def test_simulate_cvd_greyscale_matches_lightness() -> None:
    grey = simulate_cvd(H2, "greyscale")

    assert grey == pytest.approx([grey[0]] * 3)
    assert colors.lightness([grey])[0] == pytest.approx(colors.lightness([H2])[0], abs=0.01)


def test_simulate_cvd_rejects_unknown_deficiencies() -> None:
    with pytest.raises(ValueError, match="deficiency must be one of"):
        simulate_cvd(H1, "achromatopsia")
    with pytest.raises(ValueError, match="length 3 or 4"):
        simulate_cvd(np.zeros((2, 5)), "protanopia")


def test_check_colors_finds_the_closest_pair() -> None:
    palette = {"base": BASE, "h1": H1, "h2": H2, "h3": H3, "ink": INK}

    closest = check_colors(palette)

    assert set(closest) == set(SIMULATIONS)
    for deficiency, (distance, a, b) in closest.items():
        assert distance == pytest.approx(min_distance(SIMULATIONS[deficiency], palette.values()))
        pair = [lab(SIMULATIONS[deficiency] @ linear(palette[name])) for name in (a, b)]
        assert distance == pytest.approx(np.linalg.norm(pair[0] - pair[1]))


def test_check_colors_flags_red_and_green_for_deuteranopia() -> None:
    closest = check_colors(["#D62728", "#2CA02C", "#1F77B4"])

    distance, a, b = closest["deuteranopia"]
    assert {a, b} == {"#D62728", "#2CA02C"}
    assert distance < 10.0
    assert closest["normal"][0] > 50.0


def test_check_colors_needs_two_colours() -> None:
    with pytest.raises(ValueError, match="at least two"):
        check_colors([BASE])


def test_base_light_is_a_tint_of_base() -> None:
    mix = 0.4 + 0.6 * np.array(to_rgb(BASE))
    assert np.allclose(to_rgb(BASE_LIGHT), mix, atol=0.5 / 255)
    assert BASE_LIGHT not in LINES


def test_base_light_contrasts_with_white() -> None:
    luminance = (SRGB_TO_XYZ @ linear(BASE_LIGHT))[1]
    assert 1.05 / (luminance + 0.05) >= 3.0


@pytest.mark.parametrize("deficiency", list(SIMULATIONS))
def test_base_light_remains_distinguishable_from_base(deficiency: str) -> None:
    assert min_distance(SIMULATIONS[deficiency], (BASE, BASE_LIGHT)) >= 20.0
