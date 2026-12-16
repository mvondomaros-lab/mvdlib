# MVDLib

[![made-with-python](https://img.shields.io/badge/Made%20with-Python-green.svg)](https://www.python.org/)
[![MIT license](https://img.shields.io/badge/License-MIT-green.svg)](https://lbesson.mit-license.org/)

The lab's Matplotlib plotting style and plotting helpers. Use it so that
figures across lab projects and publications share one consistent look.

<img src="docs/figures/columns.png" alt="Example figure" width="670">

## Installation

### Pixi (recommended)

After configuring the lab Pixi channel (see
[mvondomaros-lab.github.io](https://mvondomaros-lab.github.io)), install with:

```console
pixi add mvdlib
```

### PyPI

```console
pip install mvdlib
pip install "mvdlib[kde]"  # with SciPy, for plot_kde
```

MVDLib needs Python 3.11 or later, NumPy 2.0, and Matplotlib 3.9. SciPy (1.13
or later) is optional: only `plot_kde` uses it.

## Usage

```python
import matplotlib.pyplot as plt

from mvdlib.plots import axis_label, set_nticks, subplots
from mvdlib.style import BASE

plt.style.use("mvdlib.style.default")

fig, ax = subplots()  # a 2.0 × 1.5 in panel; the figure fits around it
ax.plot(t, energy, color=BASE)
ax.set_xlabel(axis_label("t", "ns"))
ax.set_ylabel(axis_label("E", "kJ mol^{-1}"))
set_nticks(ax)
fig.savefig("energy.pdf")
```

In a notebook, `show(fig, "energy")` displays the figure and, when an output
folder is set (`set_output_dir` or `MVDLIB_FIGURE_DIR`), saves it too.

The [style guide](https://mvondomaros-lab.github.io/mvdlib/) explains the
conventions, with examples at their printed size
([source](docs/styleguide.md)).

## Contents

- `mvdlib.style`
  - `default.mplstyle`: the style sheet, activated with
    `plt.style.use("mvdlib.style.default")`.
  - The colour system: `INK`, `GRID`, `BASE`, `BASE_LIGHT` for the second
    group of grouped bars, the highlights `H1`–`H3`, the
    colour cycle `LINES`, the colormaps `SEQ` and `DIV` for fields and
    `SEQ_TRIMMED`, trimmed to the line colours' lightness, for lines, bars,
    and points coloured by a value (registered
    as `mvdlib_seq`, `mvdlib_div`, and `mvdlib_seq_trimmed`), and `SHADE`, the
    style for shaded regions.
  - `MARKERS`: one marker for each colour in `LINES`, to tell series apart
    without colour.
  - `simulate_cvd` and `check_colors`: simulate colour vision deficiencies
    and greyscale, and find the most similar colours of a palette.
  - Fira Sans, bundled and registered on import, with math primes (`$k'$`)
    set in Fira Sans too.
- `mvdlib.plots`
  - `subplots`: figures with fixed panel sizes, so panels are equally large
    across figures, optionally saved at an exact width (`width=`);
    `PANEL` and the `ACS_*_COLUMN` widths.
  - `show`, `set_output_dir`, `get_output_dir`: display a figure in a
    notebook and save it at its final size.
  - `show_cvd`: preview a figure or an image with colour vision deficiencies
    and in greyscale, side by side in one row.
  - `colorbar`: a colour bar that does not shrink its panel.
  - `axis_label`: *quantity / unit* axis labels.
  - `label_lines`: label lines directly at their ends.
  - `panel_labels`: (a), (b), ... panel labels.
  - `set_nticks`: limit the number of major ticks.
  - `plot_contour`: a colour mesh with contour lines.
  - `plot_kde`: a kernel density estimate.

## Public API and versioning

The public API is what `mvdlib.style` and `mvdlib.plots` export (their
`__all__`, listed above) and the style name `mvdlib.style.default`. Modules
and names starting with an underscore, the layout engine class, and the
module-level constants of `mvdlib.plots.layout` other than `PANEL` and
`ACS_*_COLUMN` are internal.

Until 1.0, a minor release (0.x → 0.x+1) may change the public API or the
look of figures; patch releases (0.x.y) do not. Depend on a minor series, for
example `mvdlib >=0.26, <0.27`, and record the exact version in your lock
file. Every change is listed in the [changelog](CHANGELOG.md).

## Development

```console
pixi run pytest        # run the tests
pixi run gallery       # re-render docs/figures after changing the style
pixi run site          # build the style guide website into site/
```

## License

MIT. The bundled Fira Sans fonts are licensed under the SIL Open Font License
1.1 (`mvdlib/style/fonts/OFL.txt`). The colormaps are derived from seaborn
(BSD 3-Clause License).
