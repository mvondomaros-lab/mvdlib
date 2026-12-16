# Changelog

## 0.26.0

Figures are readable without colour: the style guide makes it a principle,
and new helpers label lines, add markers, and check colours.

### Added

- `label_lines(ax)` labels lines directly at their right ends, in the
  colour of each line, and moves labels apart so they do not overlap. In a
  figure from `subplots`, the figure grows to fit them.
- `MARKERS`, one marker for each colour in `LINES`, for lines that cross or
  end too close together to label, and for scatter plots.
- `BASE_LIGHT` `#7795AF`, `BASE` mixed 60 % with white, for the second group
  of grouped bars. It has a contrast ratio of 3.13 against white and stays at
  least 27 from `BASE` (CIELAB) in every simulation, 28 in greyscale. It is
  not part of `LINES` or the colour cycle.
- `simulate_cvd` shows colours or an image as seen with protanopia,
  deuteranopia, tritanopia, or in greyscale. `check_colors` finds the two
  most similar colours of a palette for each of them.
- `show_cvd` previews a figure or a raster image, such as a render of a
  molecule, and its four simulations in one row, `ACS_DOUBLE_COLUMN` wide
  by default (`width=`). A figure is left unchanged.
- The style guide has a new principle, "Readable without colour", and new
  sections on telling series apart, on checking colours, on grouped bars,
  and on scatter plots, with figures.

### Changed

- New line colours: `BASE` `#1D4E7A` (navy, formerly `#236DA6`), `H1`
  `#B3536D` (formerly `#8E274B`), `H2` `#3FA1A4` (seafoam, formerly
  `#079281`), and `H3` `#AF8513` (formerly `#BC8C06`). `INK`, `GRID`, and the
  API are unchanged, but figures look different. Smallest CIELAB distance
  between the line colours and `INK` (Machado simulation at full severity),
  before and after:
  - normal vision: 39.8 → 27.5 (`BASE` and `INK`)
  - protanopia: 6.6 (`H1` and `INK`) → 20.2 (`H1` and `H2`)
  - deuteranopia: 19.7 → 23.0 (`H1` and `H2`)
  - tritanopia: 14.3 (`BASE` and `H2`) → 22.6 (`BASE` and `INK`)
  - greyscale: 7.0 → 3.0 (`H2` and `H3`)

  `H2` and `H3` now look nearly the same in greyscale, so series need direct
  labels or markers, as the style guide requires. The line colours are no
  longer ordered by lightness: `BASE` is the darkest. Each still has a
  contrast ratio of at least 3:1 against white (lowest: `H2`, 3.07).
- `SEQ_TRIMMED` is trimmed to the lightness range of `LINES`, from the
  lightest to the darkest colour, rather than from `H3` to `H1`. Its range
  barely changes (L\* 61 to 32, formerly 61 to 33).
- The style guide website uses the new `BASE` as its accent colour.
- The style guide no longer allows colour as the only cue for up to four
  series: label lines directly or add markers. Series coloured with
  `SEQ_TRIMMED` are limited to about five, and `DIV` always needs contours.
- The style guide's line and sequential figures use direct labels instead of
  legends.
- The style guide asks for markers when lines cross repeatedly, even if
  their ends are easy to label. Data next to `BASE` goes in `H1`; `INK` is
  only for dashed references and for summary curves over pale data, such as
  a density curve on its histogram.

## 0.25.0

This release breaks compatibility.

### Changed

- `show` returns nothing instead of the list of saved files, so a notebook
  cell that ends with `show(...)` no longer prints that list below the figure
  and needs no trailing semicolon. Files are saved as
  `<folder>/<name>.<format>`.

## 0.24.1

### Fixed

- The bundled Fira Sans now takes precedence over an installed Fira Sans.
  Before, Matplotlib used an installed copy when there was one, so figures
  depended on the machine; older installed releases also made every PDF save
  log a fontTools warning ("fsSelection bits 7, 8 and 9 ...").
- The style guide figures are rendered with the bundled font.

## 0.24.0

MVDLib can now be a dependency of projects with older stacks, such as
reader-facing notebooks.

### Added

- `subplots(width=...)` saves a figure at an exact width, such as
  `ACS_SINGLE_COLUMN`: the panels keep their size and the figure is widened
  by equal margins on both sides. Wider content raises a warning.
- `show(fig, name)` displays a figure in a notebook exactly as it is saved
  and, when an output folder is set with `set_output_dir` or the
  `MVDLIB_FIGURE_DIR` environment variable, also saves it. A notebook cell can
  so be the single source of an article figure.
- The README states the public API and how versions are numbered.

### Changed

- Lower requirements: Python 3.11, Matplotlib 3.9, and NumPy 2.0. The
  minimum versions are tested in CI.
- SciPy is optional and only needed by `plot_kde`: install `mvdlib[kde]`, or
  add `scipy` to your environment. Importing MVDLib no longer imports SciPy.
- The conda package depends on `matplotlib-base` instead of `matplotlib`, so
  it no longer pulls in a GUI toolkit.

## 0.23.0

### Added

- `SHADE`, the style for shaded regions such as fit windows:
  `ax.axvspan(a, b, **SHADE)`, a 10 % tint of `BASE`. The style guide
  describes it in a new section with a figure.
- `SEQ_TRIMMED` (registered as `mvdlib_seq_trimmed`): `SEQ` trimmed to the
  lightness range of the line colours (`H3` to `H1`), for lines, bars, and
  points coloured by a value. It works with any norm and replaces the
  `SEQ(np.linspace(0.25, 1.0, n))` recipe, whose light end fell below 3:1
  contrast against white and whose dark end was as dark as `INK`.
- The style guide allows shading single-series bars and treemap tiles by
  their value with `SEQ_TRIMMED`.

### Fixed

- Math primes (`$k'$`) no longer fall back to STIX. Fira Sans has no U+2032,
  so primes are set with its modifier letter prime, U+02B9.
- Section links work on the style guide website.

## 0.22.0

MVDLib is now a plotting-only library: the lab's Matplotlib style and plotting
helpers. This release breaks compatibility.

### Removed

- The `diffusion`, `timeseries`, and `gromacs` modules, and the internal
  `_core` and `types` modules. They remain available in version 0.21.0.
- The `mvdlib-core`, `mvdlib-plots`, `mvdlib-stats`, `mvdlib-diffusion`, and
  `mvdlib-gromacs` conda packages and the pip extras. Depend on `mvdlib`.
- The seaborn dependency.
- `examples/plots.ipynb`, replaced by the style guide (`docs/styleguide.md`).

### Changed

- Retuned the line colours for colour vision deficiencies and greyscale:
  `BASE` `#236DA6`, `H1` `#8E274B`, `H2` `#079281`, `H3` `#BC8C06`.
- The colormaps are now `mvdlib_seq` and `mvdlib_div` (formerly seaborn's
  `crest` and `vlag`, which they reproduce).
- Math text is typeset in Fira Sans, matching the rest of the text.
- Data lines are thicker (1.0 pt) than axes and ticks (0.6 pt); the grid is
  solid and thin.
- Minor ticks are off by default.
- `pcolor.shading` is `auto` and `hist.bins` is `auto`.
- `FigSize` is replaced by `subplots`, which fixes the panel size (default
  2.0 × 1.5 in) instead of the figure size, so panels are equally large in
  single- and multi-panel figures.
- Figure-level labels and titles (`fig.supxlabel`, `fig.suptitle`, ...) use
  the axis label size.
- `contourplot` is now `plot_contour`, with `clabels` and `grid` options.
- `kdeplot` is now `plot_kde`. Its default grid extends three bandwidths
  beyond the data, and it can fill the area under the curve.

### Added

- Fira Sans is bundled and registered on import.
- PDF and PostScript output embed TrueType fonts, SVG output keeps text as
  text, and raster output uses 600 dpi.
- `GRID` colour constant.
- `axis_label`, `panel_labels`, and `set_nticks` helpers.
- `colorbar` helper and the `ACS_SINGLE_COLUMN` and `ACS_DOUBLE_COLUMN`
  widths.
- The style guide website at https://mvondomaros-lab.github.io/mvdlib/, which
  shows every figure at its printed size.
