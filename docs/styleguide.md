# Style guide

How we make figures in the lab. The style sheet handles most of it; this guide
covers the choices it cannot make for you. Every figure below is rendered by
[`gallery.py`](gallery.py); regenerate them with `pixi run gallery`.

The figures are shown at their printed size, at 96 px per inch, so text sizes,
line weights, and panels compare across figures. Markdown viewers such as
GitHub and VS Code shrink figures wider than the text column; the
[website](https://mvondomaros-lab.github.io/mvdlib/) never does, and is the
reference for judging sizes.

```python
import matplotlib.pyplot as plt

from mvdlib.plots import (
    ACS_SINGLE_COLUMN,
    axis_label,
    colorbar,
    label_lines,
    panel_labels,
    set_nticks,
    show,
    show_cvd,
    subplots,
)
from mvdlib.style import BASE, BASE_LIGHT, H1, H2, H3, INK, LINES, MARKERS, SEQ, SEQ_TRIMMED, DIV, SHADE
from mvdlib.style import check_colors

plt.style.use("mvdlib.style.default")
```

## Principles

- **Data over decoration.** Structure (axes, ticks, text) is drawn in a muted
  ink, thinner than the data. Grids are faint, top and right spines are
  removed, and legends have no frame.
- **One colour by default.** Draw data in `BASE`. Add a highlight only when it
  carries meaning.
- **Readable without colour.** Colour supports a distinction but never
  carries it alone. When a panel shows several series, each also has a label
  or a marker, so the figure works in greyscale and for readers with colour
  vision deficiencies.
- **Print first.** Sizes, fonts, and line weights are chosen for a printed
  journal column at 100 % scale, not for the screen.

## Figure size

Fix the size of the panels, not of the figure. A panel is the visible axes
box, the area inside the axis lines; it is what the reader compares between
figures. Create figures with `subplots`, which keeps every panel at the same
size and grows the figure around it to fit tick labels, axis labels, titles,
and colour bars:

```python
fig, ax = subplots()                             # one 2.0 × 1.5 in panel
fig, axes = subplots(1, 3, sharey=True)          # three of them
fig, ax = subplots(panel=(1.5, 1.5))             # a square map
fig, ax = subplots(max_width=ACS_SINGLE_COLUMN)  # warn if too wide
fig, ax = subplots(width=ACS_SINGLE_COLUMN)      # exactly one column wide
```

Use one panel size for all figures of a paper, so that single- and
multi-panel figures sit side by side at the same scale. Pick it from the most
crowded layout the paper needs. For ACS journals (at most 240 pt, 3.33 in, for
one column and 504 pt, 7 in, for two), with the style's 9 pt text:

| Widest layout in the paper | Largest panel width |
| --- | --- |
| 1 panel in a single column | 2.7 in |
| 1 panel with a colour bar in a single column | 2.25 in |
| 2 panels with separate y-axes in a double column | 2.9 in |
| 3 panels with a shared y-axis in a double column | 2.0 in |
| 3 panels with separate y-axes in a double column | 1.7 in |
| 4 panels with a shared y-axis in a double column | 1.45 in |

The default panel, `PANEL = (2.0, 1.5)`, fits three panels in a row. Journal
column widths are maximums: a figure narrower than the column is fine. For
other journals, pass their widths as `max_width`.

To save a figure at exactly the column width, pass the width as `width`
instead. The figure keeps its panel size and is widened by equal margins on
both sides, so it is placed in the column at 100 % scale and the panels still
match those of the other figures. If the content is wider, the figure keeps
its width and `subplots` warns, as with `max_width`.

The style meets ACS's minimums with room to spare: text is 9 pt (legends
8 pt) against a minimum of 4.5 pt, and the thinnest lines (grid, minor ticks)
are 0.5 pt, the minimum line weight.

Plain `plt.subplots` figures use constrained layout, which fits panels into a
fixed figure size. Use them for quick looks, not for publication.

## Axis labels

Label axes as *quantity / unit* (ISO 80000-1): the quantity divided by its unit
is a pure number, which is what the tick labels show. Write negative exponents
instead of fractions in the unit.

```python
ax.set_xlabel(axis_label("t", "ns"))           # t / ns
ax.set_ylabel(axis_label("E", "kJ mol^{-1}"))  # E / kJ mol⁻¹
ax.set_ylabel(axis_label(r"\rho"))             # dimensionless: ρ
```

The quantity is set in italics and the unit upright, both in Fira Sans.
Prefer symbols over words for quantities, and explain them in the caption.

Primes work as in LaTeX: `$k'$`, `$f''(x)$`, `$x'_i$`. Fira Sans has no math
prime (U+2032), so the style sets them with its modifier letter prime
(U+02B9) instead of falling back to another font. To check that a PDF embeds
only Fira Sans, run `strings figure.pdf | grep FontName`.

Keep tick labels sparse: `set_nticks(ax)` limits each axis to at most six
intervals at round values.

## Colours

<img src="figures/lines.png" alt="Line colours" width="284">

| Name | Role |
| --- | --- |
| `INK` `#30343A` | Text, axes, ticks, dashed references, and summary curves over pale data. |
| `BASE` `#1D4E7A` | Primary data. Most figures need nothing else. |
| `BASE_LIGHT` `#7795AF` | Second group of grouped bars, next to `BASE`. Not a line colour. |
| `H1` `#B3536D` | First highlight. |
| `H2` `#3FA1A4` | Second highlight. |
| `H3` `#AF8513` | Third highlight. |
| `GRID` `#E9E9E9` | Grid lines. |

`LINES` is the colour cycle: `BASE`, `H1`, `H2`, `H3`. The line colours stay
distinguishable from each other and from `INK` under simulated protanopia,
deuteranopia, and tritanopia, with a CIELAB distance of at least 20; the
closest pair is `H1` and `H2` under protanopia. The test suite checks this.
`BASE` is the darkest line colour, so the primary data stands out most. In
greyscale, `H2` and `H3` look nearly the same (L\* 61 and 58), so colour alone
is not enough: give every series a second cue (next section). For more than
four series, use small multiples or a sequential colormap (below).

## Telling series apart

<img src="figures/markers.png" alt="Markers" width="253">

In order of preference:

1. **One colour, or small multiples.** If the series need not share a panel,
   give each its own.
2. **Direct labels.** Call `label_lines(ax)` last, after the axis limits are
   set. It writes each line's label at its right end, in the line's colour,
   and moves labels apart so they do not overlap. Keep all lines solid and
   equally thick.
3. **Markers.** If lines cross repeatedly, add sparse markers from
   `MARKERS`, even if their ends are easy to label; also if they end too
   close together for labels. `MARKERS` pairs one marker with each colour in
   `LINES`. Mark only every few points, and show the markers in the legend.
4. **Not dashes, not `INK`.** Dashes are for references and guides in `INK`,
   not for data series. Data next to `BASE` goes in `H1`, not in `INK`, which
   is nearly as dark. `INK` draws dashed references and summary curves over
   pale data, such as a density curve on its histogram.

```python
for i, (y, color, marker) in enumerate(zip(ys, LINES, MARKERS)):
    ax.plot(t, y, color=color, marker=marker, markersize=3, markevery=(10 * i, 40), label=...)
ax.legend()
```

The offset in `markevery` differs per series, so markers do not stack.

## Checking colours

<img src="figures/cvd.png" alt="Simulated colour vision deficiencies" width="672">

Palettes the style does not provide, such as the colours of molecules in a
render or of components in a snapshot, need checking. Vary lightness, not
only hue, then check the colours and the finished image:

```python
check_colors({"water": "#5DA5DA", "ion": "#F15854", "protein": "#B2912F"})
# {"normal": (59.7, "ion", "protein"), ...,
#  "greyscale": (3.2, "ion", "protein")}

show_cvd(fig)                 # a figure, left unchanged
show_cvd("render.png")        # or an image, e.g. from VMD
```

`check_colors` returns the closest pair and its distance (CIE76, in CIELAB)
for normal vision, each deficiency, and greyscale. Below about 10, change a
colour or add a second cue. Here, `ion` and `protein` look alike in
greyscale, so one of them should be lighter or darker.

`show_cvd` returns a new figure with the original and the four simulations
in one row, as above for the line colours. The row is `ACS_DOUBLE_COLUMN`
wide by default, so the previews are smaller than printed; pass a larger
`width`, about five times that of the figure, to see them at their printed
size. Above, the source is a small panel with short labels, so it stays
legible at a fifth of the row. Check that every series, region, or component
can still be identified.

## Highlights and transparency

<img src="figures/highlight.png" alt="Highlights" width="251">

De-emphasise individual traces with thin, transparent `BASE` lines, reserve a
highlight for the aggregate, and draw references in dashed `INK`. Use `zorder`
to put the highlight on top.

## Uncertainty

<img src="figures/uncertainty.png" alt="Uncertainty band" width="250">

Show uncertainty as a transparent band in the colour of its line, and say in
the legend or caption what the band means (standard deviation, standard error,
confidence interval).

## Shaded regions

<img src="figures/regions.png" alt="Shaded region" width="239">

Mark a region of an axis that belongs to no single line, such as a fit
window, an excluded range, or an equilibration period, with a light tint of
`BASE`: `ax.axvspan(t_min, t_max, **SHADE)` (or `axhspan`). `SHADE` is
`BASE` at 10 % opacity without an edge; do not use grey, which competes with
the grid. Name the region in the legend or the caption.

## Sequential colours

<img src="figures/sequential.png" alt="Sequential colours" width="284">

When series are ordered by a hidden variable, such as temperature or time,
sample their colours from `SEQ_TRIMMED` instead of the colour cycle:
`SEQ_TRIMMED(np.linspace(0, 1, n))`. Use at most about five such series, and
label them directly with `label_lines` or add a colour bar: neighbouring
shades are hard to match to a legend.

`SEQ_TRIMMED` is `SEQ` trimmed to the lightness range of the line colours,
from the lightest (`H2`) to the darkest (`BASE`): the light end of `SEQ` is
too faint for lines, bars, and points, and its dark end is as dark as `INK`,
so it would read as structure. Use `SEQ` for fields (maps, contours) and
`SEQ_TRIMMED` whenever discrete marks are coloured by a value, such as ordered series, bars
(see [Bars](#bars)), or a scatter plot. Being a colormap, it takes any norm and
gives a matching colour bar:

```python
from matplotlib.colors import Normalize

norm = Normalize(0, values.max())  # or LogNorm, or a range shared across panels
ax.bar(x, values, color=SEQ_TRIMMED(norm(values)))
sc = ax.scatter(x, y, c=values, cmap=SEQ_TRIMMED, norm=norm)
colorbar(ax, sc)
```

## Multi-panel layouts

<img src="figures/columns.png" alt="Columns" width="670">

Arrange panels in columns to share the y-axis and in rows to share the x-axis,
and label each shared axis once with `fig.supxlabel` or `fig.supylabel`.
Label panels with `panel_labels(axes)`, which prefixes the bold left-aligned
title, e.g. *(a) system 1*.

<img src="figures/rows.png" alt="Rows" width="252">

## Maps and contours

<img src="figures/contours.png" alt="Contours" width="248">

Show a function of two variables as a colour mesh with contour lines, and
always add a colour bar with `colorbar(ax, mesh)`, which places it next to
the panel without shrinking it. `plot_contour` draws a semi-transparent mesh
so the contours stay legible; the colour bar inherits the transparency.

When both axes share a unit, use `ax.set_aspect("equal")` on a square panel,
e.g. `subplots(panel=(1.5, 1.5))`, the default panel height squared. On other
panels, `subplots` keeps the panel size and extends the data limits instead.

<img src="figures/diverging.png" alt="Diverging colours" width="253">

Use `DIV` for data that diverge from a meaningful centre, such as differences
or free energies relative to a reference, and centre the colormap on it with
`norm=CenteredNorm()`. Always draw contours with `DIV`: its two ends look
alike in greyscale, and the dashed negative contours carry the sign.

## Bars

<img src="figures/bars.png" alt="Bars" width="234">

Write the values on the bars with `ax.bar_label` and drop the vertical grid.
Bars start at zero; if they cannot, use points instead.

A single series may also shade its bars (or the tiles of a treemap) by their
own value: `color=SEQ_TRIMMED(values / values.max())`. The shade repeats the
length, but it guides the eye to the largest values. Note in the caption that
the shading repeats the value, and write labels on light bars in `INK`
rather than white.

<img src="figures/grouped_bars.png" alt="Grouped bars" width="234">

For two groups, draw the first in `BASE` and the second in `BASE_LIGHT`, a
60 % tint of `BASE` that keeps 3:1 contrast against white and stays distinct
in greyscale. Draw no outlines, leave a thin white gap between the bars of a
pair, and place the legend where it covers no data:

```python
ax.bar(x - (w + gap) / 2, first, w, color=BASE, linewidth=0, label=...)
ax.bar(x + (w + gap) / 2, second, w, color=BASE_LIGHT, linewidth=0, label=...)
```

## Scatter plots

<img src="figures/scatter.png" alt="Scatter plot" width="244">

Give each series its own marker from `MARKERS`, in its colour from `LINES`.
Where points overlap, mix filled and open symbols
(`markerfacecolor="none"`), so both series stay visible and readable in
greyscale.

## Distributions

<img src="figures/density.png" alt="Distributions" width="239">

Show a distribution as a histogram with a kernel density estimate on top.
`plot_kde` extends the curve three bandwidths beyond the data, so it decays to
zero, and draws it filled with `fill=True`.

## Logarithmic axes

<img src="figures/logscale.png" alt="Logarithmic axes" width="243">

Minor ticks are off by default. Turn them on with `ax.minorticks_on()` on
logarithmic axes, where they show the scale. Draw a power-law guide in dashed
`INK`.

## Legends

Label a few lines directly with `label_lines` rather than with a legend
(see [Telling series apart](#telling-series-apart)). Use a legend for
markers, bands, regions, and lines that end too close together.

Legends are frameless and use 8 pt text. Place them where they cover no data,
and order their entries as the series appear in the plot. If no corner is
free, put the legend beside the panel with
`ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))`; `subplots` widens
the figure to fit it and keeps the panel size.

## Saving figures

```python
fig.savefig("figure.pdf")  # vector, for submission
fig.savefig("figure.png")  # raster, 600 dpi
```

Prefer PDF or SVG. The style embeds fonts as TrueType (`pdf.fonttype: 42`),
which journals accept and which keeps text editable in Illustrator or
Inkscape. Raster output uses 600 dpi. Do not use `bbox_inches="tight"`:
`subplots` already fits the figure to its content, and cropping would change
the printed size.

### From notebooks

`show` lets a notebook cell be the single source of an article figure. It
displays the figure and, when an output folder is configured, also saves it:

```python
fig, ax = subplots(width=ACS_SINGLE_COLUMN)
...
show(fig, "fig2-diffusion")  # writes fig2-diffusion.pdf if a folder is set
```

Set the folder with `set_output_dir("figures")` or the environment variable
`MVDLIB_FIGURE_DIR`. Without one, readers who run the notebook just see the
figure; with it, the article build gets the files at their final size. Pass
`formats=("pdf", "png")` for more formats.

In a notebook, `show` displays the figure exactly as it is saved, uncropped
(the notebook's own inline display crops it with `bbox_inches="tight"`). It
uses the style's display resolution, `figure.dpi: 140`, so a single-column
figure is about 470 px wide and 9 pt text about 17 px high: readable without a
notebook-specific setting. Pass `dpi` to change it; the image is rendered at
twice that resolution to stay sharp on high-resolution screens.
