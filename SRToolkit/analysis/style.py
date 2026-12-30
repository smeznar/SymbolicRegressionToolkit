"""The look that all figures of a paper share.

A [PlotStyle][SRToolkit.analysis.style.PlotStyle] sets the order, colours and names of the approaches and the
size and font of the figures. Make one per paper with [make_style][SRToolkit.analysis.style.make_style] and pass
it to every plot:

```python
style = make_style(runs, order=["GP", "DSR"], labels={"GP": "Ours"}, width=7)
figure = success_curve(runs).plot("NG-9", style=style)
style.save(figure, "success.pdf")
```

**Colours.** Each approach gets its colour and marker by its place in ``order``, also when others are not
drawn. A plot without a style makes its own from the approaches of its analysis, so another selection of runs can
change the colours.

**Several plots in one figure.** A plot of an analysis shows one thing. Inside the ``with`` block of
[figure][SRToolkit.analysis.style.PlotStyle.figure], each plot takes the next empty place, has the style of the
figure, and shares its legend:

```python
with style.figure(rows=2, columns=3) as (figure, axes):
    for name in ["NG-1", "NG-2", "NG-3", "NG-4"]:
        curves.plot(name)
    curves.average().plot(ax=axes[5])           # a place of your choice
    axes[4].plot(x, y, **style.look("GP"))      # a drawing of your own
```

For places of different sizes, make the axes with matplotlib and pass each plot its ``ax``.

**Sizes.** ``width`` and ``font_size`` are those in print, so include the figure without scaling it.

**Fonts.** ``"sans"`` and ``"serif"`` (similar to Times) work everywhere. ``"latex"`` lets LaTeX set the text,
which matches a LaTeX paper best, but it is slow and LaTeX must be installed: use it for the final figures.
"""

import dataclasses
import math
import os
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D

from SRToolkit.analysis.runs import Runs, select
from SRToolkit.evaluation.results import Results
from SRToolkit.experiments.experiment_grid import ExperimentGrid
from SRToolkit.utils.types import EvalResult

if TYPE_CHECKING:
    from SRToolkit.analysis.base import Analysis

# Neighbouring colours stay apart for colour-blind readers, in this order only.
_PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
# One less than the colours, so that colour and marker together repeat only after 56 approaches.
_MARKERS = "os^DvPX"
_INK, _GRID, _GREY = "#404040", "#e6e6e6", "#c4c4c4"
_FONTS: dict[str, dict[str, Any]] = {
    "sans": {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "text.usetex": False},
    "serif": {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "text.usetex": False},
    "latex": {"font.family": "serif", "text.usetex": True},
}
_LATEX = str.maketrans(
    {c: f"\\{c}" for c in "&%$#_{}"}
    | {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    | {"<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}
)


@dataclass
class _OpenFigure:
    """The figure of the ``with`` block that is being run, for the plots in it."""

    # The style whose figure this is. A plot that is passed it uses the one below instead.
    given: "PlotStyle"
    # The same, with the approaches of all plots so far, so that they have the same colours in each.
    style: "PlotStyle"
    axes: list[Axes]
    # Whether a plot took the next empty place. If not, the user chose all places, and empty ones stay.
    auto_placed: bool = False
    # Those for the shared legend.
    approaches: list[str] = field(default_factory=list)
    # The plots by what their x axis measures (e.g. "proposed"), which get the same limits; see Analysis._share_x.
    ranges: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def next_place(self) -> Axes:
        for ax in self.axes:
            if not ax.has_data():
                self.auto_placed = True
                return ax
        raise ValueError(f"[PlotStyle.figure] All {len(self.axes)} places of the figure are filled.")

    def share_x(self) -> None:
        """Give plots that measure the same the same limits, except where the user has changed them."""
        for plots in self.ranges.values():
            plots = [plot for plot in plots if plot["ax"].get_xlim() == plot["limits"]]
            if plots:
                low = min(plot["limits"][0] for plot in [p for p in plots if p["has_start"]] or plots)
                high = max(plot["limits"][1] for plot in plots)
                for plot in plots:
                    plot["draw"]((low, high))
                    plot["ax"].set_xlim(low, high)


_open_figure: ContextVar[_OpenFigure | None] = ContextVar("open_figure", default=None)


@dataclass(frozen=True)
class PlotStyle:
    """The look of figures; made by [make_style][SRToolkit.analysis.style.make_style].

    Attributes:
        order: The approaches in the order of legends and axes, which also gives each its colour and
            marker. Approaches of a plot that are not in it come after it.
        colors: Colours of approaches that should not get theirs from ``palette``.
        palette: The colours given out in ``order``. After the last they repeat with another marker.
        labels: Names to show instead of those of the approaches. With ``font="latex"`` they are LaTeX.
        highlight: Approaches to keep in colour; all others are grey. ``None``: all in colour.
        width: Width of a figure in print, in inches.
        font_size: Font size in print, in points. ``None``: your matplotlib setting.
        font: ``"sans"``, ``"serif"`` or ``"latex"``.
        rc: Other matplotlib settings (``rcParams``), which replace those of the style.

    Raises:
        ValueError: If ``font`` is unknown, ``palette`` is empty, or ``width`` is not positive.
        TypeError: If ``order``, ``highlight`` or ``palette`` is a single name instead of a list.
    """

    order: Sequence[str] | None = None
    colors: Mapping[str, str] = field(default_factory=dict)
    palette: Sequence[str] = _PALETTE
    labels: Mapping[str, str] = field(default_factory=dict)
    highlight: Sequence[str] | None = None
    width: float = 3.4
    font_size: float | None = 8
    font: Literal["sans", "serif", "latex"] = "sans"
    rc: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("order", "highlight", "palette"):
            if isinstance(value := getattr(self, name), str):  # it would be taken for a list of letters
                raise TypeError(f"[PlotStyle] {name} must be a list, e.g. {name}=[{value!r}], got {value!r}.")
        if self.font not in _FONTS:
            raise ValueError(f"[PlotStyle] Unknown font {self.font!r}; expected one of {sorted(_FONTS)}.")
        if not self.palette:
            raise ValueError("[PlotStyle] palette has no colours.")
        if not self.width > 0:
            raise ValueError(f"[PlotStyle] width must be positive, got {self.width}.")

    def replace(self, **changes: Any) -> "PlotStyle":
        """Return a copy with other values for the given attributes.

        Args:
            **changes: The new values, by attribute.

        Returns:
            The new style.

        Examples:
            >>> PAPER.replace(width=7).width
            7
        """
        return dataclasses.replace(self, **changes)

    def look(self, approach: str) -> dict[str, Any]:
        """Return the look of an approach, as arguments of matplotlib's ``Axes.plot``.

        Args:
            approach: Name of the approach.

        Returns:
            Its ``color``, ``marker``, ``label`` and ``zorder``.

        Raises:
            ValueError: If the approach is not in ``order``, which decides its colour.

        Examples:
            >>> look = make_style(["GP", "DSR"], labels={"DSR": "Deep SR"}).look("DSR")
            >>> look["marker"], look["label"]
            ('s', 'Deep SR')
        """
        order = list(self.order or [])
        if approach not in order:
            raise ValueError(
                f"[PlotStyle.look] {approach!r} has no colour, as it is not in the order of the style: {order}. "
                "Make the style with make_style(runs) or add it to order."
            )
        place = order.index(approach)
        turn = place // math.lcm(len(self.palette), len(_MARKERS))  # how often the same pairs have come back
        shown = self.highlight is None or approach in self.highlight
        color = self.colors.get(approach, self.palette[place % len(self.palette)])
        return {
            "color": color if shown else _GREY,
            "marker": _MARKERS[(place + turn) % len(_MARKERS)],
            "label": self.labels.get(approach, self.text(approach)),
            "zorder": 3 if shown else 2,
        }

    def text(self, name: str) -> str:
        r"""Return a name as matplotlib must be given it: escaped for ``font="latex"``, otherwise unchanged.

        Args:
            name: The text, e.g. the name of a dataset.

        Returns:
            The text to draw.

        Examples:
            >>> PAPER.text("GP_50"), PAPER.replace(font="latex").text("GP_50")
            ('GP_50', 'GP\\_50')
        """
        return name.translate(_LATEX) if self.font == "latex" else name

    @contextmanager
    def figure(
        self, rows: int = 1, columns: int = 1, *, legend: bool = True, share_x: bool = True
    ) -> Generator[tuple[Figure, list[Axes]], None, None]:
        """Make a figure, and draw in this style inside the ``with`` block.

        Plots of analyses inside the block fill the empty places row by row. Places they leave at the end are
        removed, and a last row that is not full is centred. Your own matplotlib settings are back after
        the block.

        Args:
            rows: Number of rows of axes.
            columns: Number of columns of axes, which together are as wide as ``width``.
            legend: Whether the plots of analyses share a legend above the figure.
            share_x: Whether plots of analyses have the same limits on their x axis if it measures the
                same, e.g. the budget. Limits that you set inside the block are kept.

        Yields:
            The figure and the list of its axes, row by row.
        """
        with mpl.rc_context(self._rc()):
            # Per row: a drawing 0.55 times as high as it is wide, and 5 lines of text, which are as high at any width.
            height = rows * (0.55 * self.width / columns + 5 * mpl.rcParams["font.size"] / 72)
            figure, grid = plt.subplots(
                rows, columns, figsize=(self.width, height), squeeze=False, layout="constrained"
            )  # fmt: skip
            content = _OpenFigure(self, self, list(grid.flat))
            token = _open_figure.set(content)
            try:
                yield figure, list(content.axes)
            except BaseException:
                plt.close(figure)
                raise
            finally:
                _open_figure.reset(token)
            if share_x:
                content.share_x()
            if content.auto_placed:
                filled = [ax for ax in content.axes if ax.has_data()]
                for ax in content.axes:
                    if ax not in filled:
                        ax.remove()
                if len(filled) < len(content.axes) and filled == content.axes[: len(filled)]:
                    # Only places at the end were empty: close up the figure and centre its last row.
                    num_rows = -(-len(filled) // columns)
                    columns = min(columns, len(filled))  # a single row takes the whole width
                    figure.set_figheight(figure.get_figheight() * num_rows / rows)
                    places = figure.add_gridspec(num_rows, columns)
                    for i, ax in enumerate(filled):
                        ax.set_subplotspec(places[divmod(i, columns)])
                    if in_last := len(filled) % columns:
                        figure.set_layout_engine(_CentredLastRow(filled[:columns], filled[-in_last:]))
            if legend and content.approaches and not figure.legends:
                content.style.legend(figure, content.approaches)
            # matplotlib makes the ticks when it first draws, with the settings of that moment.
            figure.draw_without_rendering()

    def legend(self, target: Figure | Axes, approaches: Iterable[str] | None = None) -> None:
        """Add a legend of approaches above a figure, or inside of an axes.

        Approaches that are not in ``highlight`` share one entry.

        Args:
            target: The figure or axes.
            approaches: The approaches to name. ``None``: all in ``order``.

        Raises:
            ValueError: If an approach is not in ``order``, or there are none.
        """
        order = list(self.order or [])
        names = order if approaches is None else list(approaches)
        looks = {name: self.look(name) for name in names}
        shown = [name for name in order if name in looks and (self.highlight is None or name in self.highlight)]
        if not looks:
            raise ValueError("[PlotStyle.legend] There are no approaches; make the style with make_style(runs).")
        with mpl.rc_context(self._rc()):
            handles = [Line2D([], [], **looks[name]) for name in shown]
            if len(shown) < len(looks):
                handles.append(Line2D([], [], color=_GREY, label="others"))
            if isinstance(target, Axes):
                target.legend(handles=handles)
                return
            # A column has the line, gaps and the longest name, in units of the font size.
            column = 4 + 0.6 * max(len(str(handle.get_label())) for handle in handles)
            columns = max(1, int(target.get_figwidth() * 72 / mpl.rcParams["font.size"] / column))
            target.legend(handles=handles, loc="outside upper left", ncols=min(len(handles), columns))

    def save(self, figure: Figure, path: str | os.PathLike) -> None:
        """Save a figure with the settings of the style, which embeds its fonts.

        Args:
            figure: The figure.
            path: The file; its ending gives the format, e.g. ``.pdf``.
        """
        with mpl.rc_context(self._rc()):
            figure.savefig(path)

    def _rc(self) -> dict[Any, Any]:
        """The matplotlib settings of the style."""
        size = self.font_size
        sizes = {} if size is None else {"font.size": size, "lines.linewidth": size / 6, "lines.markersize": size / 2}
        return {
            **_FONTS[self.font],
            **sizes,
            "axes.titlesize": "medium",
            "axes.titlelocation": "left",
            "axes.labelsize": "medium",
            "figure.labelsize": "medium",
            "xtick.labelsize": "small",
            "ytick.labelsize": "small",
            "legend.fontsize": "medium",
            "legend.frameon": False,
            "legend.handlelength": 1.8,
            "legend.columnspacing": 1.5,
            "text.color": _INK,
            "axes.labelcolor": _INK,
            "axes.titlecolor": _INK,
            "xtick.labelcolor": _INK,
            "ytick.labelcolor": _INK,
            "axes.edgecolor": _GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": _GRID,
            "grid.linewidth": 0.6,
            "lines.markeredgecolor": "white",
            "lines.markeredgewidth": 0.5,
            **{f"{axis}tick.{kind}.size": 0 for axis in "xy" for kind in ("major", "minor")},
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "standard",  # "tight" would change the width
            "pdf.fonttype": 42,  # TrueType: some venues reject matplotlib's default, Type 3
            "ps.fonttype": 42,
            "svg.hashsalt": "SRToolkit",  # the same figure gives the same file
            **self.rc,
        }


class _CentredLastRow(ConstrainedLayoutEngine):
    """Matplotlib's constrained layout, which then moves the last row to the middle of the row above it."""

    def __init__(self, above: list[Axes], last: list[Axes]) -> None:
        super().__init__()
        self._above, self._last = above, last

    def execute(self, fig: Any) -> None:
        super().execute(fig)
        ends = [(row[0].get_position().x0, row[-1].get_position().x1) for row in (self._above, self._last)]
        shift = (sum(ends[0]) - sum(ends[1])) / 2
        for ax in self._last:
            # Not set_position, which takes the axes out of the layout.
            ax._set_position(ax.get_position().translated(shift, 0))  # type: ignore[attr-defined]


PAPER = PlotStyle()
"""Figures for one column of a paper: 3.4 inches wide, 8 points."""

TALK = PlotStyle(width=10, font_size=16)
"""Figures for slides: 10 inches wide, 16 points."""


def make_style(
    source: "ExperimentGrid | Runs | Results | Analysis | Iterable[EvalResult] | Iterable[str]",
    style: PlotStyle = PAPER,
    *,
    order: Sequence[str] | None = None,
    highlight: Sequence[str] | None = None,
    labels: Mapping[str, str] | None = None,
    colors: Mapping[str, str] | None = None,
    **changes: Any,
) -> PlotStyle:
    """Return a style in which every approach of the runs has its colour and marker.

    Args:
        source: Where the approaches are from: runs as in [select][SRToolkit.analysis.runs.select] (also those
            not done yet), an analysis, or the names themselves. Those not in ``order`` come after it.
        style: The style to start from, e.g. ``TALK`` for slides; it gives everything that is not set here.
        order: Approaches in the order of legends and axes, which also decides their colours.
        highlight: Approaches to keep in colour; all others are grey.
        labels: Names to show instead of those of the approaches.
        colors: Colours of approaches that should not get theirs from the palette.
        **changes: Any other attribute of [PlotStyle][SRToolkit.analysis.style.PlotStyle], e.g. ``width``.

    Returns:
        The style.

    Raises:
        TypeError: If ``source`` is none of the above, or an attribute is unknown.
        ValueError: If the value of an attribute is not valid.

    Examples:
        >>> style = make_style(["DSR", "ProGED", "GP"], order=["GP"], width=7)
        >>> style.order, style.width
        (['GP', 'DSR', 'ProGED'], 7)
    """
    given = {"order": order, "highlight": highlight, "labels": labels, "colors": colors}
    style = style.replace(**{name: value for name, value in given.items() if value is not None}, **changes)
    items: Any = source
    if isinstance(source, Iterable) and not isinstance(source, (Runs, str)):
        items = list(source)
    if isinstance(items, list) and all(isinstance(item, str) for item in items):
        approaches = items
    elif isinstance(items, list) and all(hasattr(item, "approach") for item in items):
        approaches = [record.approach for record in items]
    else:
        runs = select(items)
        approaches = [run.approach for run in [*runs, *runs.missing]]
    return style.replace(order=list(dict.fromkeys([*(style.order or []), *approaches])))
