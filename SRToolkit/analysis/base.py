"""What the analysis functions return.

An [Analysis][SRToolkit.analysis.base.Analysis] is a sequence of records with the numbers, for example one
[SuccessCurve][SRToolkit.analysis.success.SuccessCurve] per dataset, approach and noise. It draws its figure
with ``plot``, reads no results to do so, and gives the text for the figure's caption with ``caption``. If there is
only one plot to draw, a notebook shows it by itself. In a notebook, write ``figure = curves.plot(...)``: without the
assignment the figure is shown twice.
"""

import io
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import ExitStack, contextmanager
from typing import Generic, Protocol, TypeVar, overload

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from SRToolkit.analysis.runs import _filtered
from SRToolkit.analysis.style import PAPER, PlotStyle, _open_figure, make_style
from SRToolkit.dataset.data_source import NOISE_KINDS
from SRToolkit.experiments.experiment_grid import _short_names


class _Record(Protocol):
    @property
    def dataset(self) -> str | None: ...
    @property
    def approach(self) -> str: ...
    @property
    def noise(self) -> float: ...
    @property
    def noise_kind(self) -> str | None: ...


R = TypeVar("R", bound=_Record)


class Analysis(Sequence[R], ABC, Generic[R]):
    """The records of an analysis and their figure; the base class of what analysis functions return.

    Behaves like a list of its records (indexing, iteration, ``len``).

    Args:
        records: The records, one per dataset, approach, noise and noise kind, which are attributes of each.
    """

    def __init__(self, records: Iterable[R]) -> None:
        self._records = list(records)

    def __len__(self) -> int:
        """Return the number of records."""
        return len(self._records)

    @overload
    def __getitem__(self, index: int) -> R: ...

    @overload
    def __getitem__(self, index: slice) -> list[R]: ...

    def __getitem__(self, index: int | slice) -> R | list[R]:
        """Return the record at ``index``, or for a slice the list of its records."""
        return self._records[index]

    def __repr__(self) -> str:
        """Return the number of records, datasets and approaches."""
        datasets, approaches = {r.dataset for r in self}, {r.approach for r in self}
        return f"{type(self).__name__}({len(self)} records, {len(datasets)} datasets, {len(approaches)} approaches)"

    @abstractmethod
    def plot(self, *, ax: Axes | None = None, style: PlotStyle | None = None, legend: bool | None = None) -> Figure:
        """Draw one plot. Analyses add arguments for what to draw, e.g. the dataset.

        Args:
            ax: Draw into this axes. ``None``: the next empty place inside a ``with`` block of
                [PlotStyle.figure][SRToolkit.analysis.style.PlotStyle.figure], otherwise a new figure.
            style: The look of the plot. ``None``: that of the ``with`` block, otherwise the one that
                [make_style][SRToolkit.analysis.style.make_style] gives for this analysis.
            legend: Whether to add a legend. ``None``: the one shared by the ``with`` block, otherwise one
                of its own, inside of a given ``ax``.

        Returns:
            The figure, with the dataset and noise that the records share as its title.
        """

    @abstractmethod
    def caption(self) -> str:
        """Return a caption for what ``plot`` draws. Analyses add the arguments of ``plot`` that change it.

        Returns:
            What the plot shows and what is needed to read it.
        """

    def _chosen(self, dataset: str | None, noise: float | None, noise_kind: str | None) -> list[R]:
        """The records of the one dataset, noise level and noise kind to show."""
        name = type(self).__name__
        filters = {"dataset": dataset, "noise": noise, "noise_kind": noise_kind}
        kinds = {record.noise_kind for record in self if record.noise_kind is not None} or set(NOISE_KINDS)
        chosen = _filtered(self._records, filters, kinds, name)
        if not chosen:
            raise ValueError(f"[{name}] There are no records to show.")
        for what in ("dataset", "noise", "noise_kind"):
            if len(values := list(dict.fromkeys(getattr(record, what) for record in chosen))) > 1:
                if what == "dataset":
                    names = _short_names({value for value in values if value is not None})
                    values = [names.get(value) for value in values]
                raise ValueError(f"[{name}] A plot shows one {what}, but there are {values}; pass {what}.")
        return chosen

    @contextmanager
    def _drawing(
        self, chosen: Sequence[R], ax: Axes | None, style: PlotStyle | None, legend: bool | None
    ) -> Generator[tuple[Figure, Axes, PlotStyle, list[R]], None, None]:
        """Draw a plot of the ``chosen`` records inside the ``with`` block; the other arguments are those of ``plot``.

        The analysis decides what to show, this where and how: it finds the axes, applies the style, and adds the
        legend and a title with the dataset and noise that the records share.

        Yields:
            The figure, the axes, the style with all approaches, and the records to draw in its order.
        """
        block = _open_figure.get()
        if block is not None and (ax is None or ax in block.axes):
            ax = block.next_place() if ax is None else ax
            block.style = make_style(self, block.style)
            if style is None or style == block.given:
                style = block.style
        # With all approaches of the analysis, so that they have the same colours in each of its plots.
        style = make_style(self, style or PAPER)
        order = list(style.order or [])
        records = sorted(chosen, key=lambda record: order.index(record.approach))
        title = []
        datasets = {record.dataset for record in records}
        if len(datasets) == 1 and (dataset := datasets.pop()) is not None:
            title.append(_short_names({record.dataset for record in self if record.dataset is not None})[dataset])
        noises = {(record.noise_kind, record.noise) for record in records}
        if len(noises) == 1 and (noise := noises.pop())[1]:
            title.append(f"{noise[0]} noise {noise[1]:g}")

        with ExitStack() as stack:
            if ax is None:
                _, [ax] = stack.enter_context(style.figure())
            else:
                stack.enter_context(mpl.rc_context(style._rc()))
            figure = ax.get_figure(root=True)
            assert figure is not None
            ax.set_title(style.text(", ".join(title)))
            yield figure, ax, style, records
            approaches = [record.approach for record in records]
            block = _open_figure.get()  # also that of the figure made above
            if legend is not False:
                # A plot with a look of its own cannot share the legend.
                shares = block is not None and ax in block.axes and style == block.style
                if block is not None and shares and (legend is None or len(block.axes) == 1):
                    block.approaches += approaches
                else:
                    style.legend(ax, approaches)

    def _share_x(self, ax: Axes, measure: str, draw: Callable[[tuple[float, float]], None], has_start: bool) -> None:
        """Let plots of the ``with`` block whose x axis has the same ``measure`` have the same limits.

        ``draw`` is called with these limits, to extend what is drawn. Without ``has_start``, the lower limit of
        this plot has no meaning and is not used for the others. Called after the limits of ``ax`` are set.
        """
        block = _open_figure.get()
        if block is not None and ax in block.axes:
            plot = {"ax": ax, "limits": ax.get_xlim(), "has_start": has_start, "draw": draw}
            block.ranges.setdefault(measure, []).append(plot)

    def _repr_png_(self) -> bytes | None:
        """The figure for notebooks, if ``plot`` can draw it without arguments."""
        try:
            figure = self.plot()
        except ValueError:
            return None
        image = io.BytesIO()
        figure.savefig(image, format="png", dpi="figure")
        plt.close(figure)
        return image.getvalue()
