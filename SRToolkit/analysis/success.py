"""How often runs succeed within a budget.

[success_curve][SRToolkit.analysis.success.success_curve] gives the share of runs that solved their dataset
within each budget, which shows both how fast and how often an approach succeeds:

```python
curves = success_curve(select(grid, noise=0))
curves.plot("NG-9")         # one dataset
curves.average().plot()     # the average over the datasets
curves[0].solved            # the numbers of a curve
```

**Runs that stopped early.** A run that ended unsolved, e.g. because its search returned or its time ran out,
counts as unsolved for every larger budget. An approach limited by time can therefore seem to stop improving.
The exceptions are runs that were not allowed to go on: they used up the budget that the curve is over, reached a
threshold that is less strict than the one asked for, were interrupted, or have no recorded reason. What they would
have done is unknown, so after the first of them (``valid_until``) the curve is only a lower bound: ``solved`` is
``nan`` and the line is dotted, at the share that is certain (``solved_at_least``). The caption gives the reasons.

In a figure of several plots, a line can also be dotted because another plot has a larger budget. For the caption to
explain this, give it the axes of the plot after the ``with`` block: ``curves.caption("NG-9", ax=axes[0])``.

**Refits.** The curve describes the search. A run that reached the threshold only after its constants were
[refitted][SRToolkit.evaluation.evaluator] is unsolved in the curve and counted in
``num_solved_by_refit``.
"""

import math
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation

from SRToolkit.analysis.base import Analysis
from SRToolkit.analysis.runs import Runs, select
from SRToolkit.analysis.style import PlotStyle
from SRToolkit.evaluation.results import Results
from SRToolkit.experiments.experiment_grid import ExperimentGrid
from SRToolkit.utils.types import Count, EvalResult

_COUNT_NAMES = {
    "generated": "generated expressions",
    "proposed": "evaluated expressions",
    "unique": "distinct expressions",
    "scored": "scored expressions",
    "steps": "steps",
}
# How the caption names reasons for which a run stopped, other than budgets.
_REASONS = {
    "returned": "search ended",
    "finished": "search ended",
    "max_consecutive_skips": "no new expressions",
    "success_threshold": "less strict threshold reached",
    "not recorded": "reason not recorded",
}

# What a curve is of: dataset (None for an average), approach, noise and noise kind.
_Condition = tuple[str | None, str, float, str | None]


@dataclass(frozen=True, eq=False)
class SuccessCurve:
    """The share of runs solved within each budget; made by [success_curve][SRToolkit.analysis.success.success_curve].

    Attributes:
        dataset: Name of the dataset, without noise. ``None`` for an average over datasets.
        approach: Name of the approach.
        noise: Level of the noise on the targets; ``0.0`` without noise.
        noise_kind: Kind of the noise; ``None`` without noise.
        threshold: The error below which a run is solved. ``None`` if the averaged datasets have
            different ones.
        count: What the budgets measure, e.g. ``"proposed"`` for calls.
        budgets: The budgets. ``solved``, ``solved_at_least``, ``low`` and ``high`` have one value for each.
        exact: Whether ``budgets`` are all those at which the curve changes, not ones that were given.
        solved: Share of the runs solved within each budget; ``nan`` after ``valid_until``.
        solved_at_least: The same, with a lower bound after ``valid_until``: the runs known to be solved.
        low: Lower end of the 95 % Wilson interval of ``solved``, ``nan`` where that is; ``None`` for an average
            over datasets.
        high: Upper end of that interval.
        valid_until: The budget at which the first unsolved run ended that was not allowed to go on; ``inf`` if
            there is none.
        solved_at: The budget at which each run was solved, ``None`` if it was not.
        stop_reasons: Why the unsolved runs ended, with the number of runs of each ``stop_reason``.
        num_solved_by_refit: Number of runs that were solved only by the refit after the search.
        num_missing: Number of a grid's runs that have no result yet. They are not in the curve.
    """

    dataset: str | None
    approach: str
    noise: float
    noise_kind: str | None
    threshold: float | None
    count: str
    budgets: np.ndarray
    exact: bool
    solved: np.ndarray
    solved_at_least: np.ndarray
    low: np.ndarray | None
    high: np.ndarray | None
    valid_until: float
    solved_at: tuple[int | None, ...]
    stop_reasons: dict[str, int]
    num_solved_by_refit: int
    num_missing: int

    @property
    def num_runs(self) -> int:
        """Number of runs in the curve."""
        return len(self.solved_at)


class SuccessCurves(Analysis[SuccessCurve]):
    """The curves made by [success_curve][SRToolkit.analysis.success.success_curve], and their figure.

    Args:
        curves: The curves, one per dataset, approach, noise and noise kind.
        missing: Number of runs without a result for each (dataset, approach, noise, noise kind), also of
            those without a curve.
    """

    def __init__(self, curves: Iterable[SuccessCurve], missing: Mapping[_Condition, int] | None = None) -> None:
        super().__init__(curves)
        self._missing = dict(missing or {})

    def average(self) -> "SuccessCurves":
        """Return the average over the datasets: one curve per approach and noise.

        Each dataset counts the same, whatever its number of runs.

        Returns:
            The averages, whose curves have no ``dataset``.

        Raises:
            ValueError: If the approaches do not have the same datasets at a noise level, as their averages could
                not be compared.
        """
        groups: dict[_Condition, list[SuccessCurve]] = {}
        for curve in self:
            groups.setdefault((None, curve.approach, curve.noise, curve.noise_kind), []).append(curve)
        for (_, approach, *noise), curves in groups.items():
            datasets = {curve.dataset for curve in self if [curve.noise, curve.noise_kind] == noise}
            if lacking := datasets - {curve.dataset for curve in curves}:
                raise ValueError(
                    f"[SuccessCurves.average] {approach!r} has no done runs on {sorted(map(str, lacking))}, but other "
                    "approaches have; select datasets that all approaches have."
                )
        missing: Counter[_Condition] = Counter()
        for (_, approach, level, kind), number in self._missing.items():
            missing[None, approach, level, kind] += number
        averages = []
        for condition, curves in groups.items():
            valid_until = min(curve.valid_until for curve in curves)
            solved_at = [curve.solved_at for curve in curves]
            budgets, exact = curves[0].budgets, curves[0].exact
            if exact:
                budgets = _changes(solved_at, valid_until, [curve.budgets[-1] for curve in curves])
            at_least = _share_solved(solved_at, budgets)
            thresholds = {curve.threshold for curve in curves}
            averages.append(
                SuccessCurve(
                    *condition,
                    threshold=thresholds.pop() if len(thresholds) == 1 else None,
                    count=curves[0].count,
                    budgets=budgets,
                    exact=exact,
                    solved=np.where(budgets <= valid_until, at_least, np.nan),
                    solved_at_least=at_least,
                    low=None,
                    high=None,
                    valid_until=valid_until,
                    solved_at=tuple(at for runs in solved_at for at in runs),
                    stop_reasons=dict(sum((Counter(curve.stop_reasons) for curve in curves), Counter())),
                    num_solved_by_refit=sum(curve.num_solved_by_refit for curve in curves),
                    num_missing=missing[condition],
                )
            )
        return SuccessCurves(averages, missing)

    def caption(
        self,
        dataset: str | None = None,
        *,
        noise: float | None = None,
        noise_kind: str | None = None,
        ax: Axes | None = None,
        intervals: bool = False,
    ) -> str:
        """Return a caption for what ``plot`` draws with the same arguments.

        Args:
            dataset: As in ``plot``.
            noise: As in ``plot``.
            noise_kind: As in ``plot``.
            ax: The axes of the plot, to decide whether the caption must explain dotted lines (see
                [success][SRToolkit.analysis.success]).
            intervals: As in ``plot``.

        Returns:
            What the plot shows, when a run is solved, the number of runs, and what limits the comparison,
                e.g. missing runs.

        Raises:
            ValueError: If there is no such curve, or a dataset, noise level or noise kind has to be chosen.
        """
        curves = self._chosen(dataset, noise, noise_kind)
        threshold = curves[0].threshold  # that of all: success_curve compares only runs with the same one
        numbers = sorted({curve.num_runs for curve in curves})
        runs = f"{numbers[0]}" if len(numbers) == 1 else f"{numbers[0]} to {numbers[-1]}"
        averaged = curves[0].low is None  # only averages have no interval; a dataset may have no name
        text = [
            f"Share of runs solved within a number of {_COUNT_NAMES[curves[0].count]}"
            + (", averaged over the datasets." if averaged else "."),
            "A run is solved when its search finds an error below "
            + ("the threshold of its dataset." if threshold is None else f"{threshold:g}."),
            f"Each curve is of {runs} {'run' if numbers[-1] == 1 else 'runs'}.",
        ]
        end = max(np.max(curve.budgets) for curve in curves) if ax is None else ax.get_xlim()[1]
        cut_off: Counter[str] = Counter()  # why curves are dotted before the plot ends
        early: Counter[str] = Counter()  # why runs stopped that count as unsolved from then on
        for curve in curves:
            for reason, number in curve.stop_reasons.items():
                kind = reason.removeprefix("early_stopping:")
                name = kind.removeprefix("budget:")
                what = f"limit of {_COUNT_NAMES.get(name, name)}" if name != kind else _REASONS.get(kind, kind)
                if not _was_cut_off(reason, curve.count):
                    early[what] += number
                elif curve.valid_until < end:
                    cut_off[what] += number
        for start, reasons in [
            ("Dotted: at least this share, as unsolved runs were not allowed to go on", cut_off),
            ("Counted as unsolved after they stopped early", early),
        ]:
            if reasons:
                text.append(f"{start}: " + ", ".join(f"{number} ({what})" for what, number in reasons.items()) + ".")
        if intervals and any(curve.low is not None for curve in curves):
            text.append("Bands are 95% Wilson intervals.")
        if refits := sum(curve.num_solved_by_refit for curve in curves):
            text.append(f"Counted as unsolved: {refits} solved only by the refit after the search.")
        # Also those of approaches without a curve, which the plot cannot show.
        shown = {(curve.dataset, curve.noise, curve.noise_kind) for curve in curves}
        if missing := sum(number for (name, _, *of), number in self._missing.items() if (name, *of) in shown):
            text.append(f"Runs without a result, not included: {missing}.")
        return " ".join(text)

    def plot(
        self,
        dataset: str | None = None,
        *,
        noise: float | None = None,
        noise_kind: str | None = None,
        ax: Axes | None = None,
        style: PlotStyle | None = None,
        legend: bool | None = None,
        intervals: bool = False,
    ) -> Figure:
        """Draw the curves of one dataset at one noise level, or of an average, with a line per approach.

        Lines are moved apart by about their width, so that approaches with the same share stay visible. A line
        is dotted where it is only a lower bound (see [success][SRToolkit.analysis.success]).

        Args:
            dataset: Name of the dataset; the data hash at its end can be left out. ``None`` if there is
                only one.
            noise: Noise level. ``None`` if there is only one.
            noise_kind: Kind of the noise. ``None`` if there is only one at this level.
            ax: Draw into this axes. ``None``: the next empty place inside a ``with`` block of
                [PlotStyle.figure][SRToolkit.analysis.style.PlotStyle.figure], otherwise a new figure.
            style: The look of the plot. ``None``: that of the ``with`` block, otherwise the one that
                [make_style][SRToolkit.analysis.style.make_style] gives for this analysis.
            legend: Whether to add a legend. ``None``: the one shared by the ``with`` block, otherwise one
                of its own, inside of a given ``ax``.
            intervals: Whether to draw the 95 % intervals. Averages have none. They cover the variation between
                seeds; if the runs share an adapted state, not that of the adaptation.

        Returns:
            The figure, with the dataset and noise that the curves share as its title.

        Raises:
            ValueError: If there is no such curve, a dataset, noise level or noise kind has to be chosen, or the
                ``with`` block has no empty place.
        """
        chosen = self._chosen(dataset, noise, noise_kind)
        with self._drawing(chosen, ax, style, legend) as (figure, axes, style, curves):
            if len(curves) > 8 and style.highlight is None:
                warnings.warn(
                    f"{len(curves)} approaches are hard to tell apart; try highlight in the style.", stacklevel=2
                )
            # From half the first success on: before it there is nothing to see.
            end = max(float(np.max(curve.budgets, initial=1)) for curve in curves)
            solved_at = [at for curve in curves for at in curve.solved_at if at is not None]
            if curves[0].exact:
                start = max(1.0, min(solved_at, default=1) / 2)
            else:
                start = max(1.0, min(float(np.min(curve.budgets)) for curve in curves))
            limits = (min(start, end / 2), end)
            # Side by side where they are equal, but never more than 3 points from their value.
            gap = min(plt.rcParams["lines.linewidth"], 6 / max(len(curves) - 1, 1))
            drawn: list[tuple[Any, ...]] = []
            for place, curve in enumerate(curves):
                look = style.look(curve.approach)
                shift = ScaledTranslation(0, ((len(curves) - 1) / 2 - place) * gap / 72, figure.dpi_scale_trans)
                where: dict[str, Any] = {"transform": axes.transData + shift}
                band = markers = dotted = None
                if intervals and curve.low is not None:
                    step: Any = "post" if curve.exact else None
                    band = axes.fill_between([], [], [], step=step, color=look["color"], alpha=0.15, lw=0, **where)
                if curve.exact:
                    marker = look.pop("marker")
                    [line] = axes.plot([], [], drawstyle="steps-post", **look, **where)
                    above = look["zorder"] + 0.5
                    [markers] = axes.plot([], [], marker, color=look["color"], zorder=above, **where)
                else:
                    [line] = axes.plot([], [], **look, **where)
                if math.isfinite(curve.valid_until):
                    look |= {"label": None, "linestyle": ":"}
                    [dotted] = axes.plot([], [], **look, **where)
                    dotted.set_drawstyle(line.get_drawstyle())
                drawn.append((curve, line, band, markers, dotted))

            def draw(limits: tuple[float, float]) -> None:
                for place, (curve, line, band, markers, dotted) in enumerate(drawn):
                    order = np.argsort(curve.budgets)
                    x = curve.budgets[order].astype(float)
                    at_least = curve.solved_at_least[order]
                    interval = [y[order] for y in (curve.low, curve.high) if y is not None]
                    if curve.exact and x[-1] < limits[1]:  # it keeps its last value
                        x = np.append(x, limits[1])
                        at_least, *interval = (np.append(y, y[-1]) for y in (at_least, *interval))
                    known = x <= curve.valid_until
                    line.set_data(x[known], at_least[known])
                    if band is not None:
                        band.set_data(x[known], *(y[known] for y in interval))
                    if dotted is not None:
                        first = max(np.sum(known) - 1, 0)  # where the solid line ends
                        dotted.set_data(x[first:], at_least[first:])
                    if markers is not None:
                        # Every approach has its markers at other budgets, so that they do not cover each other.
                        at = (np.arange(3) + (place + 0.5) / len(drawn)) / 3
                        at = limits[0] * (limits[1] / limits[0]) ** at
                        markers.set_data(at, at_least[np.searchsorted(x, at, side="right") - 1])

            draw(limits)
            axes.set(xlabel=_COUNT_NAMES[curves[0].count], ylabel="runs solved")
            axes.set(xscale="log", xlim=limits, ylim=(-0.05, 1.05))
            axes.yaxis.set_major_formatter(PercentFormatter(1, 0, symbol=style.text("%"), is_latex=True))
            self._share_x(axes, curves[0].count, draw, has_start=bool(solved_at) or not curves[0].exact)
        return figure


def success_curve(
    source: ExperimentGrid | Runs | Results | Iterable[EvalResult],
    budgets: Sequence[float] | None = None,
    *,
    threshold: float | None = None,
    count: Count | Literal["steps"] = "proposed",
) -> SuccessCurves:
    """Return the share of runs solved within each budget, per dataset, approach and noise.

    A run is solved when its search finds an error below ``threshold``. See
    [success][SRToolkit.analysis.success] for runs that stopped early and for refits.

    Args:
        source: The runs, as in [select][SRToolkit.analysis.runs.select].
        budgets: The budgets to evaluate. ``None``: ``0``, every budget at which the curve changes or
            becomes a lower bound, and the end of the longest run.
        threshold: The error threshold. ``None``: the ``success_threshold`` of each run.
        count: What budgets measure: one of [COUNTS][SRToolkit.utils.types.COUNTS] or ``"steps"``.

    Returns:
        The [SuccessCurve][SRToolkit.analysis.success.SuccessCurve]s, in the order of the runs, which can
            [plot][SRToolkit.analysis.success.SuccessCurves.plot] themselves. A combination without any
            done run has none.

    Raises:
        ValueError: If a run has no success threshold and none is given, the runs on one dataset have
            different thresholds, or ``count`` is not known for a run.
        TypeError: If ``source`` cannot be selected from.

    See Also:
        - [calls_to_threshold][SRToolkit.utils.types.EvalResult.calls_to_threshold]: the same for one run.
        - [collect][SRToolkit.analysis.runs.collect]: other values of the runs.

    Examples:
        Draw the curves of one dataset, or of the average over all:

        >>> runs = select(grid, noise=0)  # doctest: +SKIP
        >>> curves = success_curve(runs)  # doctest: +SKIP
        >>> curves  # doctest: +SKIP
        SuccessCurves(16 records, 4 datasets, 4 approaches)
        >>> figure = curves.plot("I.27.6")  # doctest: +SKIP
        >>> figure = curves.average().plot()  # doctest: +SKIP

        The numbers at budgets of your choice, e.g. for a table:

        >>> curve = success_curve(runs, budgets=[1000, 10000, 100000])[0]  # doctest: +SKIP
        >>> curve.approach, curve.num_runs, curve.solved.tolist()  # doctest: +SKIP
        ('ProGED', 10, [0.2, 0.7, 1.0])
    """
    runs = select(source)
    outcomes: dict[_Condition, list[dict[str, Any]]] = {}
    for run in runs:
        result = run.load()
        limit = result.success_threshold if threshold is None else threshold
        if limit is None:
            raise ValueError(f"[success_curve] {run} has no success_threshold; pass threshold.")
        try:
            solved_at = result.calls_to_threshold(limit, count)
        except ValueError as error:
            raise ValueError(f"[success_curve] {run}: {error}") from error
        end = result.counts[count]
        assert end is not None  # for mypy: calls_to_threshold has raised if it is not known
        outcome = {
            "threshold": limit,
            "solved_at": solved_at,
            "end": end,  # where the run ended
            "stop_reason": result.stop_reason or "not recorded",
            "by_refit": solved_at is None and result.min_error < limit,
        }
        outcomes.setdefault((run.dataset, run.approach, run.noise, run.noise_kind), []).append(outcome)
    missing = Counter((run.dataset, run.approach, run.noise, run.noise_kind) for run in runs.missing)
    thresholds: dict[tuple, set[float]] = {}
    for (dataset, _, *noise), group in outcomes.items():
        used = thresholds.setdefault((dataset, *noise), set())
        used |= {run["threshold"] for run in group}
        if len(used) > 1:
            raise ValueError(
                f"[success_curve] The runs on dataset {dataset!r} have different success thresholds {sorted(used)}, so "
                "they cannot be compared; pass threshold or select runs with the same one."
            )
    curves = []
    for condition, group in outcomes.items():
        unsolved = [run for run in group if run["solved_at"] is None]
        valid_until = min((run["end"] for run in unsolved if _was_cut_off(run["stop_reason"], count)), default=math.inf)
        all_solved_at = tuple(run["solved_at"] for run in group)
        if budgets is None:
            points = _changes([all_solved_at], valid_until, [run["end"] for run in group])
        else:
            points = np.asarray(budgets)
        at_least = _share_solved([all_solved_at], points)
        solved = np.where(points <= valid_until, at_least, np.nan)
        # The 95 % Wilson score interval.
        n, z = len(group), 1.959964
        centre = (solved + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(solved * (1 - solved) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        curves.append(
            SuccessCurve(
                *condition,
                threshold=group[0]["threshold"],
                count=count,
                budgets=points,
                exact=budgets is None,
                solved=solved,
                solved_at_least=at_least,
                low=np.maximum(centre - half, 0.0),
                high=np.minimum(centre + half, 1.0),
                valid_until=valid_until,
                solved_at=all_solved_at,
                stop_reasons=dict(Counter(run["stop_reason"] for run in unsolved)),
                num_solved_by_refit=sum(run["by_refit"] for run in group),
                num_missing=missing[condition],
            )
        )
    return SuccessCurves(curves, missing)


def _was_cut_off(stop_reason: str, count: str) -> bool:
    """Whether an unsolved run was not allowed to go on, so that its outcome for larger budgets is unknown."""
    reason = stop_reason.removeprefix("early_stopping:")
    return reason in (f"budget:{count}", "success_threshold", "interrupted", "not recorded")


def _changes(solved_at: Sequence[Sequence[int | None]], valid_until: float, ends: Sequence[float]) -> np.ndarray:
    """0, the budgets at which something changes, and the end of the last run; ``solved_at`` lists the runs per dataset."""
    known = {valid_until} if math.isfinite(valid_until) else set()
    return np.array(sorted({0, max(ends)} | known | {at for runs in solved_at for at in runs if at is not None}))


def _share_solved(solved_at: Sequence[Sequence[int | None]], budgets: np.ndarray) -> np.ndarray:
    """The share of runs known to be solved within each budget, the mean over the datasets."""
    datasets = [np.array([math.inf if at is None else at for at in runs]) for runs in solved_at]
    return np.mean([(runs[:, None] <= budgets).mean(axis=0) for runs in datasets], axis=0)
