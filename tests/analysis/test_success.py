"""Tests for SRToolkit.analysis.success."""

import math
import warnings
from dataclasses import replace

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from strategies import ScriptedApproach, make_dataset, make_grid

from SRToolkit.analysis import PAPER, select, success_curve
from SRToolkit.analysis.success import SuccessCurves
from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _run(solved_at, end, dataset="F1", approach="GP", threshold=0.1, stop="budget:proposed", refit=None):
    """A run of ``end`` calls whose error is 0.5 until call ``solved_at`` (None: never), then 0."""
    models = [ModelResult([f"X_{i}"], 0.0 if i + 1 == solved_at else 0.5) for i in range(end)]
    for model in models:
        model.scored = True
    for model in models[:1]:
        model.refitted_error = refit
    return EvalResult(
        models, RunHistory.from_calls(range(end)), approach,
        dataset_name=dataset, success_threshold=threshold, stop_reason=stop,
    )  # fmt: skip


def _values(curve):
    return curve.budgets.tolist(), curve.solved.tolist()


class TestSuccessCurve:
    def test_share_solved_within_each_budget(self):
        """The share of runs solved in at most that many calls. (clause)"""
        runs = [_run(2, 2), _run(4, 4), _run(4, 4), _run(None, 6, stop="returned")]
        [curve] = success_curve(runs)
        assert _values(curve) == ([0, 2, 4, 6], [0.0, 0.25, 0.75, 0.75])
        assert (curve.solved_at, curve.num_runs, curve.valid_until) == ((2, 4, 4, None), 4, math.inf)
        assert (curve.dataset, curve.approach, curve.noise, curve.noise_kind) == ("F1", "GP", 0.0, None)
        assert (curve.threshold, curve.count, curve.num_solved_by_refit) == (0.1, "proposed", 0)
        [given] = success_curve(runs, budgets=[5, 1, 2])
        assert _values(given) == ([5, 1, 2], [0.75, 0.0, 0.25])
        assert (curve.exact, given.exact) == (True, False)

    def test_unknown_after_an_unsolved_run_stopped(self):
        """After the first unsolved run's end there is only a lower bound. (clause)"""
        runs = [_run(2, 2), _run(5, 5), _run(None, 4), _run(None, 9)]
        [curve] = success_curve(runs, budgets=[4, 5, 9])
        np.testing.assert_equal(
            (curve.solved, np.isnan(curve.low), np.isnan(curve.high)),
            ([0.25, np.nan, np.nan], *2 * [[False, True, True]]),
        )
        assert (curve.valid_until, curve.solved_at) == (4, (2, 5, None, None))
        assert curve.solved_at_least.tolist() == [0.25, 0.5, 0.5]
        [curve] = success_curve(runs)
        assert (curve.budgets.tolist(), curve.solved_at_least.tolist()) == ([0, 2, 4, 5, 9], [0, 0.25, 0.25, 0.5, 0.5])

    @pytest.mark.parametrize(
        "count, stop, solved, valid_until",
        [
            ("proposed", "returned", 0.5, math.inf), ("proposed", "finished", 0.5, math.inf),
            ("proposed", "max_consecutive_skips", 0.5, math.inf), ("proposed", "callback:Mine", 0.5, math.inf),
            ("proposed", "budget:time", 0.5, math.inf), ("proposed", "budget:scored", 0.5, math.inf),
            ("proposed", "budget:proposed", np.nan, 3), ("proposed", "early_stopping:budget:proposed", np.nan, 3),
            ("scored", "budget:proposed", 0.5, math.inf), ("scored", "budget:scored", np.nan, 3),
            ("proposed", "success_threshold", np.nan, 3), ("proposed", "interrupted", np.nan, 3),
            ("proposed", None, np.nan, 3),
        ],
    )  # fmt: skip
    def test_unsolved_run_that_could_have_gone_on(self, count, stop, solved, valid_until):
        """An unsolved run stays unsolved, unless it was not allowed to go on. (clause)"""
        [curve] = success_curve([_run(None, 3, stop=stop), _run(7, 7)], budgets=[7, 1000], count=count)
        np.testing.assert_equal((curve.solved, curve.valid_until), ([solved, solved], valid_until))
        assert curve.stop_reasons == {stop or "not recorded": 1}

    def test_threshold(self):
        """A given threshold replaces the runs' own; the error must be below it. (clause)"""
        runs = [_run(3, 3), _run(None, 4)]
        assert success_curve(runs, threshold=0.6)[0].solved_at == (1, 1)
        [curve] = success_curve(runs, threshold=0.0)  # the first run stopped at its own threshold
        assert (curve.solved_at, curve.valid_until, curve.threshold) == ((None, None), 3, 0.0)

    def test_refit_is_not_part_of_the_curve(self):
        """Runs solved only by the refit are unsolved and counted. (clause)"""
        [curve] = success_curve([_run(None, 4, refit=0.0), _run(2, 4, refit=0.0), _run(None, 4, refit=0.1)])
        assert (curve.solved_at, curve.num_solved_by_refit) == ((None, 2, None), 1)
        assert curve.solved[-1] == pytest.approx(1 / 3)

    def test_count(self):
        """Budgets are in the count asked for. (clause)"""
        models = [ModelResult(["X_0"], 0.5), ModelResult(["X_1"], 0.0)]
        result = EvalResult(models, RunHistory.from_calls([0, 0, 0, 1]), "GP", success_threshold=0.1)
        assert [success_curve([result], count=c)[0].solved_at for c in ("proposed", "unique")] == [(4,), (2,)]

    @pytest.mark.parametrize(
        "solved, n, low, high",
        [(7, 10, 0.3968, 0.8922), (0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0)],
        ids=["some", "none", "all"],
    )
    def test_wilson_interval(self, solved, n, low, high):
        """low and high are the 95 % Wilson interval, within [0, 1]. (clause)"""
        # By hand for 7 of 10: (0.7 + 0.19207) / 1.38415 -+ 1.95996 * sqrt(0.021 + 0.0096036) / 1.38415.
        [curve] = success_curve([_run(1 if i < solved else None, 1) for i in range(n)], budgets=[1])
        assert (curve.low[0], curve.high[0]) == pytest.approx((low, high), abs=1e-4)
        assert 0 <= curve.low[0] and curve.high[0] <= 1

    def test_one_curve_per_condition_of_a_grid(self, tmp_path):
        """Datasets, approaches and noise are not mixed; missing runs are counted. (clause)"""
        grid = make_grid(
            str(tmp_path), datasets=[make_dataset(budget=3)], noise_levels=[0, 0.1],
            approaches=[ScriptedApproach(name="a"), ScriptedApproach(name="b")],
        )  # fmt: skip
        for job in grid.jobs(approach="a") + grid.jobs(approach="b", seed=7, noise=0):
            job.run()
        curves = success_curve(select(grid), threshold=math.inf)
        assert [(c.dataset, c.approach, c.noise, c.noise_kind, c.num_runs, c.num_missing) for c in curves] == [
            ("ds1", "a", 0.0, None, 2, 0), ("ds1", "a", 0.1, "gaussian", 2, 0), ("ds1", "b", 0.0, None, 1, 1),
        ]  # fmt: skip

    def test_no_runs(self):
        """No runs give no curves. (boundary)"""
        assert list(success_curve([])) == []

    def test_run_without_calls(self):
        """A run that ended before its first call is an unsolved run. (boundary)"""
        empty = _run(None, 0, stop="returned")
        curves = success_curve([empty, _run(2, 2)])
        assert _values(curves[0]) == ([0, 2], [0.0, 0.5])
        assert _lines(curves.plot(style=PAPER.replace(palette=["red"])).axes[0]) == {"red": [[0, 0], [2, 0.5]]}
        assert success_curve([empty]).plot().axes[0].get_title("left") == "F1"

    def test_unknown_count_raises(self):
        """The error names the run whose count is not known. (clause)"""
        with pytest.raises(ValueError, match=r"dataset='F2', approach='GP'.*'steps' is not available"):
            success_curve([_run(1, 1, dataset="F2")], count="steps")

    @pytest.mark.parametrize(
        "runs, match",
        [
            ([_run(1, 1, threshold=None)], "F1.*no success_threshold"),
            ([_run(1, 1), _run(1, 1, threshold=0.2)], "F1.*different success thresholds"),
            ([_run(1, 1), _run(1, 1, approach="DSR", threshold=0.2)], r"F1.*\[0.1, 0.2\].*pass threshold"),
        ],
        ids=["none", "mixed", "approaches"],
    )
    def test_unclear_threshold_raises(self, runs, match):
        """Runs on one dataset are compared by one threshold; passing it helps. (clause)"""
        with pytest.raises(ValueError, match=match):
            success_curve(runs)
        assert {curve.threshold for curve in success_curve(runs, threshold=0.1)} == {0.1}


class TestAverage:
    def test_each_dataset_counts_the_same(self):
        """The mean of the datasets' curves, up to the earliest end, without interval. (clause)"""
        easy = [_run(1, 1, threshold=0.2)] + [_run(2, 2, threshold=0.2) for _ in range(3)]
        hard = [_run(None, 5, "F2", refit=0.0), _run(4, 4, "F2")]
        [curve] = success_curve(easy + hard).average()
        assert _values(curve) == ([0, 1, 2, 4, 5], [0.0, 0.125, 0.5, 0.75, 0.75])
        assert (curve.dataset, curve.threshold, curve.low, curve.high) == (None, None, None, None)
        assert (curve.valid_until, curve.num_runs) == (5, 6)
        assert (curve.num_solved_by_refit, curve.stop_reasons) == (1, {"budget:proposed": 1})
        [curve] = success_curve(easy + hard, budgets=[6, 2]).average()
        np.testing.assert_equal(
            (curve.budgets, curve.solved, curve.solved_at_least), ([6, 2], [np.nan, 0.5], [0.75, 0.5])
        )

    def test_curves_without_an_end(self):
        """If all runs are solved, it goes on to the longest; equal thresholds stay. (boundary)"""
        [curve] = success_curve([_run(1, 1), _run(3, 5, "F2")]).average()
        assert (_values(curve), curve.valid_until) == (([0, 1, 3, 5], [0.0, 0.5, 1.0, 1.0]), math.inf)
        assert (curve.threshold, curve.exact) == (0.1, True)

    def test_one_curve_per_approach_and_noise(self):
        """Datasets can differ between noise levels; missing runs are added up. (clause)"""
        missing = {("F1", "GP", 0.0, None): 2, ("F3", "GP", 0.0, None): 1, ("F2", "DSR", 0.0, None): 4}
        runs = [_run(1, 5, dataset, approach) for dataset in ("F1", "F2") for approach in ("GP", "DSR")]
        curves = success_curve(runs)
        noisy = replace(curves[0], noise=0.1, noise_kind="gaussian")  # GP on F1
        average = SuccessCurves([*curves, noisy], missing).average()
        assert [(c.dataset, c.approach, c.noise, c.noise_kind, c.num_runs, c.num_missing) for c in average] == [
            (None, "GP", 0.0, None, 2, 3), (None, "DSR", 0.0, None, 2, 4), (None, "GP", 0.1, "gaussian", 1, 0),
        ]  # fmt: skip

    def test_different_datasets_raise(self):
        """Averages over different datasets cannot be compared. (clause)"""
        curves = success_curve([_run(1, 5), _run(1, 5, "F2"), _run(1, 5, approach="DSR")])
        with pytest.raises(ValueError, match=r"\[SuccessCurves.average\] 'DSR' has no done runs on \['F2'\]"):
            curves.average()


def _lines(ax):
    """The solid curves of a panel by colour, without their markers."""
    return {
        line.get_color(): line.get_xydata().tolist()
        for line in ax.lines
        if line.get_drawstyle() != "default" and line.get_linestyle() == "-"
    }


class TestPlot:
    STYLE = PAPER.replace(order=["GP", "DSR"], palette=["red", "blue"])

    def test_draws_the_curves(self):
        """Each approach is a step line; one without a limit keeps its last value. (clause)"""
        curves = success_curve([_run(4, 4), _run(None, 16, approach="DSR")])
        figure = curves.plot(style=self.STYLE)
        assert _lines(figure.axes[0]) == {"red": [[0, 0], [4, 1], [16, 1]], "blue": [[0, 0], [16, 0]]}
        markers = [line for line in figure.axes[0].lines if line.get_linestyle() == "None"]
        assert [(line.get_color(), line.get_ydata().tolist()) for line in markers] == [
            ("red", [0, 1, 1]), ("blue", [0, 0, 0]),
        ]  # fmt: skip
        assert all(2 <= budget <= 16 for line in markers for budget in line.get_xdata())
        assert [text.get_text() for text in figure.legends[0].get_texts()] == ["GP", "DSR"]
        assert curves.plot(style=self.STYLE, legend=False).legends == []

    def test_given_budgets_are_joined_by_lines(self):
        """Given budgets are drawn as points in increasing order. (detail)"""
        [ax] = success_curve([_run(2, 8)], budgets=[4, 1, 2]).plot().axes
        assert ax.lines[0].get_xydata().tolist() == [[1, 0], [2, 1], [4, 1]]
        assert (ax.lines[0].get_drawstyle(), ax.get_xlim()) == ("default", (1, 4))

    @pytest.mark.parametrize(
        "budgets, solid, dotted",
        [
            (None, [[0, 0], [2, 0.25], [4, 0.25]], [[4, 0.25], [6, 0.5], [9, 0.5], [20, 0.5]]),
            ([20, 1, 3, 8], [[1, 0], [3, 0.25]], [[3, 0.25], [8, 0.5], [20, 0.5]]),
            ([5, 7], [], [[5, 0.25], [7, 0.5]]),
        ],
        ids=["exact", "given", "all-unknown"],
    )
    def test_lower_bound_is_dotted(self, budgets, solid, dotted):
        """The line goes on dotted as a lower bound, without a band. (clause)"""
        runs = [_run(2, 2), _run(None, 4), _run(6, 6), _run(None, 9), _run(20, 20, approach="DSR")]
        figure = success_curve(runs, budgets).plot(style=self.STYLE, intervals=True)
        lines = {line.get_linestyle(): line for line in figure.axes[0].lines if line.get_color() == "red"}
        assert lines["-"].get_xydata().tolist() == solid
        assert lines[":"].get_xydata().tolist() == dotted
        assert lines[":"].get_drawstyle() == lines["-"].get_drawstyle()
        band = figure.axes[0].collections[0].get_paths()
        assert not band or max(band[0].vertices[:, 0]) == solid[-1][0]
        assert [text.get_text() for text in figure.legends[0].get_texts()] == ["GP", "DSR"]

    @pytest.mark.parametrize(
        "budgets, heights",
        [(None, [0, 0.0945, 0.6576, 0.9055]), ([1, 2, 4], [0.0945, 0.9055])],
        ids=["steps", "given"],
    )
    def test_intervals(self, budgets, heights):
        """Bands from low to high are drawn on request; averages have none. (clause)"""
        curves = success_curve([_run(2, 4), _run(None, 4)], budgets)
        assert len(curves.plot().axes[0].collections) == 0
        [ax] = curves.plot(style=self.STYLE, intervals=True).axes
        [band] = ax.collections
        assert band.get_facecolor()[0][:3].tolist() == [1, 0, 0]
        # Wilson, by hand: 0 to 0.6576 for 0 of 2, 0.0945 to 0.9055 for 1 of 2. A step has both at budget 2.
        vertices = band.get_paths()[0].vertices
        assert np.unique(vertices[vertices[:, 0] == 2, 1].round(4)).tolist() == heights
        assert len(curves.average().plot(intervals=True).axes[0].collections) == 0

    @pytest.mark.parametrize("budgets", [None, [4, 8]], ids=["steps", "given"])
    def test_equal_curves_stay_visible(self, budgets):
        """Lines with the same values are moved apart by their width. (clause)"""
        figure = success_curve([_run(None, 8), _run(None, 8, approach="DSR")], budgets).plot()
        [ax] = figure.axes
        moved = [line.get_transform().transform((4, 0)) - ax.transData.transform((4, 0)) for line in ax.lines]
        # In points: lines are 8 / 6 wide in the default style, so each is moved by 0.67.
        assert {tuple((shift * 72 / figure.dpi).round(2)) for shift in moved} == {(0, 0.67), (0, -0.67)}

    def test_axes_say_what_they_show(self):
        """Budgets are logarithmic, shares are percentages from 0 to 100. (implied)"""
        _, ax = plt.subplots()
        success_curve([_run(2, 8)]).plot(ax=ax, style=PAPER.replace(font="latex"))  # not drawn: needs no LaTeX
        assert "evaluated" in ax.get_xlabel() and "solved" in ax.get_ylabel()
        assert ax.get_xscale() == "log"
        low, high = ax.get_ylim()
        assert -0.1 < low < 0 and 1 < high < 1.1
        with mpl.rc_context({"text.usetex": True}):
            assert ax.yaxis.get_major_formatter()(0.5) == r"50\%"

    def test_arguments_choose_the_curves(self):
        """Dataset, noise and its kind choose what plot and caption are about. (clause)"""
        clean = success_curve([_run(2, 4), _run(2, 4)])
        [curve] = success_curve([_run(2, 4)])
        noisy = [
            replace(curve, dataset=dataset, noise=0.1, noise_kind=kind)
            for dataset, kind in (("F1", "gaussian"), ("F1", "laplace"), ("F2", "gaussian"))
        ]
        curves = SuccessCurves([*clean, *noisy])
        with PAPER.figure(columns=2) as (figure, axes):
            assert curves.plot("F1", noise=0.1, noise_kind="gaussian", ax=axes[1]) is figure
        assert (len(axes[0].lines), axes[1].get_title("left")) == (0, "F1, gaussian noise 0.1")
        assert "of 1 run." in curves.caption("F1", noise=0.1, noise_kind="gaussian")

    def test_many_approaches_warn(self):
        """The warning says what to do, and goes away with highlight. (detail)"""
        curves = success_curve([_run(1, 2, approach=f"a{i}") for i in range(9)])
        with pytest.warns(UserWarning, match="9 approaches.*highlight"):
            curves.plot()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            curves.plot(style=PAPER.replace(highlight=["a1"]))
            SuccessCurves(curves[:8]).plot()

    def test_many_approaches_warning_points_at_the_caller(self):
        """The warning is shown for the user's call of plot. (detail)"""
        curves = success_curve([_run(1, 2, approach=f"a{i}") for i in range(9)])
        with pytest.warns(UserWarning) as caught:
            curves.plot()
        assert [warning.filename for warning in caught] == [__file__]


class TestPlotsInAFigure:
    CURVES = success_curve([_run(4, 4), _run(None, 40, "F2"), _run(20, 20, "F2"), _run(None, 9, "F3")])

    def _plot(self, **options):
        with PAPER.figure(1, 3, **options) as (figure, axes):
            for name in ("F1", "F2", "F3"):
                self.CURVES.plot(name)
        return axes

    def test_same_budgets(self):
        """Curves go on to the shared end, dotted if a run was cut off. (clause)"""
        axes = self._plot()  # nothing is solved on F3, so the start of its own range has no meaning
        assert [ax.get_xlim() for ax in axes] == [(2, 40)] * 3
        assert [ax.lines[0].get_xydata()[-1].tolist() for ax in axes] == [[40, 1], [40, 0.5], [9, 0]]
        assert axes[2].lines[-1].get_xydata().tolist() == [[9, 0], [40, 0]]

    def test_own_budgets(self):
        """share_x=False leaves each plot its own range. (clause)"""
        assert [ax.get_xlim() for ax in self._plot(share_x=False)] == [(2, 4), (10, 40), (1, 9)]

    def test_limits_of_the_user_are_kept(self):
        """Limits set in the block are neither changed nor shared. (clause)"""
        with PAPER.figure(1, 3) as (_, axes):
            self.CURVES.plot("F1")
            self.CURVES.plot("F2")
            axes[1].set_xlim(1, 1000)
            self.CURVES.plot("F3")
        assert [ax.get_xlim() for ax in axes] == [(2, 9), (1, 1000), (2, 9)]
        with PAPER.figure() as (_, [ax]):
            self.CURVES.plot("F1")
            ax.set_xlim(1, 100)
        assert ax.get_xlim() == (1, 100)

    def test_different_counts_are_not_shared(self):
        """Budgets in calls and in other counts have nothing in common. (detail)"""
        with PAPER.figure(1, 2) as (_, axes):
            success_curve([_run(4, 4)]).plot()
            success_curve([_run(20, 20)], count="unique").plot()
        assert [ax.get_xlim() for ax in axes] == [(2, 4), (10, 20)]


class TestCaption:
    def test_what_the_reader_must_know(self):
        """Threshold, number of runs, and what limits the comparison. (clause)"""
        runs = [_run(None, 4, refit=0.0), _run(2, 9), _run(9, 9, approach="DSR")]
        runs += [_run(1, 1, approach="A") for _ in range(3)]
        caption = success_curve(runs).caption(intervals=True)
        for part in (
            "below 0.1.",
            "of 1 to 3 runs",
            "Dotted: at least",
            "Wilson",
            "unsolved: 1 solved only by the refit",
        ):
            assert part in caption
        plain = success_curve([_run(2, 2)]).caption()
        assert "of 1 run." in plain
        assert not any(part in plain for part in ("Dotted", "Wilson", "refit", "without a result", "averaged"))

    def test_why_runs_stopped(self):
        """Says why curves are dotted and which runs count as unsolved, in words. (clause)"""
        runs = [
            _run(None, 2, stop="budget:time"), _run(None, 3, stop="early_stopping:budget:time"),
            _run(None, 3, stop="returned"), _run(None, 4), _run(9, 9, approach="DSR"),
            _run(None, 6, approach="DSR"), _run(None, 6, approach="DSR", stop="interrupted"),
        ]  # fmt: skip
        caption = success_curve(runs).caption()
        assert "not allowed to go on: 2 (limit of evaluated expressions), 1 (interrupted)." in caption
        assert "stopped early: 2 (limit of time), 1 (search ended)." in caption
        assert "not allowed" not in success_curve(runs[:4]).caption()  # it ends with the plot
        average = success_curve([*runs[:1], _run(None, 5, "F2", stop="budget:time")]).average()
        assert "stopped early: 2 (limit of time)." in average.caption()

    def test_average(self):
        """An average says so, and has no intervals or single threshold. (clause)"""
        curves = success_curve([_run(2, 4), _run(2, 4, "F2", threshold=0.2)])
        caption = curves.average().caption(intervals=True)
        assert "averaged over the datasets" in caption and "threshold of its dataset" in caption
        assert "Wilson" not in caption
        assert "averaged" not in success_curve([_run(2, 4, None)]).caption()  # a dataset without a name

    def test_dotted_only_in_a_shared_range(self):
        """With its axes, the caption knows how far a plot goes. (clause)"""
        curves = success_curve([_run(None, 10), _run(None, 100, "F2")])
        with PAPER.figure(columns=2) as (_, axes):
            curves.plot("F1")
            curves.plot("F2")
        captions = [curves.caption("F1"), curves.caption("F1", ax=axes[0]), curves.caption("F2", ax=axes[1])]
        assert ["Dotted" in caption for caption in captions] == [False, True, False]

    def test_missing_runs_of_approaches_without_a_curve(self, tmp_path):
        """They count too, for the dataset and noise of the caption. (clause)"""
        grid = make_grid(
            str(tmp_path), datasets=[make_dataset("ds1", budget=3), make_dataset("ds2", budget=3)],
            noise_levels=[0, 0.1], approaches=[ScriptedApproach(name="a"), ScriptedApproach(name="b")],
        )  # fmt: skip
        grid.jobs(dataset="ds1", approach="a", noise=0)[0].run()
        captions = [
            success_curve(grid, threshold=1.0).caption("ds1", noise=0),
            success_curve(select(grid, dataset="ds1"), threshold=1.0).average().caption(noise=0),
        ]
        assert ["not included: 3." in caption for caption in captions] == [True, True]  # 1 of a, 2 of b
