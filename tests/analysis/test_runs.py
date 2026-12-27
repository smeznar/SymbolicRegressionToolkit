"""Tests for SRToolkit.analysis.runs."""

import os
import re

import numpy as np
import pytest
from strategies import FitsAt1, ScriptedApproach, fit_with, make_dataset, make_grid

from SRToolkit.analysis import Runs, collect, iter_models, select
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.results import Results
from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory


def _result(approach="GP", dataset="F1", error=0.5, noise=None, seed=None):
    metadata = None if noise is None else {"dataset_metadata": {"noise": noise}}
    model = ModelResult(["X_0"], error)
    return EvalResult([model], RunHistory.from_calls([0]), approach, dataset_name=dataset, metadata=metadata, seed=seed)


def _ids(runs):
    return [(run.dataset, run.approach, run.seed, run.noise, run.noise_kind) for run in runs]


def _new_grid(folder):
    """Two datasets, clean and at one noise level, two approaches, seeds 7 and 8: 16 jobs."""
    return make_grid(
        str(folder),
        datasets=[make_dataset("ds1_0a1b2c3d", budget=3), make_dataset("ds2", budget=3)],
        approaches=[ScriptedApproach(name="a"), ScriptedApproach(name="b")],
        noise_levels=[0, 0.1],
    )


@pytest.fixture
def grid(tmp_path):
    """A ``_new_grid`` with all jobs done but seed 8 of approach "b": 12 done, 4 not."""
    grid = _new_grid(tmp_path / "results")
    for job in grid.jobs():
        if (job.approach_name, job.seed) != ("b", 8):
            job.run()
    return grid


@pytest.fixture
def read(monkeypatch):
    """The paths of the result files read during the test, in order."""
    paths = []
    load = Results.load
    monkeypatch.setattr(Results, "load", staticmethod(lambda path: paths.append(path) or load(path)))
    return paths


class TestSelectFromGrid:
    def test_done_and_missing_runs(self, grid):
        """Done jobs are the runs, the others are missing and cannot be loaded. (clause)"""
        runs = select(grid)
        assert (len(runs), len(runs.missing)) == (12, 4)
        assert {(run.approach, run.seed) for run in runs.missing} == {("b", 8)}
        with pytest.raises(FileNotFoundError, match="exp_8"):
            runs.missing[0].load()

    def test_filters_combine(self, grid):
        """Values of a filter are alternatives, filters are combined; short names work. (clause)"""
        runs = select(grid, dataset="ds1", approach=["a", "b"], seed=7, noise=0.1)
        assert _ids(runs) == [("ds1_0a1b2c3d", name, 7, 0.1, "gaussian") for name in ("a", "b")]

    def test_narrowing_equals_selecting_at_once(self, grid):
        """select(Runs) filters like select(grid), for the missing runs too. (implied)"""
        filters = dict(dataset=["ds1", "ds2"], approach="b", noise=0, noise_kind="gaussian")
        once, narrowed = select(grid, **filters), select(select(grid), **filters)
        assert _ids(once) == _ids(narrowed) and len(once) == 2
        assert _ids(once.missing) == _ids(narrowed.missing) and len(once.missing) == 2

    def test_reads_no_file_until_load(self, grid, read):
        """Selecting reads no results; each load reads the job's file again. (clause)"""
        run = select(grid, dataset="ds2", approach="a", seed=8, noise=0.1)[0]
        assert read == []
        result = run.load()
        assert run.load() is not result
        assert [os.path.relpath(path, grid.results_dir) for path in read] == ["ds2_gaussian0.1/a/exp_8.json"] * 2
        assert (result.dataset_name, result.approach_name) == ("ds2", "a")
        assert result.metadata["dataset_metadata"]["noise"]["seed"] == 8

    def test_checkpoint_of_a_moved_grid(self, tmp_path):
        """The checkpoint is found next to the result, not where the run wrote it. (regression)"""
        make = lambda folder: make_grid(  # noqa: E731
            str(tmp_path / folder), datasets=[make_dataset(budget=3)], approaches=[ScriptedApproach()],
            top_k=1, keep_checkpoint=True,
        )  # fmt: skip
        make("old").jobs(seed=7)[0].run()
        os.rename(tmp_path / "old", tmp_path / "new")
        result = select(make("new"))[0].load()
        assert result.checkpoint["path"] == str(tmp_path / "new" / "ds1" / "scripted" / "exp_7.sqlite")
        assert len(list(iter_models(result))) == result.num_evaluated
        os.remove(result.checkpoint["path"])
        assert select(make("new"))[0].load().checkpoint["path"].startswith(str(tmp_path / "old"))  # as saved

    def test_where_on_a_grid(self, grid, read):
        """where reads each run that passes the filters once, not the missing. (clause)"""
        runs = select(grid, approach="b", where=lambda result: result.metadata is None)  # without noise
        assert _ids(runs) == [(name, "b", 7, 0.0, None) for name in ("ds1_0a1b2c3d", "ds2")]
        assert (len(read), len(set(read)), len(runs.missing)) == (4, 4, 4)

    def test_result_of_another_ranking_is_refused(self, grid):
        """load raises for a result scored by another ranking. (clause)"""
        run = select(grid)[0]
        results = Results.load(run._source.result_path)
        results[0].ranking = "bed"
        results.save(run._source.result_path)
        with pytest.raises(ValueError, match="scored by the ranking 'bed'"):
            run.load()

    def test_kind_not_in_the_grid_raises(self, grid):
        """A known noise kind that the grid does not have raises. (clause)"""
        with pytest.raises(ValueError, match="noise_kind.*laplace"):
            select(grid, noise_kind="laplace")

    def test_noise_of_the_dataset_itself(self, tmp_path):
        """A dataset that already has noise counts as noisy, like its results. (regression)"""
        clean = make_dataset("ds", budget=3)
        noisy = [clean.with_noise(0.1, kind="laplace", seed=1), clean.with_noise(0.1), clean.with_noise(0.1)]
        grid = make_grid(str(tmp_path), datasets=[clean, *noisy], approaches=[ScriptedApproach()], num_experiments=1)
        for job in grid.jobs():
            job.run()
        runs = select(grid)  # noise without a seed differs each time, so the last two are not the same run
        expected = [("ds", "scripted", 7, *noise) for noise in [(0, None), (0.1, "laplace")] + 2 * [(0.1, "gaussian")]]
        assert _ids(runs) == _ids(select([run.load() for run in runs])) == expected
        assert _ids(select(grid, dataset="ds", noise=0.1, noise_kind="laplace")) == expected[1:2]


class TestSelectFromResults:
    def test_other_noise_metadata_is_ignored(self):
        """Only the entry with_noise writes is noise; metadata is the user's. (regression)"""
        assert _ids(select([_result(noise=0.1), _result(noise={"level": 0.1})])) == [("F1", "GP", None, 0.0, None)] * 2

    def test_noise_is_read_from_the_result(self):
        """A noisy result gets its clean name and noise; kinds are filtered. (clause)"""
        noise = {"base": "F1", "level": 0.1, "seed": 3}
        laplace = _result(dataset="F1_noise0.1_x", noise={**noise, "kind": "laplace"})
        gaussian = _result(dataset="F1_noise0.1_y", noise={**noise, "kind": "gaussian"})
        runs = select([_result(), laplace, gaussian])
        clean = ("F1", "GP", None, 0.0, None)
        noisy = ("F1", "GP", None, 0.1, "laplace")
        assert _ids(runs) == [clean, noisy, ("F1", "GP", None, 0.1, "gaussian")]
        assert _ids(select(runs, noise=0)) == [clean]
        assert _ids(select(runs, noise_kind="laplace")) == [clean, noisy]  # runs without noise are kept

    def test_loaded_results_describe_the_same_runs(self, grid):
        """Results loaded from a grid are the same runs as the grid's. (implied)"""
        runs = select(grid)
        loaded = select([run.load() for run in runs])
        assert _ids(loaded) == _ids(runs)
        with pytest.raises(ValueError, match=re.escape("seed 7, noise 0.1 (gaussian);")):  # not known to be the same
            select(runs, seed=7, noise=0.1) + loaded

    def test_where_sees_only_runs_that_pass_the_filters(self):
        """where keeps the runs for which it is true, after the other filters. (clause)"""
        seen = []
        results = [_result(error=0.5), _result(error=0.1), _result("other", error=0.1)]
        runs = select(results, approach="GP", where=lambda r: seen.append(r) or r.min_error < 0.3)
        assert [run.load() is results[1] for run in runs] == [True]
        assert len(seen) == 2

    @pytest.mark.parametrize(
        "filters, match",
        [
            ({"dataset": "F2"}, "dataset.*F2"),
            ({"approach": ["GP", "DSR"]}, "approach.*DSR"),
            ({"seed": 1}, "seed.*1"),
            ({"noise": 0.1}, "noise.*0.1"),
            ({"noise_kind": "gauss"}, "noise_kind.*'gauss'"),
        ],
        ids=["dataset", "approach", "seed", "noise", "noise-kind"],
    )
    def test_unknown_value_raises(self, filters, match):
        """A value no run has raises and is named. (clause)"""
        with pytest.raises(ValueError, match=match):
            select([_result()], **filters)

    @pytest.mark.parametrize(
        "filters",
        [
            {"dataset": []},
            {"approach": []},
            {"seed": []},
            {"noise": []},
            {"noise_kind": []},
        ],
        ids=["dataset", "approach", "seed", "noise", "noise-kind"],
    )
    def test_empty_filter_selects_nothing(self, grid, filters):
        """An empty list selects no run, done or missing, from any source. (boundary)"""
        from_results, from_grid = select([_result()], **filters), select(grid, **filters)
        narrowed = select(select(grid), **filters)
        assert (len(from_results), len(from_grid), len(narrowed)) == (0, 0, 0)
        assert (len(from_grid.missing), len(narrowed.missing)) == (0, 0)

    @pytest.mark.parametrize("wrap", [list, select], ids=["results", "runs"])
    def test_noise_kind_of_only_clean_runs(self, wrap):
        """Runs without noise pass a kind filter also when no run has noise. (regression)"""
        assert len(select(wrap([_result()]), noise_kind="gaussian")) == 1

    @pytest.mark.parametrize(
        "source, got",
        [
            (None, "got NoneType."),
            ("results/", "got str with str."),
            ([_result(), None], "got list with NoneType."),
            ([_result(), 1], "got list with int."),
            (list(select([_result()])), "got list with Run."),
        ],
        ids=["none", "path", "none-in-list", "mixed-list", "list-of-run"],
    )
    def test_wrong_source_raises(self, source, got):
        """Anything but results is refused, also among results. (clause)"""
        with pytest.raises(TypeError, match=got):
            select(source)


class TestRuns:
    def test_runs_behave_like_a_list(self, grid):
        """len, iteration and index agree; repr gives the four counts. (clause)"""
        runs = select(grid, approach="b")
        listed = list(runs)
        assert (len(runs), len(listed)) == (4, 4)
        assert (runs[0] is listed[0], runs[-1] is listed[-1]) == (True, True)
        assert re.findall(r"\d+", repr(runs)) == ["4", "4", "2", "1"]  # runs, missing, datasets, approaches

    def test_slice_gives_runs(self, grid):
        """A slice is a selection of those runs, with none missing. (clause)"""
        runs = select(grid)
        part = runs[1:3]
        assert isinstance(part, Runs)
        assert (_ids(part), len(part.missing)) == (_ids(runs)[1:3], 0)

    def test_run_repr_shows_the_public_fields(self):
        """repr of a run names what it is, not where its result is. (detail)"""
        run = select([_result(seed=3)])[0]
        assert repr(run) == "Run(dataset='F1', approach='GP', seed=3, noise=0.0, noise_kind=None)"

    def test_overlap_is_kept_once(self, grid, tmp_path):
        """A run in both selections counts once; they do not change. (clause)"""
        a, seed_7 = select(grid, approach="a"), select(grid, seed=7)
        joined = a + seed_7  # 8 runs each, 4 of them in both
        assert (len(joined), len(joined.missing), len(a), len(seed_7)) == (12, 0, 8, 8)
        b = select(grid, approach="b")
        assert (len((a + b).missing), len((b + a).missing)) == (4, 4)  # of both selections
        assert len(select(grid) + select(_new_grid(tmp_path / "results"))) == 12  # the same grid, made again
        same = _result()
        assert len(select([same]) + select([same, _result()])) == 2

    def test_missing_run_done_elsewhere(self, grid, tmp_path):
        """A run missing in one selection and done in the other is done. (clause)"""
        before = select(grid)
        for job in grid.jobs(state="remaining"):
            job.run()
        after, not_run = select(grid), select(_new_grid(tmp_path / "copy"))
        assert (len(before), len(before.missing), len(not_run.missing)) == (12, 4, 16)
        joined = [before + after, after + before, not_run + after]
        assert [(len(runs), len(runs.missing)) for runs in joined] == [(16, 0)] * 3

    def test_two_results_of_one_run_raise(self, grid, tmp_path):
        """Different results of the same run are not mixed. (clause)"""
        other = make_grid(
            str(tmp_path / "other"), datasets=[make_dataset("ds2", budget=3)], approaches=[ScriptedApproach(name="a")]
        )
        other.jobs(seed=7)[0].run()
        with pytest.raises(ValueError, match="Two results of dataset 'ds2', approach 'a', seed 7"):
            select(grid) + select(other)

    def test_results_with_a_seed(self):
        """Loaded results of one run raise too, unless filtered out or of other noise draws. (clause)"""
        results = [_result(seed=1, error=0.5), _result(seed=1, error=0.1), _result(seed=2)]
        with pytest.raises(ValueError, match="Two results of"):
            select(results)
        assert [run.seed for run in select(results, seed=2)] == [2]
        assert len(select([_result(dataset=None, seed=1), _result(dataset=None, seed=1)])) == 2  # may be other data
        noise = {"base": "F1", "level": 0.1, "kind": "gaussian"}
        assert len(select([_result(seed=1, noise={**noise, "seed": s}) for s in (0, 1)])) == 2


class TestCollect:
    def test_rows_of_a_grid(self, grid, read):
        """A row per done run: identity, values, functions; read one by one. (clause)"""
        runs = select(grid, dataset="ds2", noise=0.1)
        reads_before = []  # files read before each call of the function
        rows = collect(
            runs,
            ["min_error", "counts.proposed"],
            calls=lambda result: reads_before.append(len(read)) or result.evaluation_calls,
        )
        assert (reads_before, len(read)) == ([1, 2, 3], 3)
        columns = ("dataset", "approach", "seed", "noise", "noise_kind", "min_error", "counts.proposed", "calls")
        assert [tuple(row) for row in rows] == [columns] * 3
        assert [tuple(row.values())[:5] for row in rows] == _ids(runs)
        assert [row["min_error"] for row in rows] == [run.load().min_error for run in runs]
        assert [(row["counts.proposed"], row["calls"]) for row in rows] == [(3, 3)] * 3

    def test_augmentation_only_some_runs_have(self):
        """A value is None where it is missing; a stored nan or None is kept. (clause)"""
        results = [_result(error=error) for error in (1, 2, 3)]
        results[0].add_augmentation("score", {"value": float("inf"), "best": "X_0"}, "A")
        results[1].add_augmentation("score", {"value": float("nan")}, "A")
        rows = collect(results, ["score.value", "score.best", "wall_time"])  # no run has a wall time
        values = [(row["score.value"], row["score.best"], row["wall_time"]) for row in rows]
        np.testing.assert_equal(values, [(float("inf"), "X_0", None), (float("nan"), None, None), (None,) * 3])

    @pytest.mark.parametrize("name", ["rmse_0.1", "rmse_0.1.best_value", "rmse_0.best_value"])
    def test_names_with_dots(self, name):
        """A dot in the name of an augmentation does not hide it. (regression)"""
        result = _result()
        result.add_augmentation("rmse_0", {"best_value": 1, "1": 2}, "A")
        result.add_augmentation("rmse_0.1", {"best_value": 3}, "A")
        found = {"rmse_0.1": result.augmentations["rmse_0.1"], "rmse_0.1.best_value": 3, "rmse_0.best_value": 1}
        assert collect([result], name)[0][name] == found[name]

    @pytest.mark.parametrize(
        "name, available",
        [
            ("min_eror", "min_error.*score"),
            ("score.valu", "available: _type, value"),
            ("min_error.x", "available: none"),
            ("top_models", "min_error"),  # a method, not a value
            ("_ranking", "min_error"),
        ],
        ids=["typo", "typo-in-key", "key-of-a-number", "method", "private"],
    )
    def test_value_of_no_run_raises(self, name, available):
        """A name that no run has raises and lists the names there are. (clause)"""
        result = _result()
        result.add_augmentation("score", {"value": 2}, "A")
        with pytest.raises(ValueError, match=f"{name}.*{available}"):
            collect([result], name)

    def test_all_models_that_were_not_kept_raise(self, tmp_path):
        """all_models of a compact result raises instead of being None. (clause)"""
        with pytest.raises(ValueError, match="iter_models"):
            collect([_run_of_five(tmp_path, "compact")], "all_models")

    @pytest.mark.parametrize(
        "values, functions, name",
        [
            (["min_error"], {"min_error": lambda result: 0}, "min_error"),
            (["seed"], {}, "seed"),
            (["top_k", "top_k"], {}, "top_k"),
        ],
        ids=["value-and-function", "identity-column", "value-twice"],
    )
    def test_repeated_column_raises(self, values, functions, name):
        """Two columns of one name raise instead of one replacing the other. (clause)"""
        with pytest.raises(ValueError, match=f"called {name}"):
            collect([_result()], values, **functions)

    def test_no_runs(self):
        """No runs can be joined, selected from and collected. (boundary)"""
        assert collect(select(Runs([]) + Runs([])), ["min_error"]) == []


# For y = x + x^2, the last two are the best (errors 0 and 1). The front is all but X_0+X_0 (worse than the
# shorter X_0^2) and the last (worse than the exact one), so X_0+X_0 is in neither.
_FIVE = [["X_0"], ["X_0", "^2"], ["X_0", "+", "X_0"], ["X_0", "^2", "+", "X_0"], ["X_0", "^2", "+", "X_0", "+", "1"]]
_BEST, _SECOND = "X_0^2+X_0", "X_0^2+X_0+1"


def _exprs(models):
    return sorted("".join(model.expr) for model in models)


def _run_of_five(tmp_path, kind):
    """A run of the ``_FIVE`` with the top 2 scored by an augmenter. ``"compact"``, it keeps the top 2, its
    front and a checkpoint; ``"loaded"`` is that saved and loaded, so the front has its own copies."""
    path = tmp_path / "run.sqlite"
    X = np.arange(1.0, 9.0)[:, None]
    evaluator = Evaluator(X, X[:, 0] + X[:, 0] ** 2, success_threshold=-1, checkpoint=path)
    for expr in _FIVE:
        evaluator.evaluate_expr(expr)
    evaluator.close()
    results = Results.from_checkpoint(path, top_k=2, keep_all_models=kind == "full")
    for model in results[0].top_models():
        model.add_augmentation("score", {"value": 1}, "A")
    if kind == "loaded":
        results.save(tmp_path / "run.json")
        results = Results.load(tmp_path / "run.json")
    return results[0]


@pytest.fixture(params=["full", "compact", "loaded"])
def run_of_five(request, tmp_path):
    return _run_of_five(tmp_path, request.param)


class TestIterModels:
    @pytest.mark.parametrize(
        "scope, expected",
        [
            ("all", ["X_0", "X_0^2", "X_0+X_0", _BEST, _SECOND]),
            ("best", [_BEST]),
            ("top", [_BEST, _SECOND]),
            ("pareto", ["X_0", "X_0^2", _BEST]),
            (["best", "top", "pareto"], ["X_0", "X_0^2", _BEST, _SECOND]),
        ],
        ids=["all", "best", "top", "pareto", "list"],
    )
    def test_scopes(self, run_of_five, scope, expected):
        """Every scope gives its models, each once, for any kind of result. (clause)"""
        assert _exprs(iter_models(run_of_five, scope)) == sorted(expected)

    def test_full_result_gives_every_model(self):
        """A result with all models gives them all, not its top_k, without a checkpoint. (clause)"""
        models = [ModelResult([f"X_{i}"], error) for i, error in enumerate([0.3, 0.1, 0.4, 0.2])]
        result = EvalResult(models, RunHistory.from_calls([0, 1, 2, 3]), "GP", top_k=1)
        assert _exprs(iter_models(result)) == ["X_0", "X_1", "X_2", "X_3"]

    def test_augmented_by(self, run_of_five):
        """Only the scope's augmented models, without the checkpoint. (clause)"""
        run_of_five.checkpoint = None
        assert _exprs(iter_models(run_of_five, augmented_by="score")) == [_BEST, _SECOND]
        assert _exprs(iter_models(run_of_five, "best", augmented_by="score")) == [_BEST]

    @pytest.mark.parametrize("top_k", [1, 3], ids=["some-kept", "every-kept"])
    def test_all_gives_the_kept_versions(self, tmp_path, top_k):
        """Scope "all" gives the refit and augmentations of a kept model. (clause)"""
        X = np.array([[1.0], [2.0], [3.0]])
        path = tmp_path / "run.sqlite"
        evaluator = Evaluator(X, 4 * X[:, 0], success_threshold=-1, settings=fit_with(FitsAt1), checkpoint=path)
        for expr in (["C", "*", "X_0"], ["X_0"], ["X_0", "*", "C"]):  # top_k=1 keeps the first two (best and front)
            evaluator.evaluate_expr(expr)
        evaluator.stop("done")
        evaluator.reevaluate(["C", "*", "X_0"], [3.9])
        result = evaluator.get_results(top_k=top_k, keep_all_models=False)[0]
        evaluator.close()
        result.checkpoint = Results.from_checkpoint(path)[0].checkpoint
        [best] = iter_models(result, "best")
        best.add_augmentation("score", {"value": 1}, "A")
        models = {"".join(model.expr): model for model in iter_models(result)}
        r = np.sqrt(14 / 3)  # the RMS of X_0; the error of a*X_0 is |4 - a| * r
        assert (best.error, best.refitted_error, best.refitted_parameters[0]) == pytest.approx((3 * r, 0.1 * r, 3.9))
        assert {expr: model.error for expr, model in models.items()} == pytest.approx(
            {"C*X_0": 3 * r, "X_0": 3 * r, "X_0*C": 3 * r}
        )
        assert models["C*X_0"] == best
        assert [model.refitted_error for expr, model in models.items() if expr != "C*X_0"] == [None, None]

    def test_augmented_copy_in_one_scope_is_found(self, tmp_path):
        """Adding a scope never loses an augmented model. (implied)"""
        result = _run_of_five(tmp_path, "loaded")
        for model in result.top_models():
            model.add_augmentation("late", {"value": 1}, "A")
        assert _exprs(iter_models(result, "top", augmented_by="late")) == [_BEST, _SECOND]
        assert _exprs(iter_models(result, ["top", "pareto"], augmented_by="late")) == [_BEST, _SECOND]

    def test_unreachable_models_raise(self, tmp_path):
        """Without its checkpoint, a compact result does not give only some models. (clause)"""
        result = _run_of_five(tmp_path, "compact")
        (tmp_path / "run.sqlite").unlink()
        models = iter_models(result)
        with pytest.raises(FileNotFoundError, match="run.sqlite"):
            next(models)
        result.checkpoint = None
        with pytest.raises(ValueError, match="keeps 4 of its 5 models"):
            iter_models(result)

    @pytest.mark.parametrize(
        "arguments, match",
        [
            (("front",), "scope.*front"),
            ((["top", "front"],), "scope.*front"),
            (("all", "scor"), "no augmentation 'scor'; it has .'score'"),
        ],
        ids=["scope", "scope-in-list", "augmentation"],
    )
    def test_invalid_arguments_raise(self, arguments, match):
        """An unknown scope or augmentation raises when called. (clause)"""
        result = _result()
        result.all_models[0].add_augmentation("score", {"value": 1}, "A")
        with pytest.raises(ValueError, match=match):
            iter_models(result, *arguments)
