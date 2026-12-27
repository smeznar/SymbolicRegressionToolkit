import contextlib
import importlib
import json
import operator
import os
import pathlib
import re
import resource
import signal
import sqlite3
import sys
import tempfile
import warnings

import numpy as np
import pytest
from strategies import FitsAt1, fit_with, result_answers, result_dict

from SRToolkit.evaluation import results as results_module
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.evaluation.model_store import ModelStore
from SRToolkit.evaluation.parameter_estimator import ScipyMinimize
from SRToolkit.evaluation.results import ResultAugmenter, Results
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory

# ── Shared data ────────────────────────────────────────────────────────────────

_X = np.array([[1.0, 2.0], [8.0, 4.0], [5.0, 4.0], [7.0, 9.0]])
_y = np.array([3.0, 0.0, 3.0, 11.0])  # y = 2*X_1 - X_0; optimal: ["C","*","X_1","-","X_0"]


# ── Helpers ───────────────────────────────────────────────────────────────────


class _TestAugmenter(ResultAugmenter):
    def write_results(self, results: EvalResult) -> None:
        results.add_augmentation(self.name, {"value": 42}, self._type)

    def to_dict(self, base_path: str, name: str) -> dict:
        return {"name": self.name}


class _FailingAugmenter(ResultAugmenter):
    def write_results(self, results: EvalResult) -> None:
        raise RuntimeError("intentional failure")

    def to_dict(self, base_path: str, name: str) -> dict:
        return {}


def _make_se(**kwargs):
    defaults = dict(seed=42, success_threshold=-1)
    defaults.update(kwargs)
    return Evaluator(_X, _y, **defaults)


def _single_result(approach_name="", top_k=5):
    se = _make_se()
    se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
    return se.get_results(approach_name=approach_name, top_k=top_k)


# ══ Spec tests (black-box, from the docstrings) ══════════════════════════════


def _three_model_evaluator(**kwargs):
    se = Evaluator(_X, _y, seed=0, success_threshold=-1, **kwargs)
    for expr in (["C", "*", "X_1", "-", "X_0"], ["X_0", "+", "X_1"], ["X_0"]):
        se.evaluate_expr(expr)
    return se


def _plain_result(expr, error=0.5, approach_name="", **fields):
    return EvalResult(
        all_models=[ModelResult(expr, error)], history=RunHistory.from_calls([0]), approach_name=approach_name, **fields
    )


def _results_of(*results):
    container = Results()
    container.results.extend(results)
    return container


def _model_lines(out):
    return [line for line in out.splitlines() if line.startswith("  ") and "error=" in line]


def _exprs(models):
    return [(m.expr, m.error) for m in models]


class _NonDeterministicMinimize(ScipyMinimize):
    """ScipyMinimize declared not deterministic, as a GPU estimator would be."""

    deterministic = False


_NON_DETERMINISTIC = Settings(estimation={"estimator_class": f"{__name__}._NonDeterministicMinimize"})


_R = np.sqrt(14 / 3)  # the RMS of X_0 = [1, 2, 3]; the error of a*X_0 is |4 - a| * _R


def _reevaluated(constants, checkpoint=None):
    """A stopped run on y = 4*X_0 = 2*X_1, then reevaluated with ``constants``: (expression, constant) pairs.

    The search finds the errors 3r, 3r, 3r, 2r (r = ``_R``) for X_0, C*X_0, X_0*C and C*X_1.
    """
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    se = Evaluator(X, 4 * X[:, 0], seed=0, success_threshold=1.0, settings=fit_with(FitsAt1), checkpoint=checkpoint)
    for expr in (["X_0"], ["C", "*", "X_0"], ["X_0"], ["X_0", "*", "C"], ["C", "*", "X_1"]):
        se.evaluate_expr(expr)
    se.stop("done")
    for expr, constant in constants:
        se.reevaluate(expr, [constant])
    return se


class _WriteOnlyAugmenter(ResultAugmenter):
    def write_results(self, results):
        results.add_augmentation(self.name, {"value": 1}, self._type)


class _TaggedAugmenter(ResultAugmenter):
    """Writes experiment- and model-level data and formats both with a recognisable text."""

    def write_results(self, results):
        results.add_augmentation(self.name, {"tag": self.name}, self._type)
        for model in results.all_models:
            model.add_augmentation(self.name, {"tag": self.name}, self._type)

    def to_dict(self, base_path, name):
        return {}

    @classmethod
    def format_eval_result(cls, data):
        return f"    EVALTEXT-{data['tag']}"

    @classmethod
    def format_model_result(cls, data):
        return f"MODELTEXT-{data['tag']}"


class _SilentAugmenter(_TaggedAugmenter):
    @classmethod
    def format_eval_result(cls, data):
        return ""

    @classmethod
    def format_model_result(cls, data):
        return ""


class _OrderRecorder(ResultAugmenter):
    def write_results(self, results):
        results.add_augmentation(self.name, {"saw_first": "first" in results.augmentations}, self._type)

    def to_dict(self, base_path, name):
        return {}


class _PartlyFailingAugmenter(ResultAugmenter):
    def write_results(self, results):
        results.add_augmentation(self.name, {"partial": True}, self._type)
        raise RuntimeError("intentional failure")

    def to_dict(self, base_path, name):
        return {}


class TestResultAugmenter:
    def test_subclass_type_is_its_import_path(self, monkeypatch):
        """``_type`` resolves to the subclass through its import path. (clause)"""
        # Made inside the test (as a class statement would), so mutation testing sees its creation.
        sub = type("_LateAugmenter", (_WriteOnlyAugmenter,), {"__module__": __name__, "__qualname__": "_LateAugmenter"})
        monkeypatch.setattr(sys.modules[__name__], "_LateAugmenter", sub, raising=False)
        module, _, name = sub._type.rpartition(".")
        assert getattr(importlib.import_module(module), name) is sub

    def test_default_format_eval_result_is_one_line_per_entry(self):
        """Default: one indented ``key: value`` line per entry. (clause)"""
        text = ResultAugmenter.format_eval_result({"_type": "T", "a": 1, "b": "x"})
        lines = text.splitlines()
        assert [line.strip() for line in lines] == ["a: 1", "b: x"]
        assert all(line != line.lstrip() for line in lines)

    def test_default_format_model_result_joins_pairs(self):
        """Default: ``key=value`` pairs joined by ", ", without _type. (clause)"""
        assert ResultAugmenter.format_model_result({"_type": "T", "a": 1, "b": "x"}) == "a=1, b=x"

    @pytest.mark.parametrize(
        "hook",
        [
            pytest.param(
                lambda: _WriteOnlyAugmenter("w").to_dict("dir", "n"),
                id="to_dict",
            ),
            pytest.param(lambda: _WriteOnlyAugmenter.from_dict({}), id="from_dict"),
        ],
    )
    def test_optional_hooks_raise_not_implemented(self, hook):
        """A subclass need not implement to_dict/from_dict; they raise. (clause)"""
        with pytest.raises(NotImplementedError):
            hook()


class TestResultsContainer:
    def test_new_results_is_empty(self, capsys):
        """New Results: length 0, iterates nothing, prints nothing. (boundary)"""
        results = Results()
        results.print_results()
        assert (len(results), list(results), capsys.readouterr().out) == (0, [], "")

    def test_list_access_follows_order_of_adding(self):
        """Indexing and iteration follow the order results were added. (clause)"""
        a = _results_of(_plain_result(["X_0"]))
        a += _results_of(_plain_result(["X_1"]), _plain_result(["C"]))
        assert [r.best_expr for r in a] == ["X_0", "X_1", "C"]
        assert [r.best_expr for r in a] == ["X_0", "X_1", "C"]  # iterating again
        assert (len(a), a[-1] is a[2], a[-3] is a[0], a[0] is a.results[0]) == (3, True, True, True)

    @pytest.mark.parametrize("use", ["getitem", "print", "augment"])
    @pytest.mark.parametrize(
        "index, error",
        [(1.0, TypeError), ("0", TypeError), (slice(0, 1), TypeError), (2, IndexError), (-3, IndexError)],
        ids=["float", "str", "slice", "past-end", "before-start"],
    )
    def test_invalid_index_raises(self, use, index, error):
        """Non-integer index: TypeError; out of range: IndexError. (clause)"""
        results = _results_of(_plain_result(["X_0"]), _plain_result(["X_1"]))
        call = {
            "getitem": lambda: results[index],
            "print": lambda: results.print_results(experiment_number=index),
            "augment": lambda: results.augment(_TaggedAugmenter("t"), experiment_number=index),
        }[use]
        with pytest.raises(error, match=r"(?i)index|indices|experiment_number"):
            call()

    @pytest.mark.parametrize("use", ["getitem", "print", "augment"])
    def test_numpy_integer_index_is_accepted(self, use, capsys):
        """A NumPy integer index selects like an int. (clause)"""
        results = _results_of(_plain_result(["X_0"]), _plain_result(["X_1"]))
        if use == "getitem":
            assert results[np.int64(1)] is results.results[1]
        elif use == "print":
            results.print_results(experiment_number=np.int64(1))
            assert "X_1" in capsys.readouterr().out
        else:
            results.augment(_TaggedAugmenter("t"), experiment_number=np.int64(1))
            assert ["t" in r.augmentations for r in results] == [False, True]


class TestResultsMerge:
    def test_add_returns_new_results_these_first(self):
        """``a + b`` is new, a's results then b's; operands unchanged. (clause)"""
        a = _results_of(_plain_result(["X_0"]))
        b = _results_of(_plain_result(["X_1"]), _plain_result(["C"]))
        merged = a + b
        assert merged is not a and merged is not b
        assert [id(r) for r in merged] == [id(a[0]), id(b[0]), id(b[1])]  # shared, not copied (detail)
        assert (len(a), len(b)) == (1, 2)

    def test_iadd_appends_in_place(self):
        """``a += b`` appends b's results to a itself; b unchanged. (clause)"""
        a = _results_of(_plain_result(["X_0"]))
        b = _results_of(_plain_result(["X_1"]), _plain_result(["C"]))
        before, first = a, a[0]
        a += b
        assert a is before
        assert [id(r) for r in a] == [id(first), id(b[0]), id(b[1])]
        assert len(b) == 2

    @pytest.mark.parametrize("op", [operator.add, operator.iadd], ids=["add", "iadd"])
    @pytest.mark.parametrize(
        "datasets, name, data_hash, warns",
        [
            (("d", "d"), "test_rmse", "new", True),
            (("d", "d"), "test_rmse", "old", False),
            (("d", "other"), "test_rmse", "new", False),
            (("d", "d"), "extrapolation", "new", False),
            ((None, None), "test_rmse", "new", False),
        ],
        ids=["other-data", "same-data", "other-dataset", "other-score", "no-dataset-name"],
    )
    def test_merge_warns_on_different_test_data(self, op, datasets, name, data_hash, warns):
        """Merging warns if one dataset's same score comes from different data. (clause)"""

        def scored(dataset, name, data_hash):
            result = _plain_result(["X_0"], dataset_name=dataset)
            result.add_augmentation(name, {"data_hash": data_hash}, "HoldoutMetric")
            return _results_of(result)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            merged = op(scored(datasets[0], "test_rmse", "old"), scored(datasets[1], name, data_hash))
        assert len(merged) == 2
        caught = [w for w in caught if w.category is UserWarning]  # not a ResourceWarning of another test
        assert len(caught) == warns
        if warns:
            assert "'test_rmse' of 'd'" in str(caught[0].message)
            assert caught[0].filename == __file__

    @pytest.mark.parametrize("op", ["add", "iadd"])
    def test_non_results_operand_raises_type_error(self, op):
        """``+``/``+=`` with a non-Results operand: TypeError. (detail)"""
        # Decided: return NotImplemented, so Python raises its usual TypeError.
        a = _results_of(_plain_result(["X_0"]))
        with pytest.raises(TypeError):
            if op == "add":
                a + [_plain_result(["X_1"])]
            else:
                a += [_plain_result(["X_1"])]


class TestResultsAssembly:
    """Building an EvalResult (through get_results and from_checkpoint)."""

    @pytest.mark.parametrize(
        "metadata, dataset_name, remaining",
        [
            ({"dataset_name": "d", "k": 1}, "d", {"k": 1}),
            ({"dataset_name": "d"}, "d", None),
            ({}, None, {}),
            (None, None, None),
        ],
        ids=["with-others", "only-name", "empty", "none"],
    )
    def test_dataset_name_moves_out_of_metadata(self, metadata, dataset_name, remaining):
        """``metadata["dataset_name"]`` becomes ``dataset_name``. (clause)"""
        se = Evaluator(_X, _y, seed=0, metadata=metadata)
        se.evaluate_expr(["X_0"])
        result = se.get_results()[0]
        assert (result.dataset_name, result.metadata) == (dataset_name, remaining)

    def test_result_stores_the_run_settings(self):
        """Approach, top_k, threshold, default constant, limits are kept. (clause)"""
        se = Evaluator(_X, _y, seed=0, success_threshold=0.5)
        se.evaluate_expr(["X_0"])
        result = se.get_results("A", 3)[0]
        settings = (result.approach_name, result.top_k, result.success_threshold, result.default_constant)
        assert settings == ("A", 3, 0.5, se.default_constant)
        assert result.limits == se.limits

    def test_compact_result_keeps_top_models_and_no_history(self):
        """With a summary, the models are the top ones and the history is empty. (clause)"""
        se = _three_model_evaluator()
        full = se.get_results(top_k=2)[0]
        compact = se.get_results(top_k=2, keep_all_models=False)[0]
        assert _exprs(compact.summary.top_models) == _exprs(full.top_models(2))
        assert compact.history == RunHistory()

    def test_result_is_unchanged_by_later_evaluations(self):
        """A result is a snapshot: later evaluations don't change it. (detail)"""
        se = Evaluator(_X, _y, seed=0)
        se.evaluate_expr(["X_0"])
        result = se.get_results()[0]
        se.evaluate_expr(["X_1"])
        se.count_skip("x")
        assert (result.trace(), len(result.all_models), result.skips) == ([0], 1, {})

    @pytest.mark.parametrize(
        "constants, top, front, errors",
        [
            ([(["C", "*", "X_0"], 3.9)], ["C*X_0", "C*X_1"], ["X_0", "C*X_0"], [0.1 * _R, 2 * _R]),
            (
                [(["C", "*", "X_0"], 4.0), (["C", "*", "X_1"], 2.0)],
                ["C*X_1", "C*X_0"],
                ["X_0", "C*X_1"],
                [0.0, 0.0],
            ),
            (
                [(["X_0", "*", "C"], 4.0), (["C", "*", "X_0"], 4.0)],
                ["C*X_0", "X_0*C"],
                ["X_0", "C*X_0"],
                [0.0, 0.0],
            ),
        ],
        ids=["enters-top-k", "tie-lower-search-error", "tie-first-evaluated"],
    )
    def test_reevaluated_models_rank_alike_in_full_and_compact(self, constants, top, front, errors):
        """Top models and front use the new errors, full or compact. (clause)"""
        se = _reevaluated(constants)
        full = se.get_results(top_k=2)[0]
        compact = se.get_results(top_k=2, keep_all_models=False)[0]
        assert ["".join(m.expr) for m in full.top_models()] == top
        assert ["".join(m.expr) for m in full.pareto_front()] == front
        np.testing.assert_allclose([m.best_error for m in full.top_models()], errors, atol=1e-12)
        np.testing.assert_equal(result_answers(compact, 2), result_answers(full, 2))

    @pytest.mark.parametrize("keep_all_models", [True, False], ids=["full", "compact"])
    def test_search_measures_ignore_reevaluation(self, keep_all_models):
        """Trace measures describe the search, not later constants. (clause)"""
        se = _reevaluated([(["C", "*", "X_0"], 3.9)])  # error 0.1r = 0.22, below the threshold 1
        result = se.get_results(top_k=2, keep_all_models=keep_all_models)[0]
        assert (result.success, result.calls_to_threshold(), result.calls_to_threshold(5.0)) == (True, None, 5)
        assert result.best_so_far() == [(1, 0), (5, 3)]
        np.testing.assert_allclose(result.best_error_within([1, 4, 5, 99]), [3 * _R, 3 * _R, 2 * _R, 2 * _R])
        if not keep_all_models:
            np.testing.assert_allclose([m.error for _, _, m in result.summary.incumbents], [3 * _R, 2 * _R])

    @pytest.mark.parametrize(
        "source, calls, warns",
        [
            ("get_results", [["X_0"], ["C"]], True),
            ("get_results", [["X_0"]], False),
            ("compact", [["X_0"], ["C"]], False),
            ("from_checkpoint", [["X_0"], ["C"]], True),
        ],
        ids=["get-results-above", "at-limit", "compact", "from-checkpoint-above"],
    )
    def test_large_run_warns(self, tmp_path, monkeypatch, source, calls, warns):
        """Warns above the model limit (patched to 1), not with a summary. (clause)"""
        monkeypatch.setattr(results_module, "_LARGE_RUN_MODELS", 1)
        path = tmp_path / "run.sqlite"
        se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 5.0]), checkpoint=path)
        for expr in calls:
            se.evaluate_expr(expr)  # neither fits exactly, so both are stored
        se.close() if source == "from_checkpoint" else None
        build = {
            "get_results": lambda: se.get_results(),
            "compact": lambda: se.get_results(top_k=1, keep_all_models=False),
            "from_checkpoint": lambda: Results.from_checkpoint(path),
        }[source]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            build()
        messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        assert ["keep_all_models" in m for m in messages] == ([True] if warns else [])

    @pytest.mark.parametrize("source", ["get_results", "from_checkpoint"])
    def test_large_run_warning_points_at_the_caller(self, tmp_path, monkeypatch, source):
        """The large-run warning names the user's call site. (implied)"""
        monkeypatch.setattr(results_module, "_LARGE_RUN_MODELS", 1)
        path = tmp_path / "run.sqlite"
        se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 5.0]), checkpoint=path)
        se.evaluate_expr(["X_0"])
        se.evaluate_expr(["C"])
        if source == "from_checkpoint":
            se.close()
        with pytest.warns(UserWarning, match="keep_all_models") as caught:
            se.get_results() if source == "get_results" else Results.from_checkpoint(path)
        assert caught.pop(UserWarning).filename == __file__  # not a ResourceWarning of another test


class TestResultsPrintResults:
    def test_prints_every_experiment_in_order(self, capsys):
        """None prints every experiment, in order, each with a header. (clause)"""
        _results_of(_plain_result(["X_0"]), _plain_result(["X_1"])).print_results()
        out = capsys.readouterr().out
        positions = [out.index(s) for s in ("=== Experiment 1/2 ===", "X_0", "=== Experiment 2/2 ===", "X_1")]
        assert positions == sorted(positions)

    @pytest.mark.parametrize("number", [0, -1], ids=["first", "last-negative"])
    def test_prints_only_the_selected_experiment(self, capsys, number):
        """Prints only results[i], without an experiment header. (clause)"""
        _results_of(_plain_result(["X_0"]), _plain_result(["C"])).print_results(experiment_number=number)
        out = capsys.readouterr().out
        assert ("X_0" in out, "C" in out.replace("Calls", "")) == ((True, False) if number == 0 else (False, True))
        assert "=== Experiment" not in out  # decided: no header for one selected experiment (detail)

    @pytest.mark.parametrize("detailed", [False, True], ids=["summary", "detailed"])
    def test_prints_each_field_of_a_result(self, capsys, detailed):
        """Prints dataset, approach, success, stop reason, time; metadata only when detailed. (clause)"""
        result = _plain_result(
            ["X_0"],
            approach_name="appr_y",
            success_threshold=1.0,
            dataset_name="dset_x",
            stop_reason="budget:proposed",
            wall_time=12.5,
            metadata={"note_k": "val_z"},
        )
        _results_of(result).print_results(detailed=detailed)
        out = capsys.readouterr().out
        shown = ("X_0", "appr_y", "Success: True", "dset_x", "budget:proposed", "12.5")
        assert [s in out for s in shown] == [True] * 6
        assert ("note_k" in out, "val_z" in out) == (detailed, detailed)

    @pytest.mark.parametrize("deterministic", [True, False], ids=["deterministic", "not"])
    def test_marks_not_reproducible_run(self, capsys, deterministic):
        """A run that is not deterministic is marked as not reproducible. (clause)"""
        _results_of(_plain_result(["X_0"], deterministic=deterministic)).print_results()
        assert ("not reproducible" in capsys.readouterr().out.lower()) is (not deterministic)

    @pytest.mark.parametrize("accessed", [True, False, None])
    def test_marks_run_that_read_the_targets(self, capsys, accessed):
        """Only a run known to have read the targets is marked. (clause)"""
        _results_of(_plain_result(["X_0"], targets_accessed=accessed)).print_results()
        assert ("read the targets" in capsys.readouterr().out.lower()) is (accessed is True)

    @pytest.mark.parametrize("single_pass", [True, False, None])
    def test_marks_single_pass_run(self, capsys, single_pass):
        """Only a run known to be single-pass is marked, in place of the targets line. (clause)"""
        _results_of(_plain_result(["X_0"], targets_accessed=True, single_pass=single_pass)).print_results()
        out = capsys.readouterr().out.lower()
        assert ("single pass" in out, "read the targets" in out) == (single_pass is True, single_pass is not True)

    def test_unset_dataset_and_approach_are_not_printed(self, capsys):
        """No dataset, approach or metadata line when unset or empty. (detail)"""
        _results_of(_plain_result(["X_0"], metadata={})).print_results(detailed=True)
        out = capsys.readouterr().out.lower()
        assert ("dataset" in out, "approach" in out, "metadata" in out) == (False, False, False)

    @pytest.mark.parametrize("number", [None, 0], ids=["all-experiments", "selected"])
    @pytest.mark.parametrize(
        "kwargs, shown",
        [
            ({}, []),
            ({"detailed": True}, ["X_0", "C*X_1-X_0"]),
            ({"detailed": True, "model_scope": "pareto"}, ["X_0", "C*X_1-X_0"]),
            ({"detailed": True, "model_scope": "best"}, ["C*X_1-X_0"]),
            ({"detailed": True, "model_scope": "top"}, ["C*X_1-X_0", "X_0"]),
            ({"detailed": True, "model_scope": "all"}, ["C*X_1-X_0", "X_0+X_1", "X_0"]),
        ],
        ids=["default-not-detailed", "default-scope-pareto", "pareto", "best", "top", "all"],
    )
    def test_model_scope_selects_models(self, capsys, kwargs, shown, number):
        """detailed prints the Pareto / best / top-k / all models. (clause)"""
        # Errors: X_0 sqrt(88/4) = 4.69, X_0+X_1 sqrt(205/4) = 7.16, C*X_1-X_0 about 0.
        _three_model_evaluator().get_results(top_k=2).print_results(number, **kwargs)
        assert [line.split()[0] for line in _model_lines(capsys.readouterr().out)] == shown

    @pytest.mark.parametrize("full_first", [False, True], ids=["compact-only", "full-then-compact"])
    def test_model_scope_all_on_compact_raises_before_printing(self, capsys, full_first):
        """ "all" on a compact result: ValueError, nothing printed. (clause)"""
        compact = _three_model_evaluator().get_results(top_k=2, keep_all_models=False)
        results = (_three_model_evaluator().get_results(top_k=2) + compact) if full_first else compact
        with pytest.raises(ValueError, match="model_scope"):
            results.print_results(detailed=True, model_scope="all")
        assert capsys.readouterr().out == ""

    def test_model_scope_all_skips_check_for_unprinted_compact(self, capsys):
        """Only the results to print are checked for "all". (clause)"""
        results = _three_model_evaluator().get_results(top_k=2)
        results += _three_model_evaluator().get_results(top_k=2, keep_all_models=False)
        results.print_results(experiment_number=0, detailed=True, model_scope="all")
        assert len(_model_lines(capsys.readouterr().out)) == 3

    def test_unknown_model_scope_raises(self):
        """A model_scope other than best/top/pareto/all raises ValueError. (clause)"""
        with pytest.raises(ValueError, match="model_scope"):
            _single_result().print_results(detailed=True, model_scope="everything")

    @pytest.mark.parametrize(
        "augmentations, shown",
        [(None, ["a", "b"]), (["a"], ["a"]), ([], []), (["zzz"], [])],
        ids=["all", "one", "none", "unknown-name"],
    )
    @pytest.mark.parametrize("number", [None, 0], ids=["all-experiments", "selected"])
    def test_augmentations_shown_as_formatted(self, capsys, augmentations, shown, number):
        """Augmentation data printed as its augmenter formats it, filtered. (clause)"""
        results = _single_result(top_k=1)
        results.augment([_TaggedAugmenter("a"), _TaggedAugmenter("b")])
        results.print_results(number, detailed=True, augmentations=augmentations)
        out = capsys.readouterr().out
        texts = [t for t in ("EVALTEXT-a", "EVALTEXT-b", "MODELTEXT-a", "MODELTEXT-b") if t in out]
        assert texts == [f"EVALTEXT-{n}" for n in shown] + [f"MODELTEXT-{n}" for n in shown]

    def test_empty_formatted_text_prints_nothing(self, capsys):
        """An augmenter formatting to "" leaves the output unchanged. (clause)"""
        results = _results_of(_plain_result(["X_0"]))
        results.print_results(detailed=True)
        plain = capsys.readouterr().out
        results.augment(_SilentAugmenter("quiet"))
        results.print_results(detailed=True)
        assert capsys.readouterr().out == plain

    @pytest.mark.parametrize(
        "aug_type",
        ["no_such_module.NoSuchAugmenter", 5, "builtins.dict"],
        ids=["unresolvable", "non-string", "not-an-augmenter"],
    )
    def test_unknown_augmenter_type_prints_generic(self, capsys, aug_type):
        """Data whose ``_type`` is no augmenter prints in the default format. (detail)"""
        results = _results_of(_plain_result(["X_0"]))
        results[0].add_augmentation("mystery", {"value": 424242}, aug_type)
        results[0].all_models[0].add_augmentation("mystery", {"value": 535353, "other": 7}, aug_type)
        results.print_results(detailed=True)
        out = capsys.readouterr().out
        assert "--- mystery ---" in out.splitlines()
        assert "  value: 424242" in out.splitlines()
        assert "    mystery: value=535353, other=7" in out.splitlines()
        assert "_type" not in out

    def test_detailed_model_line_shows_expression_error_params(self, capsys):
        """A model line shows its expression, error and parameters. (clause)"""
        model = ModelResult(["C", "*", "X_0"], 0.125, parameters=np.array([1.5]))
        _results_of(EvalResult(all_models=[model], history=RunHistory.from_calls([0]), approach_name="")).print_results(
            detailed=True
        )
        lines = capsys.readouterr().out.splitlines()
        assert ("Models:" in lines, "  C*X_0  (error=0.125, params=[1.5])" in lines) == (True, True)

    def test_detailed_print_shows_the_search_error_of_improved_models(self, capsys):
        """Only a model with an improved error shows the search's. (clause)"""
        models = [
            ModelResult(["C", "*", "X_0"], 0.5, refitted_error=0.125),
            ModelResult(["X_0"], 0.75),
            ModelResult(["C", "*", "X_1"], 0.25, refitted_error=0.25),  # BED: only the constants changed
        ]
        result = EvalResult(all_models=models, history=RunHistory.from_calls([0, 1, 2]), approach_name="")
        _results_of(result).print_results(detailed=True, model_scope="all")
        lines = _model_lines(capsys.readouterr().out)
        assert ["(search: 0.5)" in line for line in lines] == [True, False, False]
        assert ["search" in line for line in lines] == [True, False, False]

    def test_detailed_print_without_models(self, capsys):
        """No models: no Models section, empty best expression, nan error. (detail)"""
        # Decided: keep this text for a run that evaluated nothing.
        Evaluator(_X, _y, seed=0).get_results().print_results(detailed=True)
        lines = capsys.readouterr().out.splitlines()
        assert ("Best expression: " in lines, "Error: nan" in lines, "Models:" in lines) == (True, True, False)


class TestResultsAugment:
    @pytest.mark.parametrize(
        "number, augmented",
        [(None, [True, True]), (0, [True, False]), (-1, [False, True])],
        ids=["all", "first", "last"],
    )
    def test_augments_all_or_selected(self, number, augmented):
        """None augments all; an index only that result. (clause)"""
        results = _results_of(_plain_result(["X_0"]), _plain_result(["X_1"]))
        results.augment(_TestAugmenter("t"), experiment_number=number)  # a single augmenter, no list
        expected = {"value": 42, "_type": _TestAugmenter._type}
        assert [r.augmentations.get("t") == expected for r in results] == augmented

    def test_augmenters_applied_in_order(self):
        """A list of augmenters is applied in order. (clause)"""
        results = _results_of(_plain_result(["X_0"]))
        results.augment([_TestAugmenter("first"), _OrderRecorder("second")])
        assert results[0].augmentations["second"]["saw_first"] is True

    @pytest.mark.parametrize(
        "number, keys",
        [(None, [["bad", "good"], ["bad", "good"]]), (0, [["bad", "good"], []])],
        ids=["all", "selected"],
    )
    def test_raising_augmenter_is_skipped_with_warning(self, number, keys):
        """A raising augmenter warns; others run; its partial data stays. (clause)"""
        results = _results_of(_plain_result(["X_0"]), _plain_result(["X_1"]))
        with pytest.warns(UserWarning):
            results.augment([_PartlyFailingAugmenter("bad"), _TestAugmenter("good")], experiment_number=number)
        assert [sorted(r.augmentations) for r in results] == keys
        assert results[0].augmentations["bad"]["partial"] is True

    def test_augment_warning_points_at_the_caller_and_names_the_index(self):
        """The skip warning names the user's call site and the index. (implied)"""
        results = _results_of(_plain_result(["X_0"]), _plain_result(["X_1"]))
        with pytest.warns(UserWarning) as caught:
            results.augment(_FailingAugmenter("bad"), experiment_number=1)
        warning = caught.pop(UserWarning)  # not a ResourceWarning of another test
        assert (warning.filename, bool(re.search(r"\b1\b", str(warning.message)))) == (__file__, True)


@contextlib.contextmanager
def _file_size_limit(limit):
    # A disk that fills up: writes past ``limit`` bytes raise OSError (EFBIG).
    old_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    old_handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, old_limit[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, old_limit)
        signal.signal(signal.SIGXFSZ, old_handler)


def _unsaveable(result):
    result.add_augmentation("broken", {"value": object()}, "test")


def _too_big(result):
    result.add_augmentation("big", {"value": "x" * 100_000}, "test")  # past the 20 kB limit below


def _rich_results(tmp_path):
    """A full result with metadata and augmentation, a compact one with skips, one from a checkpoint."""
    se = _three_model_evaluator(metadata={"dataset_name": "d", "k": 1})
    results = se.get_results(top_k=2)
    results.augment(_TestAugmenter("t"))
    se.count_skip("rejected")
    results += se.get_results(top_k=2, keep_all_models=False)
    _run(tmp_path / "run.sqlite", 3, _CALLS).close()
    results += Results.from_checkpoint(tmp_path / "run.sqlite", "A", 2)
    return results


def _dicts(results):
    return [r.to_dict() for r in results]


class TestResultsSaveLoad:
    @pytest.mark.parametrize(
        "path_type, target, written",
        [
            (str, "a/b/results_x.json", "a/b/results_x.json"),
            (str, "existing", "existing/results.json"),
            (str, "new/sub", "new/sub/results.json"),
            (pathlib.Path, "new/sub", "new/sub/results.json"),
        ],
        ids=["json-in-new-dirs", "existing-dir", "new-extensionless-dir", "pathlike-dir"],
    )
    def test_save_load_round_trip(self, tmp_path, path_type, target, written):
        """Loading gives back what was saved; save changes nothing. (clause)"""
        (tmp_path / "existing").mkdir()
        results = _rich_results(tmp_path)
        before = _dicts(results)
        results.save(path_type(tmp_path / target))
        assert (tmp_path / written).is_file()
        assert _dicts(results) == before
        assert _dicts(Results.load(path_type(tmp_path / target))) == before

    def test_saved_file_has_no_whitespace(self, tmp_path):
        """The file has no line breaks or indentation, which would make it several times larger. (clause)"""
        _results_of(_plain_result(["X_0"])).save(tmp_path / "r.json")
        text = (tmp_path / "r.json").read_text()
        assert text == json.dumps(json.loads(text), separators=(",", ":"))

    @pytest.mark.parametrize(
        "previous, spoil, error",
        [(True, _unsaveable, TypeError), (True, _too_big, OSError), (False, _too_big, OSError)],
        ids=["unsaveable-data", "disk-full", "disk-full-no-previous-file"],
    )
    def test_failed_save_keeps_previous_file(self, tmp_path, previous, spoil, error):
        """A failed save leaves the old file whole and no temp file. (clause)"""
        path = tmp_path / "results.json"
        se = Evaluator(_X, _y, seed=0)
        se.evaluate_expr(["X_0"])
        if previous:
            se.get_results().save(str(path))
        before = path.read_bytes() if previous else None
        bad = se.get_results()
        spoil(bad[0])
        with _file_size_limit(20_000), pytest.raises(error):
            bad.save(str(path))
        assert (path.read_bytes() if path.exists() else None) == before  # written whole or not at all
        assert sorted(p.name for p in tmp_path.iterdir()) == (["results.json"] if previous else [])  # no temp file

    @pytest.mark.parametrize("relative", [False, True], ids=["other-directory", "bare-file-name"])
    def test_save_writes_its_temporary_file_next_to_the_target(self, tmp_path, monkeypatch, relative):
        """The temp file is next to the target; read-only cwd/tmp is fine. (clause)"""
        locked, out = tmp_path / "locked", tmp_path / "out"
        locked.mkdir()
        out.mkdir()
        locked.chmod(0o500)
        monkeypatch.setattr(tempfile, "tempdir", str(locked))
        monkeypatch.chdir(out if relative else locked)
        se = Evaluator(_X, _y, seed=0)
        se.evaluate_expr(["X_0"])
        try:
            se.get_results().save("results.json" if relative else str(out / "results.json"))
        finally:
            locked.chmod(0o700)
        assert sorted(os.listdir(out)) == ["results.json"]
        assert Results.load(str(out / "results.json"))[0].trace() == [0]

    def test_empty_results_round_trip(self, tmp_path):
        """Empty Results saves and loads back as empty. (boundary)"""
        Results().save(str(tmp_path / "r.json"))
        assert len(Results.load(str(tmp_path / "r.json"))) == 0

    @pytest.mark.parametrize(
        "target, error, match",
        [("r.txt", ValueError, "extension"), ("a_file/r.json", OSError, None)],
        ids=["txt-extension", "parent-is-a-file"],
    )
    def test_save_errors(self, tmp_path, target, error, match):
        """Wrong extension: ValueError; uncreatable directory: OSError. (clause)"""
        (tmp_path / "a_file").write_text("x")
        with pytest.raises(error, match=match):
            _single_result().save(str(tmp_path / target))

    @pytest.mark.parametrize(
        "target, error, match",
        [
            ("missing.json", FileNotFoundError, None),
            ("r.txt", ValueError, "extension"),
            ("versioned.json", ValueError, "format_version.*999"),
            pytest.param(
                "missing_dir",
                FileNotFoundError,
                None,
                id="missing-extensionless-dir",
            ),
        ],
        ids=["missing-json", "txt-extension", "unsupported-version", "missing-extensionless-dir"],
    )
    def test_load_errors(self, tmp_path, target, error, match):
        """Missing file: FileNotFoundError; bad extension/version: ValueError. (clause)"""
        (tmp_path / "r.txt").write_text("{}")
        _single_result().save(str(tmp_path / "versioned.json"))
        saved = json.loads((tmp_path / "versioned.json").read_text())
        (tmp_path / "versioned.json").write_text(json.dumps({**saved, "format_version": 999}))
        with pytest.raises(error, match=match):
            Results.load(str(tmp_path / target))

    @pytest.mark.parametrize(
        "content",
        [{"format_version": 1, "type": "Dataset", "results": []}, [{"format_version": 1}]],
        ids=["other-type", "list-top-level"],
    )
    def test_load_rejects_json_that_is_not_results(self, tmp_path, content):
        """A JSON that is not a saved Results: ValueError. (detail)"""
        # Decided: load checks "type": "Results" and a dict top level.
        (tmp_path / "r.json").write_text(json.dumps(content))
        with pytest.raises(ValueError, match="Results"):
            Results.load(str(tmp_path / "r.json"))

    def test_missing_version_and_type_load_as_results(self, tmp_path):
        """A file without ``format_version`` or ``type`` loads. (detail)"""
        # Decided: such files load as format 1 Results (files from older versions).
        results = _single_result()
        results.save(str(tmp_path / "r.json"))
        saved = json.loads((tmp_path / "r.json").read_text())
        del saved["format_version"], saved["type"]
        (tmp_path / "r.json").write_text(json.dumps(saved))
        assert _dicts(Results.load(str(tmp_path / "r.json"))) == _dicts(results)

    def test_saved_file_has_a_normal_files_mode(self, tmp_path):
        """Saved file gets the umask's mode, not 0600. (regression)"""
        umask = os.umask(0o022)
        try:
            _single_result().save(str(tmp_path / "out.json"))
            with open(tmp_path / "plain", "w"):
                pass
        finally:
            os.umask(umask)
        assert os.stat(tmp_path / "out.json").st_mode == os.stat(tmp_path / "plain").st_mode


# ── from_checkpoint ───────────────────────────────────────────────────────────

_CALLS = [["X_0"], ["C", "*", "X_1"], ["X_0"], ["C", "*", "X_1", "-", "X_0"]]


def _run(checkpoint, budget, calls, **kwargs):
    se = Evaluator(
        _X,
        _y,
        seed=0,
        success_threshold=-1,
        budget=None if budget < 0 else budget,
        checkpoint=checkpoint,
        metadata={"dataset_name": "d", "k": 1},
        **kwargs,
    )
    se.count_skip("evaluated")  # saved with each commit, like the models
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the call after the budget is used up
        for expr in calls:
            se.evaluate_expr(expr)
    return se


class TestFromCheckpoint:
    @pytest.mark.parametrize(
        "budget, finish, stop_reason",
        [
            (3, lambda se: (se.get_results(), se.close()), "budget:proposed"),
            (3, lambda se: None, "budget:proposed"),  # writer still open; the stop committed
            (-1, lambda se: se.get_results(), "interrupted"),  # results taken during the run do not finish it
            # Regression (dev-check): close committed without saving skips and wall_time.
            (-1, lambda se: se.close(), "interrupted"),  # no reason saved
        ],
        ids=["stopped-closed", "stopped-open", "results-mid-run", "unstopped-closed"],
    )
    def test_from_checkpoint_equals_get_results(self, tmp_path, budget, finish, stop_reason):
        """A checkpoint gives the result get_results gives, plus stop reason. (clause)"""
        path = tmp_path / "run.sqlite"
        finish(_run(path, budget, _CALLS))
        twin = result_dict(_run(None, budget, _CALLS).get_results("A", 2)[0])
        results = Results.from_checkpoint(path, "A", 2)
        assert len(results) == 1
        saved = result_dict(results[0])
        assert saved == {**twin, "stop_reason": stop_reason, "checkpoint": saved["checkpoint"]}
        assert saved["checkpoint"]["path"] == str(path)

    def test_from_checkpoint_compact_equals_get_results(self, tmp_path):
        """keep_all_models=False gives get_results' compact result. (clause)"""
        path = tmp_path / "run.sqlite"
        _run(path, 3, _CALLS).close()
        twin = result_dict(_run(None, 3, _CALLS).get_results("A", 2, keep_all_models=False)[0])
        saved = result_dict(Results.from_checkpoint(path, "A", 2, keep_all_models=False)[0])
        assert saved["summary"] is not None
        assert saved == {**twin, "checkpoint": saved["checkpoint"]}

    def test_from_checkpoint_defaults_wall_time_and_limits_as_get_results(self, tmp_path):
        """Default arguments, wall time and limits are as get_results'. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _run(path, 3, _CALLS)  # writer open: get_results commits its wall time
        live = se.get_results()[0]
        restored = Results.from_checkpoint(path)[0].to_dict()
        assert (live.wall_time is not None, live.limits != []) == (True, True)
        assert restored == {**live.to_dict(), "checkpoint": restored["checkpoint"]}
        assert restored["top_k"] == 100

    @pytest.mark.parametrize("keep_all_models", [True, False], ids=["full", "compact"])
    def test_from_checkpoint_gives_the_search_values(self, tmp_path, keep_all_models):
        """A checkpoint gives the search's errors and constants. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _reevaluated([(["C", "*", "X_0"], 3.9)], checkpoint=path)
        live = se.get_results(top_k=2, keep_all_models=keep_all_models)[0]
        se.close()
        restored = Results.from_checkpoint(path, top_k=2, keep_all_models=keep_all_models)[0]
        assert (live.best_expr, live.success) == ("C*X_0", True)
        assert (restored.best_expr, restored.success) == ("C*X_1", False)
        assert restored.min_error == pytest.approx(2 * _R)
        best = restored.top_models(1)[0]
        assert (list(best.parameters), best.refitted_error, best.refitted_parameters) == ([1.0], None, None)

    def test_from_checkpoint_uses_last_session_settings(self, tmp_path):
        """Settings such as metadata come from the last session. (clause)"""
        path = tmp_path / "run.sqlite"
        first = Evaluator(_X, _y, seed=0, success_threshold=-1, metadata={"k": 1}, checkpoint=path)
        first.evaluate_expr(["X_0"])
        first.close()
        second = Evaluator(_X, _y, seed=0, success_threshold=-1, metadata={"k": 2}, checkpoint=path, resume=True)
        second.evaluate_expr(["X_1"])
        second.close()
        result = Results.from_checkpoint(path)[0]
        assert result.metadata == {"k": 2}

    def test_from_checkpoint_sees_committed_calls_without_blocking_writer(self, tmp_path):
        """It reads committed calls and does not block the writer. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _run(path, -1, _CALLS[:3])
        se.get_results()  # commits
        se.evaluate_expr(["X_1"])
        se.evaluate_expr(["X_0"])  # both pending
        se.count_skip("x")
        committed = Results.from_checkpoint(path)[0]
        assert (committed.trace(), committed.skips) == ([0, 1, 0], {"evaluated": 1})
        se.get_results()  # the writer still commits
        committed = Results.from_checkpoint(path)[0]
        assert (committed.trace(), committed.skips) == ([0, 1, 0, 2, 0], {"evaluated": 1, "x": 1})

    def test_from_checkpoint_sets_absolute_reference(self, tmp_path, monkeypatch):
        """The checkpoint reference is the file's absolute path. (clause)"""
        monkeypatch.chdir(tmp_path)
        _run("run.sqlite", 3, _CALLS).close()
        reference = Results.from_checkpoint("run.sqlite")[0].checkpoint
        assert set(reference) == {"path", "fingerprint"}
        assert reference["path"] == str(tmp_path / "run.sqlite")

    def test_from_checkpoint_before_any_commit(self, tmp_path):
        """Nothing committed: no skips, no wall time, empty trace. (boundary)"""
        path = tmp_path / "run.sqlite"
        _run(path, -1, [])  # counts one skip, not committed
        result = Results.from_checkpoint(path)[0]
        assert (result.skips, result.wall_time, result.trace()) == ({}, None, [])

    def test_from_checkpoint_restores_symbol_library(self, tmp_path):
        """The run's symbol library is restored from the checkpoint. (clause)"""
        path = tmp_path / "run.sqlite"
        library = SymbolLibrary.from_symbol_list(["+", "-", "*", "C"], 2)  # not the default library
        se = Evaluator(_X, _y, symbol_library=library, seed=0, success_threshold=-1, checkpoint=path)
        se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
        se.close()
        result = Results.from_checkpoint(path)[0]
        assert result.symbol_library.to_dict() == library.to_dict()
        assert result.best_expression.symbol_library is result.symbol_library

    def test_from_checkpoint_keeps_not_deterministic(self, tmp_path):
        """A run with a non-deterministic ranking stays marked. (clause)"""
        path = tmp_path / "run.sqlite"
        _run(path, -1, _CALLS, settings=_NON_DETERMINISTIC).close()
        assert Results.from_checkpoint(path)[0].deterministic is False

    @pytest.mark.parametrize("seed", [7, 0, None], ids=["seed", "zero", "none"])
    def test_seed_is_recorded(self, tmp_path, seed):
        """The run's seed is in its results, its saved results and those of its checkpoint. (clause)"""
        se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]), seed=seed, checkpoint=tmp_path / "r.sqlite")
        se.evaluate_expr(["X_0"])
        results = se.get_results()
        se.close()
        results.save(tmp_path / "r.json")
        loaded = [Results.load(tmp_path / "r.json"), Results.from_checkpoint(tmp_path / "r.sqlite")]
        assert [r[0].seed for r in (results, *loaded)] == [seed, seed, seed]

    def test_from_checkpoint_without_saved_library(self, tmp_path):
        """Entries missing from a checkpoint get their defaults. (boundary)"""
        path = tmp_path / "run.sqlite"
        _run(path, -1, _CALLS, settings=_NON_DETERMINISTIC).close()  # False if the flag were still read
        with sqlite3.connect(path) as con:  # remove the library and flags from the header
            (header,) = con.execute("SELECT value FROM header WHERE key = 'results'").fetchone()
            header = json.loads(header)
            del header["symbol_library"], header["deterministic"], header["targets_accessed"], header["single_pass"]
            con.execute("UPDATE header SET value = ? WHERE key = 'results'", (json.dumps(header),))
        con.close()
        result = Results.from_checkpoint(path)[0]
        assert result.symbol_library is None
        assert result.deterministic is True
        assert (result.targets_accessed, result.single_pass) == (None, None)
        assert result.best_expr == "C*X_1-X_0"

    @pytest.mark.parametrize(
        "make_file, kwargs, error, match",
        [
            (None, {}, FileNotFoundError, None),
            (lambda path: path.write_text("keep"), {}, ValueError, "checkpoint"),
            (None, {"keep_all_models": False, "top_k": 0}, ValueError, "top_k"),  # checked before the file
        ],
        ids=["missing", "not-a-checkpoint", "compact-top-k-0"],
    )
    def test_from_checkpoint_errors(self, tmp_path, make_file, kwargs, error, match):
        """Missing/invalid file and top_k=0 on a compact result raise. (clause)"""
        path = tmp_path / "run.sqlite"
        if make_file is not None:
            make_file(path)
        with pytest.raises(error, match=match):
            Results.from_checkpoint(path, **kwargs)


# ── EvalResult.open_checkpoint ────────────────────────────────────────────────


def _compact_from_checkpoint(path, budget=3):
    _run(path, budget, _CALLS).close()
    return Results.from_checkpoint(path, "A", 1, keep_all_models=False)[0]


def _no_reference(tmp_path):
    return _run(None, 3, _CALLS).get_results()[0], {}


def _deleted(tmp_path):
    result = _compact_from_checkpoint(tmp_path / "run.sqlite")
    os.remove(tmp_path / "run.sqlite")
    return result, {}


def _other_run(tmp_path):
    _run(tmp_path / "other.sqlite", 7, _CALLS).close()  # another budget
    return _compact_from_checkpoint(tmp_path / "run.sqlite"), {"path": tmp_path / "other.sqlite"}


def _not_a_checkpoint(tmp_path):
    (tmp_path / "text.sqlite").write_text("keep")
    return _compact_from_checkpoint(tmp_path / "run.sqlite"), {"path": tmp_path / "text.sqlite"}


def _extra_fingerprint_part(tmp_path):
    # A part only one of the two fingerprints has is a difference too.
    result = _compact_from_checkpoint(tmp_path / "run.sqlite")
    result.checkpoint["fingerprint"]["extra"] = "x"
    return result, {}


class TestOpenCheckpoint:
    def test_open_checkpoint_reads_all_models(self, tmp_path):
        """The store is read-only and holds the full run's models. (clause)"""
        result = _compact_from_checkpoint(tmp_path / "run.sqlite")
        full = _run(None, 3, _CALLS).get_results()[0]
        store = result.open_checkpoint()
        try:
            assert (list(store.models), store.trace()) == (full.all_models, full.trace())
            incumbents = result.summary.incumbents
            assert [store.models[i] for _, i, _ in incumbents] == [m for _, _, m in incumbents]
            with pytest.raises(sqlite3.OperationalError):
                store.add_call(0)
        finally:
            store.close()

    def test_open_checkpoint_path_override(self, tmp_path):
        """A path argument overrides the file; the reference is kept. (clause)"""
        result = _compact_from_checkpoint(tmp_path / "run.sqlite")
        os.replace(tmp_path / "run.sqlite", tmp_path / "moved.sqlite")
        store = result.open_checkpoint(tmp_path / "moved.sqlite")
        try:
            assert store.trace() == _run(None, 3, _CALLS).get_results()[0].trace()
        finally:
            store.close()
        assert result.checkpoint["path"] == str(tmp_path / "run.sqlite")

    @pytest.mark.parametrize(
        "make, error, match",
        [
            (_no_reference, ValueError, "checkpoint"),
            (_deleted, FileNotFoundError, "run.sqlite"),
            (_other_run, ValueError, r"budget\. If the run was extended"),
            (_not_a_checkpoint, ValueError, "checkpoint"),
            (_extra_fingerprint_part, ValueError, "extra"),
        ],
        ids=["no-reference", "missing-file", "other-run", "not-a-checkpoint", "extra-part"],
    )
    def test_open_checkpoint_errors(self, tmp_path, make, error, match):
        """No reference, missing file, other run, not a checkpoint raise. (clause)"""
        result, kwargs = make(tmp_path)
        with pytest.raises(error, match=match):
            result.open_checkpoint(**kwargs)

    @pytest.mark.parametrize(
        "parts, hint",
        [
            (["budget"], True),
            (["success_threshold"], True),
            (["budget", "success_threshold"], True),
            (["seed"], False),
            (["budget", "seed"], False),
        ],
        ids=["budget", "threshold", "both-limits", "seed", "budget-and-seed"],
    )
    def test_open_checkpoint_hints_at_an_extension_only_when_limits_differ(self, tmp_path, parts, hint):
        """The extension hint appears only if just the limits differ. (detail)"""
        # Decided (types review): hint when every differing part is budget or success_threshold.
        result = _compact_from_checkpoint(tmp_path / "run.sqlite")
        result.checkpoint["fingerprint"].update(dict.fromkeys(parts, "changed"))
        with pytest.raises(ValueError, match=f"these parameters differ: {', '.join(parts)}\\.") as error:
            result.open_checkpoint()
        assert ("If the run was extended, use the extended run's results." in str(error.value)) is hint

    def test_open_checkpoint_closes_the_store_when_the_header_is_unreadable(self, tmp_path, monkeypatch):
        """An unreadable header does not leave the store open. (regression)"""
        result = _compact_from_checkpoint(tmp_path / "run.sqlite")
        with sqlite3.connect(tmp_path / "run.sqlite") as con:
            con.execute("UPDATE header SET value = '{' WHERE key = 'fingerprint'")
        con.close()
        closed = []
        close = ModelStore.close
        monkeypatch.setattr(ModelStore, "close", lambda store: (closed.append(store), close(store)))
        with pytest.raises(json.JSONDecodeError):
            result.open_checkpoint()
        assert len(closed) == 1
