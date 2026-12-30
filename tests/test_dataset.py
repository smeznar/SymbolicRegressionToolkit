"""Tests for SRToolkit.dataset.dataset (from the docstrings; map in tests/maps)."""

import json
import os
import re
import shutil
import signal
import sqlite3
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import ANY

import numpy as np
import pytest
from scipy import stats
from strategies import (
    EventLog,
    FitsAt1,
    FitsAt1p9,
    FitsAt2,
    ScriptedApproach,
    SignalAfter,
    SteppedApproach,
    fit_with,
    refit_with,
    result_dict,
)

from SRToolkit import share
from SRToolkit.approaches.approach import Approach, Candidate
from SRToolkit.dataset import data_cache
from SRToolkit.dataset.background_knowledge import BackgroundKnowledge, VariableInfo
from SRToolkit.dataset.data_source import NoisySource, SampleSource
from SRToolkit.dataset.data_split import DataSplit
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.evaluation import model_store
from SRToolkit.evaluation.callbacks import Callback, CallbackDispatcher, EarlyStoppingCallback
from SRToolkit.evaluation.model_store import ModelStore
from SRToolkit.evaluation.ranking import RMSERanking
from SRToolkit.evaluation.results import Results
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_constraints import (
    MaxConstants,
    MaxTreeDepth,
    MaxTreeSize,
    NoNesting,
    RequiredVariables,
)
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.grammar.grammar import Grammar, Rule
from SRToolkit.utils.settings import Settings, SettingsSection
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import Budget

_X2 = np.random.default_rng(0).random((6, 2))
_Y2 = _X2[:, 0] + _X2[:, 1]
_X1 = np.array([[1.0], [2.0], [3.0]])
_GT = ["X_0", "+", "X_1"]
_GOLDEN = Path(__file__).parent / "data" / "v3_cache"
_OVERWRITE = r"data_cache\.remove"  # the overwrite error names the file and how to replace it
_WIDE = [(5, 10), (5, 10)]


@pytest.fixture(autouse=True)
def _own_data_cache(monkeypatch, tmp_path_factory):
    """A fresh data cache per test, so datasets of the same name never meet."""
    root = tmp_path_factory.mktemp("cache")
    monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: root)


def _lib2():
    return SymbolLibrary.default_symbols(2)


def _samplers():
    return [UniformSampling(0, 1), UniformSampling(2, 3)]


def _ds(**kwargs):
    """Dataset y = X_0 + X_1 on six rows of two variables."""
    args = dict(y=_Y2, ground_truth=_GT)
    args.update(kwargs)
    return Dataset(_X2, _lib2(), **args)


def _sampled(**kwargs):
    """Dataset y = X_0 + X_1 with samplers X_0 ~ U(0, 1), X_1 ~ U(2, 3)."""
    return _ds(samplers=_samplers(), **kwargs)


def _lib_pm():
    """Library with only + and * on two variables."""
    return SymbolLibrary.from_symbol_list(["+", "*"], num_variables=2)


def _multiset(constraints):
    return Counter(json.dumps(c.to_dict(), sort_keys=True) for c in constraints)


def _grammar():
    return Grammar(Rule.from_line("E -> E '+' F [0.4] | F [0.6]") + Rule.from_line("F -> 'X_0' [1.0]"))


def _files(root):
    return sorted(p.name for p in Path(root).rglob("*") if p.is_file())


def _journal_mode(path):
    with sqlite3.connect(path) as con:
        return con.execute("PRAGMA journal_mode").fetchone()[0]


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return fn(*args, **kwargs)


class _Recorder(Approach):
    """Logs adapt / save / load / search, the seeds and what adapt got; evaluates X_0 once.

    ``interrupt_in`` ("adapt" or "search") sends SIGINT to the process there.
    """

    def __init__(self, scope="never", interrupt_in=None):
        super().__init__("recorder")
        self._scope = scope
        self.interrupt_in = interrupt_in
        self.events, self.seeds, self.evaluator_seeds, self.adapt_args, self.adapt_seeds = [], [], [], [], []

    @property
    def adaptation_scope(self):
        return self._scope

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        self.events.append("adapt")
        self.adapt_args.append((X, background_knowledge, tuple(required_constraints)))
        self.adapt_seeds.append(seed)
        if self.interrupt_in == "adapt":
            os.kill(os.getpid(), signal.SIGINT)

    def search(self, evaluator, seed=None):
        self.events.append("search")
        self.seeds.append(seed)
        self.evaluator_seeds.append(evaluator.seed)
        if self.interrupt_in == "search":
            os.kill(os.getpid(), signal.SIGINT)
        evaluator.evaluate_expr(["X_0"])

    def save_adapted_state(self, path):
        self.events.append("save")
        Path(path).write_text("state")

    def load_adapted_state(self, path):
        self.events.append("load " + Path(path).read_text())


class _NoStateIO(Approach):
    """Implements adapt but not save_adapted_state / load_adapted_state."""

    def __init__(self):
        super().__init__("no-io")
        self.adapted = 0

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        self.adapted += 1

    def search(self, evaluator, seed=None):
        pass


class _Experiments(Callback):
    """Records experiment events, (event, result) of ends and evaluation experiment ids; may log to ``log``."""

    def __init__(self, log=None):
        self.starts = self.ends = 0
        self.started, self.ended = [], []
        self.ids = set()
        self.log = log

    def on_expr_evaluated(self, event):
        self.ids.add(event.experiment_id)

    def on_experiment_start(self, event):
        self.starts += 1
        self.started.append(event)
        if self.log is not None:
            self.log.append("start")

    def on_experiment_end(self, event, results):
        self.ends += 1
        self.ended.append((event, results))
        if self.log is not None:
            self.log.append("end")


class _Counter(Callback):
    """Counts evaluation events."""

    def __init__(self):
        self.count = 0

    def on_expr_evaluated(self, event):
        self.count += 1


class _Unsaveable(Callback):
    def to_dict(self):
        return {**super().to_dict(), "limit": {1}}


class _NeedsTruth(RMSERanking):
    """A custom ranking that requires a ground truth."""

    needs_ground_truth = True


class _FailingStepped(SteppedApproach):
    """A SteppedApproach whose ask raises once the search state reaches ``fail_at`` asks."""

    def __init__(self, fail_at, **kwargs):
        super().__init__(**kwargs)
        self.fail_at = fail_at

    def ask(self, evaluator, state):
        if state["asks"] == self.fail_at:
            raise RuntimeError("boom")
        return super().ask(evaluator, state)


class _Skipper(SteppedApproach):
    """Evaluates X_0 in the first ask, then only proposes skipped candidates."""

    def ask(self, evaluator, state):
        state["asks"] += 1
        return [["X_0"]] if state["asks"] == 1 else [Candidate(["X_0"], skip="dup")]


class _LoggingStepped(SteppedApproach):
    """A one-per-step SteppedApproach logging adapt / save / load to ``log``."""

    def __init__(self, scope, log):
        super().__init__(batch=1)
        self._scope, self.log = scope, log
        self.adapt_args, self.adapt_seeds = [], []

    @property
    def adaptation_scope(self):
        return self._scope

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        self.log.append("adapt")
        self.adapt_args.append((X, background_knowledge, tuple(required_constraints)))
        self.adapt_seeds.append(seed)

    def save_adapted_state(self, path):
        self.log.append("save")
        Path(path).write_text("state")

    def load_adapted_state(self, path):
        self.log.append("load")


@dataclass(frozen=True, eq=False)
class _MySection(SettingsSection):
    name = "my_ranking"
    alpha: float = 0.5


def _ck(scale=2.0, seed=None, settings=None, **kwargs):
    """y = scale * X_0 on three rows, named "ds" (checkpoint layout ds/<approach>/exp_<seed>).

    Without ``settings`` the (slow) refit after each run is off.
    """
    settings = Settings(refit={"enabled": False}) if settings is None else settings
    return Dataset(
        _X1, SymbolLibrary.default_symbols(1), y=scale * _X1[:, 0], dataset_name="ds", seed=seed, settings=settings,
        **kwargs,
    )  # fmt: skip


def _lim(budget, success_threshold=-1.0, scale=2.0, settings=None):
    return _ck(scale=scale, budget=budget, success_threshold=success_threshold, settings=settings)


def _first_run(tmp_path, approach, dataset, **kwargs):
    """One kept experiment seeded 10; returns (Results, checkpoint path)."""
    results = _quiet(
        dataset.evaluate_approach,
        approach,
        1,
        initial_seed=10,
        verbose=False,
        checkpoint_dir=tmp_path,
        keep_checkpoint=True,
        **kwargs,
    )
    return results, tmp_path / "ds" / approach.name / "exp_10.sqlite"


def _straight(dataset, approach):
    return _quiet(dataset.evaluate_approach, approach, 1, initial_seed=10, verbose=False)[0]


def _run_dict(result):
    return {**result_dict(result), "checkpoint": None}


_TX1, _TY1 = np.array([[4.0], [5.0]]), np.array([8.0, 11.0])  # y = 2*X_0 off by [0, 1]
_TX2, _TY2 = np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([3.0, 7.0])  # y = X_0 + X_1


class _Evaluates(Approach):
    """Evaluates the given expressions in order and records each search's seed."""

    def __init__(self, *exprs):
        super().__init__("evaluates")
        self.exprs = exprs
        self.seeds = []

    def search(self, evaluator, seed=None):
        self.seeds.append(seed)
        for expr in self.exprs:
            evaluator.evaluate_expr(expr)


class _SeesBest(Callback):
    """Counts evaluations and records what the result says about its best model at on_experiment_end."""

    def __init__(self):
        self.count, self.seen = 0, []

    def on_expr_evaluated(self, event):
        self.count += 1

    def on_experiment_end(self, event, results):
        best = results.top_models(1)[0]
        self.seen.append((results.success, results.best_expr, results.min_error, list(best.best_parameters),
                          results.augmentations["test_rmse"]["best_value"]))  # fmt: skip


class _InterruptedFit(FitsAt2):
    """Ctrl-C as soon as the estimator is set up."""

    def prepare(self):
        raise KeyboardInterrupt


class _FailingFit(FitsAt2):
    """Cannot be set up, like an estimator without its GPU."""

    def prepare(self):
        raise RuntimeError("no GPU")


class _NonDeterministicFit(FitsAt2):
    deterministic = False


_CX, _XC, _C = ["C", "*", "X_0"], ["X_0", "+", "C"], ["C"]
_NO_CLASS = [{"settings": Settings(estimation={"estimator_class": "no_such_module.Fit"})}]


def _second_step(path):
    """Settings with two refit steps, the second with the estimator at ``path``."""
    second = {"settings": Settings(estimation={"estimator_class": path})}
    return Settings(refit={"steps": [{"settings": fit_with(FitsAt2)}, second]})


def _models(result):
    """The kept models by expression, e.g. ``"C*X_0"``."""
    return {"".join(m.expr): m for m in result.all_models}


def _constants(result):
    """The constants of the kept models by expression, refitted if they were."""
    return {expr: None if m.best_parameters is None else list(m.best_parameters) for expr, m in _models(result).items()}


def _run_once(ds, *exprs, **kwargs):
    """The result of one run, seeded 0, that evaluates ``exprs``."""
    return ds.evaluate_approach(_Evaluates(*exprs), 1, initial_seed=0, verbose=False, **kwargs)[0]


def _t1(**kwargs):
    """y = 2*X_0 on three rows with the test split (_TX1, _TY1)."""
    return _ck(test_X=_TX1, test_y=_TY1, **kwargs)


def _bed(**kwargs):
    """BED dataset y = X_0 + X_1 with test inputs _TX2 only (no test y)."""
    return _ds(ranking_function="bed", test_X=_TX2, seed=0, **kwargs)


def _holdout_entry(ds, expr, **kwargs):
    """Search-evaluate *expr* on *ds*, then score it with ds.holdout_metric(**kwargs)."""
    se = ds.create_evaluator()
    se.evaluate_expr(expr)
    results = se.get_results()
    augmenter = ds.holdout_metric(**kwargs)
    results.augment(augmenter)
    return results[0], augmenter.name


def _v3_config():
    return json.loads((_GOLDEN / "config_v3.json").read_text())


def _plain_file(path):
    other = path.with_name("notes.sqlite")
    other.write_text("not a checkpoint")
    return other


# --------------------------------------------------------------------------------------------- #
# Dataset: constructor, attributes, read-only views
# --------------------------------------------------------------------------------------------- #
class TestDatasetInit:
    @pytest.mark.parametrize("with_test", [True, False], ids=["with-test", "without-test"])
    def test_data_accessors(self, with_test):
        """X, y and the test split are as given; no data_source. (clause)"""
        test = dict(test_X=_X2[:2] + 1, test_y=_Y2[:2] + 2) if with_test else {}
        ds = _ds(**test)
        np.testing.assert_array_equal(ds.X, _X2)
        np.testing.assert_array_equal(ds.y, _Y2)
        assert ds.data_source is None
        if with_test:
            np.testing.assert_array_equal(ds.test_X, _X2[:2] + 1)
            np.testing.assert_array_equal(ds.test_y, _Y2[:2] + 2)
            np.testing.assert_array_equal(ds.test.X, _X2[:2] + 1)
        else:
            assert (ds.test, ds.test_X, ds.test_y) == (None, None, None)

    def test_default_arguments(self):
        """Defaults: ranking "rmse", name "unnamed", no budget, no resampling. (clause)"""
        ds = Dataset(_X1, SymbolLibrary.default_symbols(1))
        assert (ds.ranking_function, ds.dataset_name, ds.budget, ds.ranking_resample) == (
            "rmse", "unnamed", Budget(), False,
        )  # fmt: skip

    def test_budget_is_a_budget(self):
        """An int, a Budget or None, given or assigned, is checked and kept as a Budget. (clause)"""
        ds = _ck(budget=5)
        assert ds.budget == Budget(proposed=5)
        for value, expected in [
            (np.int64(7), Budget(proposed=7)),
            (Budget(time=60), Budget(time=60)),
            (None, Budget()),
        ]:
            ds.budget = value
            assert ds.budget == expected
        with pytest.raises(ValueError, match="proposed"):
            ds.budget = 0
        assert ds.budget == Budget()

    def test_max_evaluations_points_to_budget(self):
        """The attribute of 2.0 raises instead of being ignored. (clause)"""
        ds = _ck(budget=5)
        with pytest.raises(AttributeError, match="budget"):
            ds.max_evaluations = 2000
        with pytest.raises(AttributeError, match="budget"):
            _ = ds.max_evaluations

    def test_contains_constants(self):
        """contains_constants follows the library's free-constant symbol. (clause)"""
        with_c = Dataset(_X1, SymbolLibrary.default_symbols(1))
        without_c = Dataset(_X1, SymbolLibrary.from_symbol_list(["+", "*"], num_variables=1, const_symbol=None))
        assert (with_c.contains_constants, without_c.contains_constants) == (True, False)

    @pytest.mark.parametrize("as_mapping", [False, True], ids=["list", "mapping"])
    def test_flat_arguments_build_background_knowledge(self, as_mapping):
        """Flat arguments form background_knowledge; shortcuts are its fields. (clause)"""
        samplers = {"X_1": UniformSampling(2, 3), "X_0": UniformSampling(0, 1)} if as_mapping else _samplers()
        common = dict(
            constant_bounds=(-2, 2),
            reference_grammar=_grammar(),
            description="Toy",
            variables={"X_1": VariableInfo("v")},
            target=VariableInfo("F"),
            default_constant=Constant(prior=UniformSampling(-1, 1), bounds=(-2, 2)),
        )
        ds = _ds(samplers=samplers, advisory_constraints=[MaxTreeDepth(4)], **common)
        bk = BackgroundKnowledge(_lib2(), samplers=_samplers(), constraints=[MaxTreeDepth(4)], **common)
        assert ds.background_knowledge.to_dict() == bk.to_dict()
        assert ds.symbol_library is ds.background_knowledge.symbol_library
        assert ds.samplers is ds.background_knowledge.samplers
        assert [s.to_dict() for s in ds.samplers] == [s.to_dict() for s in _samplers()]
        assert (ds.constant_bounds, ds.default_constant) == (bk.constant_bounds, bk.default_constant)

    @pytest.mark.parametrize(
        "bounds, expected",
        [(None, (-5.0, 5.0)), ((0, 2), (0.0, 2.0))],
        ids=["none", "bounds-given"],
    )
    def test_constant_defaults(self, bounds, expected):
        """constant_bounds None is (-5, 5); default_constant uniform_default(bounds). (clause)"""
        ds = _ds(constant_bounds=bounds)
        assert ds.constant_bounds == expected
        assert ds.default_constant == uniform_default(expected)

    @pytest.mark.parametrize(
        "name",
        [
            "background_knowledge",
            "symbol_library",
            "samplers",
            "constant_bounds",
            "default_constant",
            "required_constraints",
            "ground_truth_constants",
            "original_equation",
        ],
    )
    def test_views_are_read_only(self, name):
        """The views marked read-only cannot be assigned. (clause)"""
        ds = _sampled()
        with pytest.raises(AttributeError):
            setattr(ds, name, None)

    @pytest.mark.parametrize(
        "ground_truth, expected",
        [
            (
                Expression(
                    ["C_1", "*", "X_0", "+", "C_0", "*", "X_1"],
                    _lib2(),
                    [Constant("C_1", value=1.0), Constant("C_0", value=2.0)],
                ),
                ("C_0", "C_1"),
            ),
            (["X_0", "+", "X_1"], None),
            (Expression(_GT, _lib2(), []), None),
            (
                Expression(
                    ["C_10", "*", "X_0", "+", "C_2"], _lib2(), [Constant("C_10", value=1.0), Constant("C_2", value=2.0)]
                ),
                ("C_2", "C_10"),
            ),
        ],
        ids=["specs", "no-specs", "empty-specs", "label-index"],
    )
    def test_ground_truth_constants_sorted_or_none(self, ground_truth, expected):
        """ground_truth is an Expression in the library; specs sorted by label. (clause)"""
        ds = _ds(ground_truth=ground_truth)
        assert ds.ground_truth.symbol_library is ds.symbol_library
        assert list(ds.ground_truth.tokens) == list(getattr(ground_truth, "tokens", ground_truth))
        labels = None if ds.ground_truth_constants is None else tuple(c.label for c in ds.ground_truth_constants)
        assert labels == expected

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, [MaxConstants(8)]),
            ({"max_constants": 3}, [MaxConstants(3)]),
            ({"max_constants": -1}, []),
            ({"max_constants": 0}, [MaxConstants(0)]),
            ({"max_expr_length": 10}, [MaxConstants(8), MaxTreeSize(10)]),
            ({"max_expr_length": -1}, [MaxConstants(8)]),
            ({"required_constraints": [MaxConstants(5)]}, [MaxConstants(5)]),
            ({"max_constants": 5, "required_constraints": [MaxConstants(5)]}, [MaxConstants(5)]),
            ({"max_expr_length": -3, "required_constraints": [MaxTreeSize(4)]}, [MaxConstants(8), MaxTreeSize(4)]),
            ({"required_constraints": [NoNesting("sin")]}, [NoNesting("sin"), MaxConstants(8)]),
        ],
        ids=[
            "default",
            "mc-3",
            "mc-neg",
            "mc-zero",
            "mt-10",
            "mt-neg",
            "listed-mc",
            "listed-mc-equal",
            "listed-mt-neg",
            "user-plus-limits",
        ],
    )
    def test_limits_in_required_constraints(self, kwargs, expected):
        """Limits are added unless listed; negative adds nothing (order free). (clause)"""
        ds = _ds(**kwargs)
        assert isinstance(ds.required_constraints, tuple)
        assert _multiset(ds.required_constraints) == _multiset(expected)

    def test_required_constraints_input_unchanged(self):
        """A constraint passed in is not modified or stored itself. (implied)"""
        given = NoNesting("sin")
        ds = _ds(required_constraints=[given])
        assert given.symbol_library is None
        assert all(c is not given for c in ds.required_constraints)

    def test_test_x_without_test_y(self):
        """test_X alone gives a split saved with X only; test_y is computed like y, None without a truth. (boundary)"""
        ds = _ds(test_X=_X2[:2] + 1, benchmark="b", version="1")
        np.testing.assert_array_equal(ds.test_X, _X2[:2] + 1)
        np.testing.assert_allclose(ds.test_y, ds.test_X[:, 0] + ds.test_X[:, 1])
        assert ds.to_dict()["test"]["arrays"] == ["X"]
        assert _ds(test_X=_X2, ground_truth=None).test_y is None

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"X": np.zeros((6, 3))}, r"\bX\b"),
            ({"budget": 0}, "proposed"),
            ({"max_constants": 3, "required_constraints": [MaxConstants(5)]}, "max_constants"),
            ({"max_expr_length": 3, "required_constraints": [MaxTreeSize(4)]}, "max_expr_length"),
            ({"settings": Settings(evaluator={"max_constants": 3})}, "max_constants"),
            ({"settings": Settings(evaluator={"max_expr_length": 3})}, "max_expr_length"),
            ({"ground_truth": np.array(_GT)}, "ground_truth"),
            ({"aux_data": {"a/b": {"X": np.zeros((2, 2))}}}, "aux"),
            ({"aux_data": {"": {"X": np.zeros((2, 2))}}}, "aux"),
            ({"aux_data": {".": {"X": np.zeros((2, 2))}}}, "aux"),
            ({"aux_data": {"..": {"X": np.zeros((2, 2))}}}, "aux"),
            ({"aux_data": {"a\x1fb": {"X": np.zeros((2, 2))}}}, "aux"),
            ({"ground_truth": Expression(["C_0", "*", "X_0"], _lib2(), [Constant("C_0", value=10.0)])}, "C_0"),
            ({"required_constraints": [RequiredVariables("X_9")]}, "X_9"),
            ({"test_y": _Y2[:2]}, "test_y"),
            ({"X": _X2[:, 0]}, r"X must be 2-D"),
            ({"y": _Y2[:4]}, r"y has 4 rows but X has 6"),
            ({"y": _Y2[:, None]}, r"y must be 1-D"),
            ({"test_X": np.zeros((3, 3))}, r"test_X has 3 columns"),
            ({"test_X": np.zeros((3, 2)), "test_y": np.zeros(2)}, r"test_y has 2 rows but test_X has 3"),
        ],
        ids=[
            "x-columns",
            "zero-budget",
            "mc-clash",
            "mt-clash",
            "settings-max-constants",
            "settings-max-expr-length",
            "ndarray-ground-truth",
            "aux-key",
            "aux-key-empty",
            "aux-key-dot",
            "aux-key-dotdot",
            "aux-key-control-char",
            "spec-outside-bounds",
            "misfit-required",
            "test-y-without-test-x",
            "x-1d",
            "y-rows",
            "y-column-vector",
            "test-x-columns",
            "test-y-rows",
        ],
    )
    def test_init_invalid_value_raises(self, kwargs, match):
        """Invalid values raise ValueError naming the argument. (clause)"""
        args = dict(kwargs)
        X = args.pop("X", _X2)
        y = args.pop("y", _Y2)
        with pytest.raises(ValueError, match=match):
            Dataset(X, _lib2(), y=y, **args)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"required_constraints": ["MaxTreeSize"]}, "required_constraints"),
            ({"settings": {"evaluator": {}}}, "settings"),
            ({"ranking_resample": "yes"}, "ranking_resample"),
            ({"ground_truth": 5}, "ground_truth"),
            ({"budget": True}, "proposed"),
            ({"budget": 2.5}, "proposed"),
        ],
        ids=["constraint-item", "settings", "ranking-resample", "ground-truth-int", "budget-bool", "budget-float"],
    )
    def test_init_wrong_type_raises(self, kwargs, match):
        """Wrong types raise TypeError naming the argument. (implied)"""
        with pytest.raises(TypeError, match=match):
            Dataset(_X2, _lib2(), y=_Y2, **kwargs)

    def test_unparsable_ground_truth_raises(self):
        """A ground truth that does not parse raises ExpressionParseError. (clause)"""
        with pytest.raises(ExpressionParseError, match="ground_truth"):
            _ds(ground_truth=["X_0", "+"])

    def test_ground_truth_rebuilt_in_dataset_library(self):
        """An Expression in another library is rebuilt from its tokens. (detail)"""
        lib = SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)
        ds = Dataset(_X2, lib, y=_Y2, ground_truth=Expression(_GT, _lib2()))
        assert list(ds.ground_truth.tokens) == _GT
        assert ds.ground_truth.symbol_library is ds.symbol_library

    @pytest.mark.parametrize("as_split", [False, True], ids=["dict", "data-split"])
    def test_aux_data_becomes_data_splits(self, as_split):
        """aux_data entries (keys may hold spaces) become DataSplits. (clause)"""
        arrays = {"X": np.ones((2, 2)), "z": np.arange(2.0)}
        ds = _ds(aux_data={"my extra": DataSplit(arrays=arrays) if as_split else arrays})
        split = ds.aux_data["my extra"]
        assert isinstance(split, DataSplit)
        np.testing.assert_array_equal(split.arrays["X"], arrays["X"])
        np.testing.assert_array_equal(split.arrays["z"], arrays["z"])


# --------------------------------------------------------------------------------------------- #
# X / y setters
# --------------------------------------------------------------------------------------------- #
class TestSetters:
    @pytest.mark.parametrize(
        "name, value",
        [("X", np.full((6, 2), 7.0)), ("y", np.full(6, 7.0)), ("y", None)],
        ids=["X", "y", "y-none"],
    )
    def test_setters_replace_data(self, name, value):
        """Assigning X or y replaces it; y = None drops the target. (clause)"""
        ds = _ds(ground_truth=None)  # with one, a missing y is computed
        setattr(ds, name, value)
        if value is None:
            assert ds.y is None
        else:
            np.testing.assert_array_equal(getattr(ds, name), value)

    @pytest.mark.parametrize("name, value", [("X", np.zeros((5, 2))), ("y", np.zeros(5))], ids=["X", "y"])
    def test_setters_clear_data_source(self, name, value):
        """Assigning X or y sets data_source to None. (clause)"""
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0)
        setattr(ds, name, value)
        assert ds.data_source is None

    def test_missing_y_is_computed_but_not_saved(self):
        """A missing y is computed from the ground truth, never saved. (clause)"""
        ds = _ds(y=None, benchmark="b", version="1", settings=refit_with(FitsAt2), ground_truth=["2", "*", "X_0"])
        np.testing.assert_array_equal(ds.y, 2 * _X2[:, 0])
        assert _constants(_run_once(ds, _CX)) == {"C*X_0": [2.0]}
        ds.X = _X2 + 1
        np.testing.assert_array_equal(ds.y, 2 * _X2[:, 0] + 2)
        ds.to_dict()
        with np.load(data_cache.dataset_path("b", "1", "unnamed")) as saved:
            assert saved.files == ["X"]
        np.testing.assert_array_equal(Dataset.from_dict(ds.to_dict()).y, ds.y)

    def test_missing_y_of_unfixed_constant_raises(self):
        """y cannot be computed if a constant has no fixed value. (clause)"""
        ds = _ds(y=None, ground_truth=["C", "*", "X_0"])
        with pytest.raises(ValueError, match="without a fixed value"):
            ds.y

    def test_setters_assign_new_data_one_array_at_a_time(self):
        """X of a new length, then a matching y, can be assigned. (clause)"""
        ds = _ds()
        ds.X = np.zeros((4, 2))
        ds.y = np.zeros(4)
        assert ds.X.shape == (4, 2) and ds.y.shape == (4,)

    @pytest.mark.parametrize(
        "name, value, match",
        [
            ("X", np.zeros(6), r"X must be 2-D"),
            ("X", np.zeros((6, 3)), r"X has 3 columns"),
            ("y", np.zeros((6, 1)), r"y must be 1-D"),
        ],
        ids=["X-1d", "X-columns", "y-column-vector"],
    )
    def test_setters_reject_wrong_shape(self, name, value, match):
        """A setter rejects an array of the wrong shape, keeping the old. (regression)"""
        ds = _ds()
        old = getattr(ds, name)
        with pytest.raises(ValueError, match=match):
            setattr(ds, name, value)
        assert getattr(ds, name) is old


# --------------------------------------------------------------------------------------------- #
# original_equation
# --------------------------------------------------------------------------------------------- #
class TestOriginalEquation:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({"original_equation": "z = x + y", "ground_truth": _GT}, "z = x + y"),
            (
                {
                    "ground_truth": ["sin", "(", "X_0", ")", "+", "X_1"],
                    "variables": {"X_1": VariableInfo("v")},
                    "target": VariableInfo("s"),
                },
                "s = sin(X_0)+v",
            ),
            ({"ground_truth": _GT}, "y = X_0+X_1"),
            ({"ground_truth": None}, None),
            ({"original_equation": "", "ground_truth": _GT}, ""),
        ],
        ids=["given", "derived", "no-target", "neither", "empty-given"],
    )
    def test_original_equation_resolution(self, kwargs, expected):
        """Given value, else '<target> = ' + tokens with names, else None. (clause)"""
        assert _ds(**kwargs).original_equation == expected

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({"ground_truth": ["X_0"], "variables": {"X_0": VariableInfo("")}}, "y = X_0"),
            ({"ground_truth": ["u-", "X_0"]}, "y = -X_0"),
            ({"ground_truth": ["X_0"], "variables": {"X_0": VariableInfo("y")}}, "y_1 = y"),
            (
                {"ground_truth": _GT, "variables": {"X_0": VariableInfo("y"), "X_1": VariableInfo("y_1")}},
                "y_2 = y+y_1",
            ),
            ({"ground_truth": ["X_0"], "target": VariableInfo("")}, "y = X_0"),
            (
                {"ground_truth": _GT, "variables": {"X_0": VariableInfo("X_1"), "X_1": VariableInfo("X_0")}},
                "y = X_1+X_0",
            ),
            ({"ground_truth": ["(", "X_0", ")", "*", "X_1"]}, "y = (X_0)*X_1"),
        ],
        ids=[
            "empty-var",
            "unary-minus",
            "y-taken",
            "y-and-y1-taken",
            "empty-target",
            "swapped-names",
            "token-list-verbatim",
        ],
    )
    def test_original_equation_fallbacks(self, kwargs, expected):
        """Empty names keep tokens; u- is '-'; left side avoids variable names. (detail)"""
        assert _ds(**kwargs).original_equation == expected


# --------------------------------------------------------------------------------------------- #
# evaluate_approach
# --------------------------------------------------------------------------------------------- #
class TestEvaluateApproach:
    @pytest.mark.parametrize(
        "dataset_seed, initial_seed, expected",
        [(7, None, [7, 8, 9]), (7, 100, [100, 101, 102]), (None, None, [None, None, None])],
        ids=["dataset-seed", "initial-seed", "unseeded"],
    )
    def test_experiments_seeded_from_base(self, dataset_seed, initial_seed, expected):
        """Experiment i gets seed + i; initial_seed wins; unseeded if none. (clause)"""
        approach = _Recorder()
        _ck(seed=dataset_seed).evaluate_approach(approach, 3, initial_seed=initial_seed, verbose=False)
        assert approach.seeds == expected
        assert approach.evaluator_seeds == expected

    def test_appends_one_result_per_experiment(self):
        """Results are appended in place, one per experiment, top_k models each. (clause)"""
        ds = _ck()
        results = ds.evaluate_approach(ScriptedApproach(), 1, top_k=2, verbose=False)
        returned = ds.evaluate_approach(ScriptedApproach(), 2, top_k=2, results=results, verbose=False)
        assert returned is results
        assert [len(r.top_models()) for r in results] == [2, 2, 2]  # 5 distinct models per run

    @pytest.mark.parametrize(
        "scope, with_path, expected",
        [
            ("never", False, ["search"] * 3),
            ("once", False, ["adapt"] + ["search"] * 3),
            ("experiment", False, ["adapt", "search"] * 3),
            ("experiment", True, ["adapt", "search"] * 3),
        ],
        ids=["never", "once", "experiment", "experiment-with-path"],
    )
    def test_adapts_per_scope(self, tmp_path, scope, with_path, expected):
        """'once' adapts before the first experiment, 'experiment' before each. (clause)"""
        ds, approach = _ck(), _Recorder(scope)
        path = str(tmp_path / "state") if with_path else None
        ds.evaluate_approach(approach, 3, verbose=False, adaptation_path=path)
        assert approach.events == expected
        assert not (tmp_path / "state").exists()  # adaptation_path is for scope "once" only
        task = (ds.X, ds.background_knowledge, ds.required_constraints)
        assert approach.adapt_args == [task] * expected.count("adapt")

    @pytest.mark.parametrize("scope, expected", [("once", [3]), ("experiment", [3, 4, 5])])
    def test_adapts_with_the_experiment_seed(self, scope, expected):
        """'once' adapts with the first seed, 'experiment' with each one's. (clause)"""
        approach = _Recorder(scope)
        _ck().evaluate_approach(approach, 3, initial_seed=3, verbose=False)
        assert approach.adapt_seeds == expected

    def test_resumed_call_adapts_with_first_seed(self, tmp_path):
        """'once' uses the first seed, even if that experiment is only read. (clause)"""
        run = dict(initial_seed=3, verbose=False, checkpoint_dir=tmp_path, keep_checkpoint=True)
        _ck().evaluate_approach(_Recorder("once"), 1, **run)
        approach = _Recorder("once")
        _ck().evaluate_approach(approach, 3, resume=True, **run)
        assert (approach.adapt_seeds, approach.seeds) == ([3], [4, 5])

    def test_once_adapts_through_path(self, tmp_path):
        """With adaptation_path, 'once' adapts and saves, then later loads. (clause)"""
        path = str(tmp_path / "state")
        first, second = _Recorder("once"), _Recorder("once")
        _ck().evaluate_approach(first, 2, verbose=False, adaptation_path=path)
        _ck().evaluate_approach(second, 2, verbose=False, adaptation_path=path)
        assert first.events == ["adapt", "save", "search", "search"]
        assert second.events == ["load state", "search", "search"]

    @pytest.mark.parametrize(
        "use_dir, keep, names",
        [(True, False, []), (True, True, ["exp_0.sqlite", "exp_1.sqlite", "exp_2.sqlite"]), (False, True, [])],
        ids=["deleted", "kept", "no-dir"],
    )
    def test_checkpoints_after_success(self, tmp_path, use_dir, keep, names):
        """Finished checkpoints are deleted, or compacted and kept. (clause)"""
        EventLog.references.clear()
        results = _ck().evaluate_approach(
            ScriptedApproach(), 3, initial_seed=0, verbose=False, checkpoint_dir=tmp_path if use_dir else None,
            keep_checkpoint=keep, callbacks=EventLog(),
        )  # fmt: skip
        root = tmp_path / "ds" / "scripted"
        expected = [str(root / n) for n in names] if names else [None] * 3
        assert _files(tmp_path) == names  # no -wal / -shm left
        assert [r.checkpoint and r.checkpoint["path"] for r in results] == expected
        assert [r and r["path"] for r in EventLog.references] == expected

    def test_interrupt_keeps_checkpoints(self, tmp_path):
        """Ctrl-C stops the run as 'interrupted', keeps files, warns. (clause)"""
        EventLog.references.clear()
        approach = ScriptedApproach(kill_seed=1)
        with pytest.warns(UserWarning):
            results = _ck().evaluate_approach(
                approach, 3, initial_seed=0, verbose=False, checkpoint_dir=tmp_path, callbacks=EventLog()
            )
        root = tmp_path / "ds" / "scripted"
        path = str(root / "exp_1.sqlite")
        assert approach.seeds == [0, 1]
        assert (len(results), results[1].stop_reason) == (2, "interrupted")
        assert _files(tmp_path) == ["exp_0.sqlite", "exp_1.sqlite"]
        assert (results[1].checkpoint["path"], EventLog.references[-1]["path"]) == (path, path)
        assert results[0].checkpoint["path"] == str(root / "exp_0.sqlite")  # kept, so referred to

    def test_resume_equals_uninterrupted_run(self, tmp_path):
        """Resuming an interrupted call gives the uninterrupted results. (clause)"""
        ds = _ck()
        run = dict(initial_seed=0, verbose=False)
        _quiet(ds.evaluate_approach, SteppedApproach(stop_after_asks=3), 3, checkpoint_dir=tmp_path,
               callbacks=SignalAfter(3, seed=1), **run)  # fmt: skip
        resumed = _quiet(ds.evaluate_approach, SteppedApproach(stop_after_asks=3), 3, checkpoint_dir=tmp_path,
                         resume=True, **run)  # fmt: skip
        straight = ds.evaluate_approach(SteppedApproach(stop_after_asks=3), 3, **run)
        assert [result_dict(r) for r in resumed] == [result_dict(r) for r in straight]

    def test_resume_without_steps_restarts(self, tmp_path):
        """Without the step interface an interrupted run restarts, warning. (clause)"""
        ds = _ck()
        run = dict(initial_seed=0, verbose=False)
        _quiet(ds.evaluate_approach, ScriptedApproach(), 3, checkpoint_dir=tmp_path,
               callbacks=SignalAfter(2, seed=1), **run)  # fmt: skip
        with pytest.warns(UserWarning):
            resumed = ds.evaluate_approach(ScriptedApproach(), 3, checkpoint_dir=tmp_path, resume=True, **run)
        straight = ds.evaluate_approach(ScriptedApproach(), 3, **run)
        assert [result_dict(r) for r in resumed] == [result_dict(r) for r in straight]

    def test_search_exception_keeps_checkpoints(self, tmp_path):
        """A raising search propagates; checkpoints kept, committed, closed. (clause)"""
        with pytest.raises(RuntimeError, match="boom"):
            _ck().evaluate_approach(
                ScriptedApproach(raise_seed=1), 3, initial_seed=0, verbose=False, checkpoint_dir=tmp_path
            )
        assert _files(tmp_path) == ["exp_0.sqlite", "exp_1.sqlite"]  # no -wal: closed
        # three calls before the raise: X_0, X_0 + C, X_0 again (a cache hit of model 0)
        saved = Results.from_checkpoint(tmp_path / "ds" / "scripted" / "exp_1.sqlite")[0]
        assert saved.trace() == [0, 1, 0]

    @pytest.mark.parametrize("from_checkpoints", [False, True], ids=["fresh", "from-checkpoints"])
    def test_keep_all_models_false(self, tmp_path, from_checkpoints):
        """keep_all_models=False keeps the top_k models, also for read runs. (clause)"""
        ds = _ck()
        if from_checkpoints:  # experiment 0 finished, 1 interrupted
            _quiet(ds.evaluate_approach, ScriptedApproach(kill_seed=1), 2, initial_seed=0, verbose=False,
                   checkpoint_dir=tmp_path)  # fmt: skip
        compact = _quiet(
            ds.evaluate_approach, ScriptedApproach(), 2, initial_seed=0, verbose=False, top_k=1,
            keep_all_models=False, checkpoint_dir=tmp_path, resume=from_checkpoints,
        )  # fmt: skip
        full = ds.evaluate_approach(ScriptedApproach(), 2, initial_seed=0, verbose=False, top_k=1)
        assert [r.summary.top_models for r in compact] == [r.top_models(1) for r in full]

    def test_resume_reads_finished_without_running(self, tmp_path):
        """Finished checkpoints are read: no adapt, run, callbacks or check. (detail)"""
        run = dict(initial_seed=0, verbose=False, checkpoint_dir=tmp_path, keep_checkpoint=True)
        first = _ck().evaluate_approach(_Recorder("experiment"), 2, **run)
        approach, events = _Recorder("experiment"), _Experiments()
        again = _ck(budget=3).evaluate_approach(approach, 2, resume=True, callbacks=events, **run)
        assert (approach.events, events.starts, events.ends) == ([], 0, 0)
        assert [result_dict(r) for r in again] == [result_dict(r) for r in first]
        assert [r.extended for r in again] == [False, False]

    @pytest.mark.parametrize(
        "make, use_dir, seeds",
        [
            (lambda: _Recorder("experiment", interrupt_in="adapt"), True, []),
            (lambda: _Recorder(interrupt_in="search"), False, [0]),
        ],
        ids=["during-adapt", "no-checkpoint-dir"],
    )
    def test_uncaught_signals_propagate(self, tmp_path, make, use_dir, seeds):
        """Ctrl-C in adaptation or without checkpoint_dir propagates. (clause)"""
        approach = make()
        with pytest.raises(KeyboardInterrupt):
            _ck().evaluate_approach(approach, 2, initial_seed=0, verbose=False,
                                    checkpoint_dir=tmp_path if use_dir else None)  # fmt: skip
        assert approach.seeds == seeds

    @pytest.mark.parametrize("form", ["single", "list-of-one", "list", "dispatcher"])
    def test_callbacks_get_experiment_events(self, form):
        """Callbacks in any form get experiment start and end events. (clause)"""
        a, b = _Experiments(), _Experiments()
        callbacks = {"single": a, "list-of-one": [a], "list": [a, b], "dispatcher": CallbackDispatcher([a, b])}[form]
        _ck().evaluate_approach(_Recorder(), 3, verbose=False, callbacks=callbacks)
        assert (a.starts, a.ends) == (3, 3)
        assert (b.starts, b.ends) == ((0, 0) if form in ("single", "list-of-one") else (3, 3))

    @pytest.mark.parametrize(
        "budget, reason, calls",
        [(Budget(scored=2), "scored", ANY), (Budget(steps=2), "steps", 4), (Budget(time=1e-9), "time", 1)],
        ids=["scored", "steps", "time"],
    )
    def test_dataset_budget_stops_the_run(self, budget, reason, calls):
        """Every limit of the dataset's budget reaches the run. (clause)"""
        result = _lim(budget).evaluate_approach(SteppedApproach(batch=2), initial_seed=0, verbose=False)[0]
        assert (result.stop_reason, result.evaluation_calls) == (f"budget:{reason}", calls)

    def test_step_budget_needs_the_step_interface(self, tmp_path):
        """A budget on steps with an own search raises before anything is adapted or written. (clause)"""
        with pytest.raises(ValueError, match="step interface"):
            _ck(budget=Budget(steps=3), seed=0).evaluate_approach(ScriptedApproach(), checkpoint_dir=tmp_path)
        assert list(tmp_path.iterdir()) == []

    def test_finished_run_is_refitted_with_its_budget(self, tmp_path):
        """A finished run read from its checkpoint is refitted under its own budget. (regression)"""
        ds = _ck(budget=Budget(scored=2), seed=0, settings=refit_with(FitsAt2), success_threshold=-1.0)
        run = dict(checkpoint_dir=tmp_path, keep_checkpoint=True, verbose=False)
        first = ds.evaluate_approach(SteppedApproach(batch=1), **run)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # a refit that fails only warns
            again = ds.evaluate_approach(SteppedApproach(batch=1), resume=True, **run)
        assert result_dict(again[0]) == result_dict(first[0])

    @pytest.mark.parametrize("threshold", [None, 0.5], ids=["ranking-default", "given"])
    def test_experiment_events_describe_the_run(self, threshold):
        """Events: names, the evaluator's threshold, budget, seed, id. (clause)"""
        ds, events = _ck(seed=4, budget=7, success_threshold=threshold), _Experiments()
        results = ds.evaluate_approach(_Recorder(), 2, verbose=False, callbacks=events)
        used = ds.create_evaluator().success_threshold  # the threshold the evaluator applies
        assert [(e.dataset_name, e.approach_name, e.success_threshold, e.budget.proposed, e.seed)
                for e in events.started] == [("ds", "recorder", used, 7, 4), ("ds", "recorder", used, 7, 5)]  # fmt: skip
        assert events.ids == {"ds_recorder_4", "ds_recorder_5"}  # "<dataset>_<approach>_<seed>"
        assert events.ended == [(events.started[0], results[0]), (events.started[1], results[1])]

    def test_bed_without_threshold_event_has_evaluators(self):
        """A BED dataset without success_threshold runs; the start event has the evaluator's threshold. (regression)"""
        ds, events = _bed(), _Experiments()
        ds.evaluate_approach(_Evaluates(["C", "*", "X_0"]), 1, initial_seed=3, callbacks=events, verbose=False)
        [event] = events.started
        assert event.success_threshold == ds.create_evaluator(seed=3).success_threshold

    @pytest.mark.parametrize(
        "kwargs, count, lines",
        [({}, 1, 1), ({"num_experiments": 3}, 3, 3), ({"num_experiments": 3, "verbose": False}, 3, 0)],
        ids=["defaults", "three", "quiet"],
    )
    def test_verbose_prints_per_experiment(self, capsys, kwargs, count, lines):
        """By default one experiment runs; verbose prints a line each. (clause)"""
        results = _ck().evaluate_approach(_Recorder(), **kwargs)
        assert len(results) == count
        assert len(capsys.readouterr().out.splitlines()) == lines

    @pytest.mark.parametrize("kwargs, expected", [({}, 300.0), ({"snapshot_interval": None}, None)],
                             ids=["default", "none"])  # fmt: skip
    def test_snapshot_interval_reaches_evaluator(self, tmp_path, kwargs, expected):
        """snapshot_interval (default 300 s) is the evaluator's. (clause)"""
        approach = SteppedApproach(stop_after_asks=1)
        _ck().evaluate_approach(approach, 1, initial_seed=0, verbose=False, checkpoint_dir=tmp_path, **kwargs)
        assert approach.evaluator.snapshot_interval == expected

    def test_finished_runs_scored(self):
        """Each finished run is scored on the test split. (clause)"""
        # X_0 predicts [1, 3] for test y [3, 7]: residuals [2, 4], rmse = sqrt(10).
        earlier = _ds().evaluate_approach(_Recorder(), 1, verbose=False)
        results = _ds(test_X=_TX2, test_y=_TY2).evaluate_approach(_Recorder(), 2, verbose=False, results=earlier)
        scored = [results[1], results[2]]
        assert [r.augmentations["test_rmse"]["best_value"] for r in scored] == pytest.approx([np.sqrt(10)] * 2)
        assert [r.all_models[0].augmentations["test_rmse"]["value"] for r in scored] == pytest.approx([np.sqrt(10)] * 2)
        assert results[0].augmentations == {}  # earlier entries of results= are left alone

    @pytest.mark.parametrize(
        "make",
        [lambda: _ds(), lambda: _ds(test_X=_TX2, test_y=_TY2, settings=Settings(holdout={"enabled": False}))],
        ids=["no-test-split", "disabled"],
    )
    def test_not_scored_without_test_split_or_when_disabled(self, make):
        """No test split or enabled=False: no score and no warning. (clause)"""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results = make().evaluate_approach(_Recorder(), 1, verbose=False)
        assert results[0].augmentations == {}

    def test_interrupted_run_not_refitted_or_scored(self, tmp_path):
        """An interrupted run is neither refitted nor scored. (clause)"""
        ds = _t1(settings=refit_with(FitsAt2))
        result = _quiet(
            ds.evaluate_approach, ScriptedApproach(kill_seed=0), 1, initial_seed=0, verbose=False,
            checkpoint_dir=tmp_path,
        )[0]  # fmt: skip
        model = _models(result)["X_0+C"]  # 2 would fit better than 1
        assert result.stop_reason == "interrupted"
        assert (list(model.parameters), model.refitted_error) == ([1.0], None)
        assert result.augmentations == {}

    @pytest.mark.parametrize(
        "make, kwargs",
        [
            (lambda: _ds(test_X=_TX2, dataset_name="ds", ground_truth=None), {}),
            (
                lambda: _ds(test_X=_TX2, test_y=_TY2, dataset_name="ds", settings=Settings(holdout={"scope": "all"})),
                {"keep_all_models": False},
            ),
        ],
        ids=["no-test-y", "scope-all-without-kept-models"],
    )
    def test_unscorable_setup_warns_and_run_continues(self, make, kwargs):
        """Scoring that cannot be set up warns; the run stays unscored. (clause)"""
        with pytest.warns(UserWarning, match="'ds'.*not scored"):
            results = make().evaluate_approach(_Recorder(), 1, verbose=False, **kwargs)
        assert len(results) == 1
        assert results[0].augmentations == {}

    def test_automatic_score_reproduced_with_run_seed(self):
        """holdout_metric(seed=run seed) reproduces the automatic score. (clause)"""
        ds = _bed(ranking_resample=True)
        results = ds.evaluate_approach(_Evaluates(["C", "*", "X_0"]), 2, initial_seed=3, verbose=False)
        ds.holdout_metric(seed=4, name="same").write_results(results[1])
        ds.holdout_metric(seed=3, name="other").write_results(results[1])
        entries = results[1].augmentations
        assert entries["same"]["best_value"] == pytest.approx(entries["test_bed"]["best_value"])
        assert entries["other"]["best_value"] != pytest.approx(entries["test_bed"]["best_value"])

    # Refits: y = 2*X_0 on X_0 = 1, 2, 3; the search puts every C at 1, a refit step at 1.9 or 2.
    # Train RMSE at C = 1 / 1.9 / 2: C*X_0 2.160 / 0.216 / 0, X_0+C 1.291 / 0.823 / 0.816,
    # C 3.416 / 2.660 / 2.582. Test RMSE of C*X_0: sqrt(26) / sqrt(1.205) / sqrt(0.5).
    @pytest.mark.parametrize(
        "make_settings",
        [lambda: fit_with(FitsAt1), lambda: refit_with(FitsAt2)],
        ids=["default-steps", "given-step"],
    )
    def test_refit_finds_constants_the_search_missed(self, make_settings):
        """The refit updates the result before scoring and the end event. (clause)"""
        view = _SeesBest()
        result = _run_once(_t1(settings=make_settings()), ["X_0"], _CX, callbacks=view)
        [(success, best_expr, error, constants, test_rmse)] = view.seen
        assert (success, best_expr) == (True, "C*X_0")
        assert error == pytest.approx(0.0, abs=1e-7)
        assert constants == pytest.approx([2.0], abs=1e-6)
        assert test_rmse == pytest.approx(np.sqrt(0.5), abs=1e-6)
        model = _models(result)["C*X_0"]
        assert (model.error, list(model.parameters)) == (pytest.approx(np.sqrt(14 / 3)), [1.0])
        assert (result.calls_to_threshold(), result.evaluation_calls, view.count) == (None, 2, 2)
        assert result.deterministic

    @pytest.mark.parametrize("keep_all_models", [True, False], ids=["full", "compact"])
    def test_refit_steps_follow_the_new_order(self, keep_all_models):
        """Each step refits the best of the order the last one left. (clause)"""
        ds = _ck(settings=refit_with(FitsAt1p9, (FitsAt2, 1)))
        result = _run_once(ds, _CX, _XC, _C, top_k=2, keep_all_models=keep_all_models)
        # C is not in the top 2 but on the front, the other part of the default scope
        top = [("".join(m.expr), list(m.best_parameters)) for m in result.top_models()]
        front = [("".join(m.expr), list(m.best_parameters)) for m in result.pareto_front()]
        assert top == [("C*X_0", [2.0]), ("X_0+C", [1.9])]
        assert front == [("C", [1.9]), ("C*X_0", [2.0])]
        assert [m.best_error for m in result.top_models()] == pytest.approx([0.0, np.sqrt(2 / 3 + 0.01)], abs=1e-12)
        assert result.top_models(1)[0].error == pytest.approx(np.sqrt(14 / 3))  # not step 1's 0.216

    @pytest.mark.parametrize(
        "threshold, steps, expected",
        [
            (1.5, [FitsAt2], {"X_0+C": [2.0], "C*X_0": [1.0]}),
            (0.5, [FitsAt1p9, FitsAt2], {"X_0+C": [1.9], "C*X_0": [2.0]}),
        ],
        ids=["search-succeeded", "first-step-succeeded"],
    )
    def test_only_best_refitted_once_successful(self, threshold, steps, expected):
        """Once a run is successful only its best expression is refitted. (clause)"""
        result = _run_once(_ck(success_threshold=threshold, settings=refit_with(*steps)), _CX, _XC)
        assert result.success
        assert _constants(result) == expected

    def test_bed_refit_changes_only_constants(self):
        """With BED a refit gives constants; errors and order stay. (clause)"""
        bed = dict(ranking_function="bed", seed=0, success_threshold=1e-6)
        refitted = _run_once(_ds(settings=refit_with(FitsAt2), **bed), _CX, _GT)
        plain = _run_once(_ds(settings=Settings(refit={"enabled": False}), **bed), _CX, _GT)
        assert refitted.success and plain.success  # X_0+X_1 is the ground truth
        assert _constants(refitted)["C*X_0"] == [2.0]  # refitted although the run succeeded
        assert _constants(plain)["C*X_0"] is None
        assert [(m.expr, m.best_error) for m in refitted.top_models()] == [
            (m.expr, m.error) for m in plain.top_models()
        ]

    @pytest.mark.parametrize(
        "make, constants",
        [
            (lambda: _ds(ranking_function="bed", y=None, seed=0, settings=Settings(refit={"steps": _NO_CLASS})), None),
            (
                lambda: _ck(settings=fit_with(FitsAt1).replace(refit={"enabled": False, "steps": _NO_CLASS})),
                [1.0],
            ),
        ],
        ids=["no-y", "disabled"],
    )  # fmt: skip
    def test_not_refitted_without_y_or_when_disabled(self, make, constants):
        """No y or enabled=False: no refit, no warning, no import. (clause)"""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _run_once(make(), _CX)
        assert _constants(result) == {"C*X_0": constants}
        assert result.all_models[0].refitted_error is None

    def test_interrupted_refit_repeated_on_resume(self, tmp_path):
        """Ctrl-C in the refit propagates; resuming only refits. (clause)"""
        run = dict(initial_seed=0, verbose=False, checkpoint_dir=tmp_path)
        events, approach = _Experiments(), _Evaluates(_CX)
        with pytest.raises(KeyboardInterrupt):
            _t1(settings=refit_with(_InterruptedFit)).evaluate_approach(_Evaluates(_CX), 1, callbacks=events, **run)
        assert (events.starts, events.ends, _files(tmp_path)) == (1, 0, ["exp_0.sqlite"])
        [result] = _t1(settings=refit_with(FitsAt2)).evaluate_approach(approach, 1, resume=True, **run)
        assert approach.seeds == []
        assert (_constants(result), result.success) == ({"C*X_0": [2.0]}, True)
        assert result.augmentations["test_rmse"]["best_value"] == pytest.approx(np.sqrt(0.5))

    def test_finished_run_of_other_limits_is_refitted(self, tmp_path):
        """Other limits do not keep a finished run from its refit. (regression)"""
        run = dict(checkpoint_dir=tmp_path, keep_checkpoint=True)
        _run_once(_ck(settings=fit_with(FitsAt1).replace(refit={"enabled": False})), _CX, **run)
        ds = _ck(budget=50, success_threshold=1e-3, settings=refit_with(FitsAt2))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _run_once(ds, _CX, resume=True, **run)
        assert _constants(result) == {"C*X_0": [2.0]}

    def test_automatic_score_never_fits_on_the_test_split(self):
        """Without constants from the training data the score is nan. (regression)"""
        settings = Settings(holdout={"metric": "rmse", "scope": "all"}, refit={"enabled": False})
        ds = _ds(ranking_function="bed", seed=0, test_X=_TX2, test_y=_TY2, success_threshold=-1, settings=settings)
        fixed = Expression(["C_0", "*", "X_0"], _lib2(), [Constant("C_0", value=1.0, fixed=True)])
        with pytest.warns(UserWarning, match="constants"):
            result = _run_once(ds, _CX, ["X_0"], fixed)
        scores = [m.augmentations["test_rmse"]["value"] for m in result.all_models]
        # X_0 predicts [1, 3] for test y [3, 7]
        np.testing.assert_allclose(scores, [np.nan, np.sqrt(10), np.sqrt(10)])
        ds.holdout_metric(name="by_hand").write_results(result)  # fits C, as documented
        assert np.isfinite(result.all_models[0].augmentations["by_hand"]["value"])

    def test_failed_refit_warns_and_run_is_scored(self):
        """A failing step warns; earlier steps count, the run is scored. (clause)"""
        events = _Experiments()
        with pytest.warns(UserWarning, match="'ds'.*refit"):
            result = _run_once(_t1(settings=refit_with(FitsAt1p9, _FailingFit)), _CX, callbacks=events)
        assert (_constants(result), events.ends) == ({"C*X_0": [1.9]}, 1)
        assert result.augmentations["test_rmse"]["best_value"] == pytest.approx(np.sqrt(1.205))

    def test_refit_uses_the_datasets_library_and_specs(self):
        """Refits with another constant symbol and labelled specs. (clause)"""
        library = SymbolLibrary.default_symbols(1, const_symbol="K")
        ds = Dataset(_X1, library, y=2 * _X1[:, 0], settings=refit_with(FitsAt2))
        labelled = Expression(["K_0", "*", "X_0"], library, [Constant("K_0", bounds=(0, 5))])
        result = _run_once(ds, ["K", "+", "X_0"], labelled)
        assert _constants(result) == {"K+X_0": [2.0], "K_0*X_0": [2.0]}

    def test_non_deterministic_refit_marks_result(self):
        """A non-deterministic refit makes the result so too. (clause)"""
        result = _run_once(_ck(settings=refit_with(_NonDeterministicFit)), _CX)
        assert _constants(result) == {"C*X_0": [2.0]}
        assert result.deterministic is False

    @pytest.mark.parametrize(
        "prepare, kwargs, error, match",
        [
            (None, {"initial_seed": None}, ValueError, "seed"),
            (None, {"keep_all_models": False, "top_k": 0}, ValueError, "top_k"),
            ("kept", {}, FileExistsError, "exp_0"),
            ("interrupted", {"resume": True, "dataset": "other-y"}, ValueError, r"\by\b"),
        ],
        ids=["unseeded-dir", "top-k", "exists", "other-settings"],
    )
    def test_evaluate_approach_invalid_raises(self, tmp_path, prepare, kwargs, error, match):
        """The documented errors are raised before anything runs. (clause)"""
        if prepare == "kept":
            _quiet(_ck().evaluate_approach, SteppedApproach(stop_after_asks=3), 3, initial_seed=0, verbose=False,
                   checkpoint_dir=tmp_path, keep_checkpoint=True)  # fmt: skip
        if prepare == "interrupted":
            _quiet(_ck().evaluate_approach, SteppedApproach(stop_after_asks=3), 3, initial_seed=0, verbose=False,
                   checkpoint_dir=tmp_path, callbacks=SignalAfter(3, seed=1))  # fmt: skip
        args = {"initial_seed": 0, **kwargs}
        dataset = _ck(scale=3.0) if args.pop("dataset", None) else _ck()
        before = sorted(tmp_path.rglob("*"))
        with pytest.raises(error, match=match):
            dataset.evaluate_approach(SteppedApproach(stop_after_asks=3), 3, verbose=False, checkpoint_dir=tmp_path,
                                      **args)  # fmt: skip
        assert sorted(tmp_path.rglob("*")) == before  # no experiment started, no file left

    @pytest.mark.parametrize("n", [0, -1], ids=["zero", "negative"])
    def test_num_experiments_below_one_raises(self, n):
        """num_experiments < 1 raises ValueError naming it. (clause)"""
        with pytest.raises(ValueError, match="num_experiments"):
            _ck().evaluate_approach(_Recorder(), n, verbose=False)

    def test_finished_run_of_other_settings_not_refitted(self, tmp_path):
        """A finished run of other settings is only scored, warning. (detail)"""
        run = dict(checkpoint_dir=tmp_path, keep_checkpoint=True)
        _run_once(_t1(settings=fit_with(FitsAt1).replace(refit={"enabled": False})), _CX, **run)
        with pytest.warns(UserWarning, match="'ds'.*refit"):
            result = _run_once(_t1(settings=refit_with(FitsAt2, num_starts=5)), _CX, resume=True, **run)
        assert (_constants(result), result.all_models[0].refitted_error) == ({"C*X_0": [1.0]}, None)
        assert result.augmentations["test_rmse"]["best_value"] == pytest.approx(np.sqrt(26))

    def test_finished_run_of_other_ranking_raises(self, tmp_path):
        """A finished checkpoint of another ranking is not read as this dataset's. (regression)"""
        # Regression: a BED copy got the RMSE run's results, since a copy keeps the name.
        run = dict(checkpoint_dir=tmp_path, keep_checkpoint=True)
        ds = _sampled()
        _run_once(ds, _GT, **run)
        with pytest.raises(ValueError, match="another ranking"):
            _run_once(ds.replace(ranking_function="bed"), _GT, resume=True, **run)


# --------------------------------------------------------------------------------------------- #
# extend_run
# --------------------------------------------------------------------------------------------- #
class TestExtendRun:
    # Segment calls: with one candidate per step the last snapshot holds every call made (6, the
    # threshold 1.0 is first met by call 3 seeded 10, SignalAfter(3) stops after 3); batches of two
    # cut by a budget of 5 leave no snapshot with snapshot_interval=None, so 0 and a run from the seed.
    @pytest.mark.parametrize(
        "batch, first, first_kwargs, new, final, calls",
        [
            (1, (6, -1.0), None, {"budget": 12}, (12, -1.0), 6),
            (1, (Budget(scored=2), -1.0), None, {"budget": Budget(scored=3)}, (Budget(scored=3), -1.0), None),
            (2, (Budget(steps=2), -1.0), None, {"budget": Budget(steps=4)}, (Budget(steps=4), -1.0), 4),
            (1, (12, 1.0), None, {"success_threshold": 0.5}, (12, 0.5), 3),
            (1, (6, -1.0), lambda: {"callbacks": SignalAfter(3)}, {"budget": 10}, (10, -1.0), 3),
            (2, (5, -1.0), lambda: {"snapshot_interval": None}, {"budget": 10}, (10, -1.0), 0),
        ],
        ids=["budget", "scored", "steps", "threshold", "from-interrupted", "cut-without-snapshot"],
    )
    def test_extension_equals_straight_run(self, tmp_path, batch, first, first_kwargs, new, final, calls):
        """An extension equals a straight run with the new limits. (clause)"""
        kwargs = first_kwargs() if first_kwargs else {}
        original, path = _first_run(tmp_path, SteppedApproach(batch=batch), _lim(*first), **kwargs)
        before = result_dict(original[0])
        extended = _quiet(_lim(*first).extend_run, SteppedApproach(batch=batch), path, **new)
        assert len(extended) == 1
        assert _run_dict(extended[0]) == _run_dict(_straight(_lim(*final), SteppedApproach(batch=batch)))
        assert extended[0].limits[1:] == [
            {"calls": original[0].evaluation_calls if calls is None else calls,
             "budget": _lim(*final).budget.to_dict(), "success_threshold": final[1], "callbacks": [],
             "previous_stop_reason": original[0].stop_reason}
        ]  # fmt: skip
        assert extended[0].checkpoint["path"] == str(path)
        assert _journal_mode(path) == "delete" and _files(tmp_path) == ["exp_10.sqlite"]  # compacted
        assert result_dict(original[0]) == before

    @pytest.mark.parametrize(
        "approach, first, new, expected",
        [
            (lambda: SteppedApproach(batch=1), lambda: _lim(6), {}, (6, "budget:proposed", 1)),
            (lambda: SteppedApproach(batch=1), lambda: _lim(6, -1), {}, (6, "budget:proposed", 1)),
            (lambda: SteppedApproach(batch=1), lambda: _lim(6), {"budget": 6}, (6, "budget:proposed", 1)),
            (
                lambda: SteppedApproach(batch=1),
                lambda: _lim(6),
                {"budget": np.int64(10)},
                (10, "budget:proposed", 2),
            ),
            (lambda: SteppedApproach(batch=1), lambda: _lim(20, 100.0), {}, (1, "success_threshold", 1)),
            (
                lambda: _Skipper(batch=1),
                lambda: _lim(None, settings=Settings(evaluator={"max_consecutive_skips": 2})),
                {"budget": 10},
                (1, "max_consecutive_skips", 2),
            ),
            (
                lambda: SteppedApproach(batch=1),
                lambda: _lim(20, 100.0),
                {"success_threshold": -1.0, "budget": 8},
                (8, "budget:proposed", 2),
            ),
        ],
        ids=[
            "none-keeps",
            "int-threshold",
            "same-budget",
            "numpy-int",
            "threshold-met",
            "skips-stop",
            "negative-threshold",
        ],
    )
    def test_limits_after_extension(self, tmp_path, approach, first, new, expected):
        """None keeps limits; a run meeting them stops at once. (clause)"""
        dataset = first()
        _, path = _first_run(tmp_path, approach(), dataset)
        extended = _quiet(dataset.extend_run, approach(), path, **new)[0]
        # a plain resume (nothing changed) adds no limit segment; an int first threshold (-1) is
        # not seen as a change (regression: it was read back as float and a no-change extension raised)
        assert (extended.evaluation_calls, extended.stop_reason, len(extended.limits)) == expected

    def test_interrupted_extension_continues(self, tmp_path):
        """An interrupted extension continues with None limits. (clause)"""
        _, path = _first_run(tmp_path, SteppedApproach(batch=1), _lim(6))
        with pytest.warns(UserWarning):
            stopped = _lim(6).extend_run(SteppedApproach(batch=1), path, budget=10, callbacks=SignalAfter(1))
        assert stopped[0].stop_reason == "interrupted"
        extended = _quiet(_lim(6).extend_run, SteppedApproach(batch=1), path)[0]
        assert _run_dict(extended) == _run_dict(_straight(_lim(10), SteppedApproach(batch=1)))

    def test_failed_extension_continues(self, tmp_path):
        """After a failed extension, None limits continue it. (clause)"""
        _, path = _first_run(tmp_path, SteppedApproach(), _lim(6))
        with pytest.raises(RuntimeError, match="boom"):
            _lim(6).extend_run(_FailingStepped(5), path, budget=12, snapshot_interval=1e-9)
        # snapshot_interval 1e-9: a snapshot before every step, so 5 asks of two calls are saved
        store = ModelStore(path, "read")
        assert (store.snapshot.num_calls, len(store.get_header("limits"))) == (10, 2)
        store.close()
        extended = _lim(6).extend_run(SteppedApproach(), path)[0]
        assert _run_dict(extended) == _run_dict(_straight(_lim(12), SteppedApproach()))

    @pytest.mark.parametrize(
        "scope, adaptation_seed, expected",
        [("once", None, 10), ("once", 3, 3), ("experiment", 3, 10)],
        ids=["once", "once-given", "experiment"],
    )
    def test_extension_adapts_with_seed(self, tmp_path, scope, adaptation_seed, expected):
        """It adapts with the run's seed; adaptation_seed wins for "once". (clause)"""
        _first_run(tmp_path, _LoggingStepped(scope, []), _lim(6))
        approach = _LoggingStepped(scope, [])
        _quiet(_lim(6).extend_run, approach, tmp_path / "ds" / "stepped" / "exp_10.sqlite",
               budget=8, adaptation_seed=adaptation_seed)  # fmt: skip
        assert approach.adapt_seeds == [expected]

    @pytest.mark.parametrize(
        "scope, expected",
        [("never", ["start", "end"]), ("once", ["load", "start", "end"]), ("experiment", ["adapt", "start", "end"])],
    )
    def test_extension_adapts_and_reports_events(self, tmp_path, scope, expected):
        """The approach adapts first; callbacks get experiment events. (clause)"""
        state = str(tmp_path / "adapted")
        _first_run(tmp_path, _LoggingStepped(scope, []), _lim(6), adaptation_path=state)
        log, ds = [], _lim(6)
        approach, events = _LoggingStepped(scope, log), _Experiments(log)
        results = _quiet(ds.extend_run, approach, tmp_path / "ds" / "stepped" / "exp_10.sqlite",
                         budget=8, callbacks=events, adaptation_path=state)  # fmt: skip
        assert log == expected
        assert approach.adapt_args == [(ds.X, ds.background_knowledge, ds.required_constraints)] * log.count("adapt")
        [event] = events.started
        assert (event.dataset_name, event.approach_name, event.success_threshold, event.budget.proposed,
                event.seed) == ("ds", "stepped", -1.0, 8, 10)  # fmt: skip
        assert events.ended == [(event, results[0])]
        assert events.ids == {"ds_stepped_10"}  # "<dataset>_<approach>_<seed>"

    def test_extension_keeps_top_k_models(self, tmp_path):
        """keep_all_models=False keeps the top_k models. (clause)"""
        _, path = _first_run(tmp_path, SteppedApproach(batch=1), _lim(6))
        extended = _quiet(_lim(6).extend_run, SteppedApproach(batch=1), path, budget=12, top_k=1,
                          keep_all_models=False)[0]  # fmt: skip
        assert extended.summary.top_models == _straight(_lim(12), SteppedApproach(batch=1)).top_models(1)

    def test_finished_extension_scored(self, tmp_path):
        """A finished extension is scored under the plain name. (clause)"""
        ds = _t1(budget=6, success_threshold=-1.0)
        _, path = _first_run(tmp_path, SteppedApproach(batch=1), ds)
        extended = _quiet(ds.extend_run, SteppedApproach(batch=1), path, budget=12)[0]
        ds.holdout_metric(seed=10, name="by_hand").write_results(extended)
        assert {"test_rmse", "by_hand"} <= set(extended.augmentations)
        assert "test_rmse_1" not in extended.augmentations
        expected = extended.augmentations["by_hand"]["best_value"]
        assert extended.augmentations["test_rmse"]["best_value"] == pytest.approx(expected)

    def test_extension_continues_from_search_values(self, tmp_path):
        """A run only the refit made succeed is extended as searched. (clause)"""

        def dataset(budget):  # y = X_0 + 2: X_0+C has error 1 at C = 1 and 0 at C = 2
            return Dataset(_X1, SymbolLibrary.default_symbols(1), y=_X1[:, 0] + 2, dataset_name="ds",
                           budget=budget, settings=refit_with(FitsAt2))  # fmt: skip

        first, path = _first_run(tmp_path, SteppedApproach(batch=1), dataset(6))
        assert (first[0].success, first[0].calls_to_threshold()) == (True, None)  # by the refit only
        extended = _quiet(dataset(6).extend_run, SteppedApproach(batch=1), path, budget=12)[0]
        assert (extended.evaluation_calls, extended.success) == (12, True)
        assert _run_dict(extended) == _run_dict(_straight(dataset(12), SteppedApproach(batch=1)))

    def test_extension_keeps_or_replaces_the_whole_budget(self, tmp_path):
        """Without a budget every limit stays; a new one replaces them all. (clause, regression)"""
        # Code review: only the limit on calls was kept, so this run went on without a limit.
        first = Budget(scored=2, generated=500)
        _, path = _first_run(tmp_path, SteppedApproach(batch=1), _lim(first))
        kept = _quiet(_lim(None).extend_run, SteppedApproach(batch=1), path, success_threshold=1e-9)[0]
        assert (kept.limits[-1]["budget"], kept.stop_reason) == (first.to_dict(), "budget:scored")
        same = _quiet(_lim(None).extend_run, SteppedApproach(batch=1), path, budget=kept.evaluation_calls)[0]
        assert (same.stop_reason, same.evaluation_calls) == ("budget:proposed", kept.evaluation_calls)
        replaced = _quiet(_lim(None).extend_run, SteppedApproach(batch=1), path, budget=30)[0]
        assert (replaced.limits[-1]["budget"], replaced.evaluation_calls) == (Budget(proposed=30).to_dict(), 30)

    def test_extension_with_other_callbacks_only(self, tmp_path):
        """New callbacks alone, with the limits kept, continue a finished run. (clause)"""
        original, path = _first_run(
            tmp_path, SteppedApproach(batch=1), _lim(6), callbacks=EarlyStoppingCallback(budget=3)
        )
        assert original[0].evaluation_calls == 3
        later = EarlyStoppingCallback(budget=5)
        extended = _quiet(_lim(6).extend_run, SteppedApproach(batch=1), path, callbacks=later)[0]
        assert (extended.evaluation_calls, extended.stop_reason) == (5, "early_stopping:budget:proposed")

    def test_extension_may_keep_an_exceeded_time_limit(self, tmp_path, monkeypatch):
        """The run's own time limit may be given again, a new one below its time not. (boundary)"""
        now = [0.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])

        class _Slow(SteppedApproach):
            def ask(self, evaluator, state):
                now[0] += 1_000_001.0  # seconds per step
                return super().ask(evaluator, state)

        original, path = _first_run(tmp_path, _Slow(batch=1), _lim(Budget(time=2_500_000)))
        assert (original[0].wall_time, original[0].stop_reason) == (3_000_003.0, "budget:time")
        with pytest.raises(ValueError, match="time=3000002 is below the 3000003 "):
            _lim(None).extend_run(_Slow(batch=1), path, budget=Budget(time=3_000_002))
        again = _quiet(_lim(None).extend_run, _Slow(batch=1), path, budget=Budget(time=2_500_000, proposed=50))[0]
        assert again.stop_reason == "budget:time"

    def test_unsaveable_callback_raises_before_adapting(self, tmp_path):
        """An unsaveable callback raises before the approach adapts. (regression)"""
        log = []
        _first_run(tmp_path, _LoggingStepped("experiment", []), _lim(6))
        path = tmp_path / "ds" / "stepped" / "exp_10.sqlite"
        with pytest.raises(TypeError, match="set"):
            _lim(6).extend_run(_LoggingStepped("experiment", log), path, callbacks=_Unsaveable())
        assert log == []  # used to raise only after adapt (and, for "once", the save)

    @pytest.mark.parametrize(
        "approach, dataset, target, kwargs, error, match",
        [
            (SteppedApproach, lambda: _lim(6), None, {"budget": "10"}, TypeError, "proposed"),
            (SteppedApproach, lambda: _lim(6), None, {"budget": True}, TypeError, "proposed"),
            (SteppedApproach, lambda: _lim(6), None, {"success_threshold": True}, TypeError, "success_threshold"),
            (SteppedApproach, lambda: _lim(6), None, {"success_threshold": "0.1"}, TypeError, "success_threshold"),
            (SteppedApproach, lambda: _lim(6), None, {"callbacks": _Unsaveable()}, TypeError, "set"),
            (SteppedApproach, lambda: _lim(6), None, {"budget": 0}, ValueError, "proposed"),
            (SteppedApproach, lambda: _lim(6), None, {"budget": 4}, ValueError, "proposed=4"),
            (SteppedApproach, lambda: _lim(6), None, {"budget": Budget(steps=2)}, ValueError, "steps=2"),
            (SteppedApproach, lambda: _lim(6), None, {"keep_all_models": False, "top_k": 0}, ValueError, "top_k"),
            (ScriptedApproach, lambda: _lim(6), None, {}, ValueError, "snapshot"),
            (SteppedApproach, lambda: _lim(6), _plain_file, {}, ValueError, "checkpoint"),
            (SteppedApproach, lambda: _lim(6, scale=3.0), None, {}, ValueError, r"\by\b"),
            (SteppedApproach, lambda: _lim(6, scale=3.0), None, {"budget": 10}, ValueError, r"\by\b"),
            (
                SteppedApproach,
                lambda: _lim(6),
                lambda p: p.with_name("missing.sqlite"),
                {},
                FileNotFoundError,
                "missing",
            ),
        ],
        ids=[
            "str-budget",
            "bool-budget",
            "bool-threshold",
            "str-threshold",
            "unsaveable-callback",
            "zero",
            "below-calls",
            "below-steps",
            "top-k",
            "no-snapshots",
            "not-checkpoint",
            "other-settings",
            "other-settings-new-budget",
            "missing",
        ],
    )
    def test_invalid_extension_raises_and_changes_nothing(
        self, tmp_path, approach, dataset, target, kwargs, error, match
    ):
        """Invalid extensions raise and leave the files unchanged. (clause)"""
        _, path = _first_run(tmp_path, SteppedApproach(), _lim(6))
        path = target(path) if target else path
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        with pytest.raises(error, match=match):
            dataset().extend_run(approach(), path, **kwargs)
        assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


# --------------------------------------------------------------------------------------------- #
# adapt_or_load
# --------------------------------------------------------------------------------------------- #
class TestAdaptOrLoad:
    @pytest.mark.parametrize(
        "rel_path, existing, force, events",
        [
            (None, False, False, ["adapt"]),
            ("a/b/state", False, False, ["adapt", "save"]),
            ("state", False, False, ["adapt", "save"]),
            ("state", True, False, ["load OLD"]),
            ("state", True, True, ["adapt", "save"]),
        ],
        ids=["no-path", "missing", "bare-name", "existing", "force"],
    )
    def test_adapt_or_load_per_path_state(self, tmp_path, monkeypatch, rel_path, existing, force, events):
        """Loads an existing file, otherwise adapts on the task and saves. (clause)"""
        monkeypatch.chdir(tmp_path)
        path = rel_path
        if existing:
            Path(path).write_text("OLD")
        ds, approach = _ds(), _Recorder()
        ds.adapt_or_load(approach, path, force=force, seed=5)
        assert approach.events == events
        assert approach.adapt_seeds == [5] * events.count("adapt")
        if "save" in events:
            assert Path(path).read_text() == "state"
        if "adapt" in events:
            [(X, bk, required)] = approach.adapt_args
            np.testing.assert_array_equal(X, ds.X)
            assert bk is ds.background_knowledge
            assert required == ds.required_constraints

    @pytest.mark.parametrize(
        "existing, path_set, adapted",
        [(True, True, 0), (False, True, 1)],
        ids=["load", "save"],
    )
    def test_adapt_or_load_without_state_io_raises(self, tmp_path, existing, path_set, adapted):
        """Without load/save, a set path raises NotImplementedError. (clause)"""
        path = str(tmp_path / "state")
        if existing:
            Path(path).write_text("OLD")
        approach = _NoStateIO()
        with pytest.raises(NotImplementedError):
            _ds().adapt_or_load(approach, path)
        assert approach.adapted == adapted

    def test_adapt_or_load_without_path_needs_no_state_io(self):
        """Without a path, an approach lacking load/save just adapts. (boundary)"""
        approach = _NoStateIO()
        _ds().adapt_or_load(approach, None)
        assert approach.adapted == 1

    def test_adapt_or_load_saves_atomically(self, tmp_path):
        """The state is saved to a same-suffix temporary file, not the path. (regression)"""
        # parallel jobs read a half-written state file; the suffix stays since np.save appends one
        approach, seen = _Recorder(), []

        def save(p):
            seen.append(Path(p))
            Path(p).write_text("half")
            raise OSError("disk full")

        approach.save_adapted_state = save
        path = tmp_path / "state.npy"
        with pytest.raises(OSError, match="disk full"):
            _ds().adapt_or_load(approach, str(path))
        [tmp] = seen
        assert (tmp.parent, tmp.suffix) == (tmp_path, ".npy") and tmp != path
        assert list(tmp_path.iterdir()) == []  # the failed save left no file


# --------------------------------------------------------------------------------------------- #
# create_evaluator
# --------------------------------------------------------------------------------------------- #
class TestCreateEvaluator:
    def test_evaluator_matches_dataset_task(self):
        """The evaluator has the task: same text, priors, bk, settings. (clause)"""
        ds = Dataset(
            _X2,
            SymbolLibrary.from_symbol_list(["+", "*", "sin", "pi", "C"], num_variables=2),
            y=None,
            ground_truth=_GT,
            samplers=_samplers(),
            settings=Settings(levenberg_marquardt={"max_steps": 7}),
            advisory_constraints=[MaxTreeDepth(4)],
            required_constraints=[NoNesting("sin")],
            description="Toy",
            variables={"X_0": VariableInfo("a")},
            target=VariableInfo("F"),
            named_constants={"pi": VariableInfo("circle constant")},
            reference_grammar=_grammar(),
            constant_bounds=(-2, 2),
            default_constant=Constant(prior=UniformSampling(-1, 1), bounds=(-2, 2)),
        )
        se = ds.create_evaluator()
        assert (se.describe(), se.priors()) == (ds.describe(), ds.priors())
        assert se.background_knowledge.to_dict() == ds.background_knowledge.to_dict()
        assert se.settings.levenberg_marquardt == ds.settings.levenberg_marquardt
        # the evaluator adds no limits of its own: they are in required_constraints
        assert (se.settings.evaluator.max_constants, se.settings.evaluator.max_expr_length) == (-1, -1)
        assert se.evaluate_expr(_GT).error == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({"seed": 3, "settings": Settings(evaluator={"ranking_seed": 5})}, 5),
            ({"seed": 3, "ranking_resample": True}, None),
            ({"seed": 3}, 3),
            ({}, 0),
        ],
        ids=["from-settings", "resample", "dataset-seed", "no-seed"],
    )
    def test_ranking_seed_rule(self, kwargs, expected):
        """ranking_seed: settings, else None if resampling, else dataset seed or 0. (clause)"""
        assert _ds(**kwargs).create_evaluator().settings.evaluator.ranking_seed == expected

    @pytest.mark.parametrize("seed, expected", [(None, 3), (11, 11)], ids=["default-seed", "given-seed"])
    def test_metadata_and_seed(self, seed, expected):
        """metadata gets dataset_name, dataset_metadata; seed, interval default. (clause)"""
        ds = _ds(seed=3, dataset_name="toy", dataset_metadata={"citation": "x"})
        se = ds.create_evaluator(metadata={"model": "m"}, seed=seed)
        assert (se.seed, se.snapshot_interval) == (expected, 300.0)
        assert se.metadata["model"] == "m"
        assert se.metadata["dataset_metadata"] == {"citation": "x"}
        assert ds.create_evaluator().get_results()[0].dataset_name == "toy"

    def test_metadata_dict_not_changed(self):
        """The metadata dict passed in is not changed. (clause)"""
        metadata = {"model": "m"}
        _ds(dataset_metadata={"citation": "x"}).create_evaluator(metadata=metadata)
        assert metadata == {"model": "m"}

    @pytest.mark.parametrize(
        "kwargs, expr, finite",
        [
            ({"max_expr_length": 3}, ["X_0", "+", "X_1", "+", "X_0"], False),
            (
                {"max_constants": -1},
                ["C", "*", "X_0", "+", "C", "+", "C", "+", "C", "+", "C", "+", "C", "+", "C", "+", "C", "+", "C"],
                True,
            ),  # fmt: skip
        ],
        ids=["too-long", "nine-constants-no-limit"],
    )
    def test_required_limits_scored(self, kwargs, expr, finite):
        """A broken required limit scores +inf; no hidden default limit. (clause)"""
        error = _ds(**kwargs).create_evaluator().evaluate_expr(expr).error
        assert np.isfinite(error) == finite
        assert finite or error == np.inf

    @pytest.mark.parametrize(
        "kwargs, call, error, match",
        [
            ({"y": None, "ground_truth": None}, {}, ValueError, r"\by\b"),
            ({"y": None, "ground_truth": ["C", "*", "X_0"]}, {}, ValueError, "constant"),
            ({}, {"snapshot_interval": 0}, ValueError, "snapshot_interval"),
            ({"ranking_function": "no_such_module.Ranking"}, {}, ImportError, "no_such_module"),
            ({"settings": _second_step("no_such_module.Fit")}, {}, ImportError, "no_such_module"),
            ({"settings": _second_step("builtins.dict")}, {}, TypeError, "dict"),
            ({}, {"checkpoint": "exists"}, FileExistsError, "exists"),
            ({}, {"checkpoint": "missing", "resume": True}, FileNotFoundError, "missing"),
        ],
        ids=[
            "no-target",
            "unfixed-constant",
            "interval",
            "import",
            "refit-import",
            "refit-not-an-estimator",
            "exists",
            "missing",
        ],
    )
    def test_create_evaluator_invalid_raises(self, tmp_path, kwargs, call, error, match):
        """The documented errors of create_evaluator. (clause)"""
        args = dict(call)
        if "checkpoint" in args:
            args["checkpoint"] = tmp_path / f"{args['checkpoint']}.sqlite"
        if call.get("checkpoint") == "exists":
            args["checkpoint"].write_text("x")
        with pytest.raises(error, match=match):
            _ds(**kwargs).create_evaluator(**args)


# --------------------------------------------------------------------------------------------- #
# holdout_metric
# --------------------------------------------------------------------------------------------- #
class TestHoldoutMetric:
    def test_rmse_ranking_scores_with_search_constants(self):
        """RMSE dataset: "rmse" with the search's constants, test_rmse. (clause)"""
        # C = 2 fitted on train predicts [8, 10] for test y [8, 11]: rmse = sqrt(1/2).
        result, name = _holdout_entry(_t1(), ["C", "*", "X_0"])
        entry = result.augmentations[name]
        assert name == "test_rmse"
        assert entry["best_value"] == pytest.approx(np.sqrt(0.5))
        assert (entry["metric"], entry["refit_constants"]) == ("rmse", False)

    def test_refit_fits_on_test_split_with_given_settings(self):
        """refit_constants fits on the test split, with settings= for the fit. (clause)"""
        # Least squares on test: C = (4*8 + 5*11)/(16 + 25) = 87/41, residuals [-20/41, 16/41].
        best = np.sqrt(656 / 3362)
        # A seed fixes the starting constant: an unseeded one can land near the optimum, so that
        # max_iter=0 scores almost as well as the fit.
        result, name = _holdout_entry(_t1(seed=0), ["C", "*", "X_0"], refit_constants=True)
        assert name == "test_rmse_refit"
        assert result.augmentations[name]["best_value"] == pytest.approx(best, rel=1e-4)
        no_fit, _ = _holdout_entry(
            _t1(seed=0),
            ["C", "*", "X_0"],
            refit_constants=True,
            settings=Settings(estimation={"estimator_class": "minimize", "num_starts": 1}, minimize={"max_iter": 0}),
        )
        assert no_fit.augmentations[name]["best_value"] > best * (1 + 1e-3)

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, "test_rmse"),
            ({"metric": "r2"}, "test_r2"),
            ({"metric": "mae", "refit_constants": True}, "test_mae_refit"),
            ({"name": "mine"}, "mine"),
        ],
        ids=["default", "r2", "mae-refit", "given"],
    )
    def test_default_name(self, kwargs, expected):
        """name None gives test_<metric>, _refit when refitted. (clause)"""
        assert _t1().holdout_metric(**kwargs).name == expected

    def test_unset_arguments_follow_dataset_holdout_section(self):
        """metric/scope None come from the dataset's settings.holdout. (clause)"""
        # mae of residuals [0, 1] is 0.5; scope "best" leaves the models without an entry.
        ds = _t1(settings=Settings(holdout={"metric": "mae", "scope": "best"}))
        result, name = _holdout_entry(ds, ["C", "*", "X_0"], settings=Settings())
        assert name == "test_mae"
        assert result.augmentations[name]["best_value"] == pytest.approx(0.5)
        assert result.all_models[0].augmentations == {}

    @pytest.mark.parametrize(
        "make, same",
        [
            (lambda: _bed(samplers=_samplers()), True),
            (lambda: _bed(settings=Settings(bed={"bed_gt": np.zeros((6, 32))})), True),
            (lambda: Dataset(_X2 + 1.0, _lib2(), ranking_function="bed", ground_truth=_GT, test_X=_TX2, seed=0), True),
            (lambda: _ds(ranking_function="bed", test_X=_TX2 + 1.0, seed=0), False),
        ],
        ids=["samplers-added", "bed-gt-set", "train-X-changed", "test-X-changed"],
    )
    def test_bed_scores_on_test_rows_only(self, make, same):
        """BED ranking is set up on the test rows; needs no test y. (clause)"""
        # Decided: the dataset's samplers and bed.bed_gt are withheld from the held-out setup.
        base, name = _holdout_entry(_bed(), ["X_0"])
        other, _ = _holdout_entry(make(), ["X_0"])
        assert name == "test_bed"
        value = base.augmentations[name]["best_value"]
        assert (other.augmentations[name]["best_value"] == pytest.approx(value)) is same

    @pytest.mark.parametrize(
        "make, kwargs, same",
        [
            (_bed, {"seed": 99}, True),
            (_bed, {"settings": Settings()}, True),
            (_bed, {"settings": Settings(evaluator={"ranking_seed": 123})}, False),
            (lambda: _bed(ranking_resample=True), {"seed": 5}, False),
            (lambda: _ds(ranking_function="bed", test_X=_TX2, seed=7, ranking_resample=True), {"seed": 7}, True),
        ],
        ids=[
            "seed-ignored-when-fixed",
            "settings-without-seed",
            "settings-ranking-seed",
            "resample-seed",
            "resample-none-is-dataset-seed",
        ],
    )
    def test_seed_rule_for_holdout_ranking(self, make, kwargs, same):
        """Fixed ranking seed applies unless settings set one; seed under resample. (clause)"""
        ds = make()
        base, name = _holdout_entry(ds, ["C", "*", "X_0"])
        other, _ = _holdout_entry(ds, ["C", "*", "X_0"], **kwargs)
        value = base.augmentations[name]["best_value"]
        assert (other.augmentations[name]["best_value"] == pytest.approx(value)) is same

    @pytest.mark.parametrize("ranking, test_y", [("rmse", np.array([40.0, 50.0])), ("bed", None)], ids=["rmse", "bed"])
    def test_scores_with_dataset_symbol_library(self, ranking, test_y):
        """A symbol only the dataset's library defines is scored. (clause)"""
        # u is the literal 10: u*X_0 is the ground truth and fits the test split exactly.
        lib = SymbolLibrary.default_symbols(1)
        lib.add_symbol("u", "lit", 5, "10.0")
        u_x = ["u", "*", "X_0"]
        ds = Dataset(
            _X1, lib, y=10 * _X1[:, 0], ground_truth=u_x, ranking_function=ranking, test_X=_TX1, test_y=test_y, seed=0
        )
        result, name = _holdout_entry(ds, u_x)
        assert result.augmentations[name]["best_value"] == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize(
        "make, kwargs, match",
        [
            (_ck, {}, "test"),
            (_t1, {"metric": "rsme"}, "metric"),
            (_t1, {"scope": "every"}, "scope"),
            (lambda: _ck(test_X=_TX1), {}, r"\by\b|target"),
            (_bed, {"refit_constants": True}, "refit"),
        ],
        ids=["no-test-split", "unknown-metric", "unknown-scope", "rmse-without-test-y", "refit-with-bed-ranking"],
    )
    def test_invalid_use_raises(self, make, kwargs, match):
        """Invalid use raises ValueError naming the problem. (clause)"""
        ds = make()
        with pytest.raises(ValueError, match=match):
            ds.holdout_metric(**kwargs)


# --------------------------------------------------------------------------------------------- #
# describe, priors, __str__
# --------------------------------------------------------------------------------------------- #
class TestText:
    def test_describe_is_bk_text_without_answer(self):
        """describe is the bk text with required constraints, no answer. (clause)"""
        ds = _sampled(success_threshold=0.123456, description="Toy", required_constraints=[NoNesting("sin")])
        text = ds.describe()
        assert text == ds.background_knowledge.describe(ds.required_constraints)
        assert text == ds.create_evaluator().describe()
        assert "X_0+X_1" not in text and "0.123456" not in text

    def test_priors_records(self):
        """priors: required summaries, then the bk priors. (clause)"""
        ds = _ds(required_constraints=[NoNesting("sin")], advisory_constraints=[MaxTreeDepth(4)])
        expected = {
            "required": [c.summary() for c in ds.required_constraints],
            "advisory": ds.background_knowledge.priors(),
        }
        assert ds.priors() == expected
        assert ds.create_evaluator().priors() == expected

    @pytest.mark.parametrize("metadata", [None, {"citation": "x"}], ids=["no-metadata", "metadata"])
    def test_str_contains_answer_ranking_and_describe(self, metadata):
        """str has the answer, ranking, describe, and a metadata pointer if there is metadata. (clause)"""
        ds = _ds(original_equation="z = x + y", success_threshold=0.123456, description="Toy",
                 settings=Settings(minimize={"tol": 0.001}), dataset_metadata=metadata)  # fmt: skip
        text = str(ds)
        assert "z = x + y" in text and "rmse" in text.lower() and "0.123456" in text
        assert ds.describe() in text
        assert ("dataset_metadata" in text, "self." in text) == (metadata is not None, False)

    @pytest.mark.parametrize(
        "settings, line",
        [
            (None, None),
            (Settings(minimize={"tol": 0.001}), "Non-default settings: minimize.tol=0.001."),
            (
                Settings(minimize={"tol": 0.001, "method": "Nelder-Mead"}, evaluator={"backend": "codegen"}),
                "Non-default settings: evaluator.backend=codegen, minimize.method=Nelder-Mead, minimize.tol=0.001.",
            ),
            (Settings(my_ranking=_MySection(alpha=0.3)), "Non-default settings: my_ranking.alpha=0.3."),
        ],
        ids=["default", "one-field", "two-sections", "custom-section"],
    )
    def test_str_non_default_settings_line(self, settings, line):
        """Non-default settings line, in section and field order. (detail)"""
        lines = str(_ds(settings=settings)).splitlines()
        found = [x for x in lines if x.startswith("Non-default settings")]
        assert found == ([] if line is None else [line])

    def test_str_mentions_default_threshold(self):
        """str says when the ranking's default threshold is used. (clause)"""
        assert "default threshold" in str(_ds())
        assert "default threshold" not in str(_ds(success_threshold=0.1))

    def test_str_omits_equation_when_none(self):
        """Without an answer the equation line is left out. (detail)"""
        with_eq = str(_ds(ground_truth=None, original_equation="z = x + y")).splitlines()
        without = str(_ds(ground_truth=None)).splitlines()
        assert [x for x in with_eq if "z = x + y" not in x] == without


# --------------------------------------------------------------------------------------------- #
# resample, resample_inplace
# --------------------------------------------------------------------------------------------- #
class TestResample:
    def test_resample_returns_data(self):
        """rmse gives (X, y) with y from the ground truth; bed gives X. (clause)"""
        X, y = _sampled().resample(4, seed=0)
        assert (X.shape, y.shape) == ((4, 2), (4,))
        np.testing.assert_allclose(y, X[:, 0] + X[:, 1])
        assert ((0 <= X[:, 0]) & (X[:, 0] <= 1) & (2 <= X[:, 1]) & (X[:, 1] <= 3)).all()
        bed = _sampled(ranking_function="bed").resample(4, seed=0)
        assert isinstance(bed, np.ndarray) and bed.shape == (4, 2)
        scaled = Expression(["C_0", "*", "X_0"], _lib2(), [Constant("C_0", value=2.0, fixed=True)])
        X, y = _sampled(ground_truth=scaled).resample(4, seed=0)
        np.testing.assert_allclose(y, 2.0 * X[:, 0])  # fixed constants take their value

    def test_resample_seeded_without_side_effects(self):
        """Same seed same data; dataset and global RNG untouched. (clause)"""
        ds = _sampled()
        state = np.random.get_state()
        a, b, c = ds.resample(5, seed=1), ds.resample(5, seed=1), ds.resample(5, seed=2)
        np.testing.assert_array_equal(a[0], b[0])
        assert not np.array_equal(a[0], c[0])
        assert all(np.array_equal(s, t) for s, t in zip(state[1:], np.random.get_state()[1:]))
        np.testing.assert_array_equal(ds.X, _X2)
        assert ds.data_source is None

    def test_resample_redraws_non_finite_rows(self):
        """Rows with a non-finite y are redrawn, following the seed; y matches X. (clause)"""
        ds = Dataset(_X1, SymbolLibrary.default_symbols(1), ground_truth=["ln", "(", "X_0", ")"],
                     samplers=[UniformSampling(-1, 1)])  # fmt: skip
        X, y = ds.resample(50, seed=0)
        assert X.shape == (50, 1) and (X[:, 0] > 0).all()
        np.testing.assert_allclose(y, np.log(X[:, 0]))  # redrawn rows keep their own X
        np.testing.assert_array_equal(ds.resample(50, seed=0)[0], X)  # redraws follow the seed too

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"samplers": None}, "samplers"),
            ({"ground_truth": None}, "ground.truth"),
            ({"ground_truth": Expression(["C_0", "*", "X_0"], _lib2(), [Constant("C_0", value=1.0)])}, "C_0"),
            (
                {
                    "ground_truth": Expression(
                        ["C_0", "*", "X_0", "+", "C"], _lib2(), [Constant("C_0", value=1.0, fixed=True)]
                    )
                },
                r"\(C\)",
            ),
            ({"ground_truth": ["ln", "(", "X_0", ")"], "samplers": [UniformSampling(-2, -1)] * 2}, "finite"),
        ],
        ids=["no-samplers", "no-ground-truth", "unfixed-constant", "fixed-plus-bare", "never-finite"],
    )
    def test_resample_invalid_raises(self, kwargs, match):
        """resample raises ValueError naming what is missing. (clause)"""
        ds = _sampled(**kwargs) if "samplers" not in kwargs else _ds(**kwargs)
        with pytest.raises(ValueError, match=match):
            ds.resample(5, seed=0)

    @pytest.mark.parametrize("method", ["resample", "resample_inplace"])
    def test_resample_n_below_one_raises(self, method):
        """n < 1 raises ValueError naming n. (clause)"""
        with pytest.raises(ValueError, match=r"\bn\b"):
            getattr(_sampled(), method)(0, seed=0)

    def test_resample_one_row(self):
        """n = 1, the smallest allowed, gives one row. (boundary)"""
        X, y = _sampled().resample(1, seed=0)
        assert (X.shape, y.shape) == ((1, 2), (1,))

    @pytest.mark.parametrize("low, raises", [(-1999, True), (-199, False)], ids=["1-in-2000", "1-in-200"])
    def test_resample_finite_fraction_rule(self, low, raises):
        """Fewer than 1 in 1000 finite rows is an error. (detail)"""
        ds = Dataset(_X1, SymbolLibrary.default_symbols(1), ground_truth=["ln", "(", "X_0", ")"],
                     samplers=[UniformSampling(low, 1)])  # fmt: skip
        if raises:
            with pytest.raises(ValueError, match="finite"):
                ds.resample(5, seed=0)
        else:
            assert np.isfinite(ds.resample(5, seed=0)[1]).all()

    @pytest.mark.parametrize(
        "draw",
        [
            lambda s: _ds(samplers=s).background_knowledge.to_dict()["samplers"],
            lambda s: Dataset.from_samplers(_GT, s, n_samples=5, seed=0).X,
            lambda s: _ds(samplers=[UniformSampling(5, 6), UniformSampling(7, 8)]).resample(5, 0, samplers=s)[0],
            lambda s: (
                _ds(samplers=[UniformSampling(5, 6), UniformSampling(7, 8)]).resample_test(5, samplers=s, seed=0).test_X
            ),
        ],
        ids=["init", "from-samplers", "resample", "resample-test"],
    )
    def test_sampler_pairs_equal_uniform_sampling(self, draw):
        """A (low, high) pair acts as UniformSampling(low, high). (clause)"""
        np.testing.assert_equal(draw([(0, 1), [2, 3]]), draw(_samplers()))

    def test_resample_draws_from_given_samplers(self):
        """resample(samplers=...) draws from them; the dataset is unchanged. (clause)"""
        ds = _sampled()
        X, y = ds.resample(20, seed=0, samplers=[(5, 6), (7, 8)])
        assert ((5 <= X[:, 0]) & (X[:, 0] <= 6) & (7 <= X[:, 1]) & (X[:, 1] <= 8)).all()
        np.testing.assert_allclose(y, X[:, 0] + X[:, 1])
        reference = _ds(samplers=[UniformSampling(5, 6), UniformSampling(7, 8)]).resample(20, seed=0)
        np.testing.assert_array_equal(X, reference[0])
        assert ds.samplers == tuple(_samplers())

    @pytest.mark.parametrize(
        "samplers, error",
        [([(0, 1)], ValueError), ([(5, 1), (0, 1)], ValueError), (["a", (0, 1)], TypeError)],
        ids=["wrong-count", "bad-pair", "not-a-sampler"],
    )
    def test_resample_invalid_samplers_raise(self, samplers, error):
        """Invalid samplers raise ValueError / TypeError naming samplers. (clause)"""
        with pytest.raises(error, match="samplers"):
            _sampled().resample(5, seed=0, samplers=samplers)

    @pytest.mark.parametrize("ranking", ["rmse", "bed"])
    def test_resample_inplace_replaces_data(self, ranking):
        """resample_inplace stores resample(n, seed) and returns self. (clause)"""
        ds, twin = _sampled(ranking_function=ranking), _sampled(ranking_function=ranking)
        assert ds.resample_inplace(3, seed=1) is ds
        drawn = twin.resample(3, seed=1)
        if ranking == "rmse":
            np.testing.assert_array_equal(ds.X, drawn[0])
            np.testing.assert_array_equal(ds.y, drawn[1])
        else:
            np.testing.assert_array_equal(ds.X, drawn)
            assert ds.y is None

    @pytest.mark.parametrize("seed", [1, None], ids=["seeded", "unseeded"])
    def test_resample_inplace_sets_data_source(self, seed):
        """data_source becomes SampleSource(n, seed), None without a seed. (clause)"""
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0, benchmark="b", version="1")
        ds.resample_inplace(3, seed=seed)
        source = None if ds.data_source is None else ds.data_source.to_dict()
        assert source == (SampleSource(3, 1).to_dict() if seed is not None else None)
        np.testing.assert_array_equal(Dataset.from_dict(ds.to_dict()).X, ds.X)

    def test_resample_inplace_noisy_dataset_raises(self):
        """A dataset with noise raises: new data would be clean; it is unchanged. (clause)"""
        noisy = _sampled().with_noise(0.1, seed=1)
        y = noisy.y.copy()
        with pytest.raises(ValueError, match="noise"):
            noisy.resample_inplace(3, seed=1)
        np.testing.assert_array_equal(noisy.y, y)


# --------------------------------------------------------------------------------------------- #
# resample_test
# --------------------------------------------------------------------------------------------- #
def _sum_ds(**kwargs):
    """Seeded y = X_0 + X_1 on [0, 1] x [2, 3]: 10 rows, a test split of 4, saveable."""
    args = dict(n_samples=10, seed=0, n_test=4, dataset_name="sum", benchmark="b", version="1")
    args.update(kwargs)
    return Dataset.from_samplers(_GT, [(0, 1), (2, 3)], **args)


class TestResampleTest:
    def test_resample_test_returns_copy_with_new_test_split(self):
        """A copy with a test split drawn as by resample; self unchanged. (clause)"""
        ds = _sum_ds()
        test_X, files = ds.test_X.copy(), _files(data_cache.data_root())
        wide = ds.resample_test(samplers=_WIDE, seed=1)
        assert wide is not ds
        np.testing.assert_array_equal(wide.test.X, ds.resample(4, 1, samplers=_WIDE)[0])
        np.testing.assert_allclose(wide.test.y, wide.test.X[:, 0] + wide.test.X[:, 1])
        np.testing.assert_array_equal(wide.X, ds.X)
        np.testing.assert_array_equal(wide.y, ds.y)
        np.testing.assert_array_equal(ds.test_X, test_X)
        assert (ds.dataset_name, ds.data_source.to_dict()) == ("sum", SampleSource(10, 0).to_dict())
        assert _files(data_cache.data_root()) == files  # nothing written to disk

    @pytest.mark.parametrize(
        "ranking, y_of",
        [("rmse", lambda X: X[:, 0] + X[:, 1]), ("bed", lambda X: None)],
        ids=["rmse", "bed"],
    )
    def test_resample_test_rows_and_targets(self, ranking, y_of):
        """n rows from the dataset's samplers; y only if the ranking needs it. (clause)"""
        copy = _sampled(ranking_function=ranking).resample_test(5, seed=0)  # no test split before
        X = copy.test_X
        assert X.shape == (5, 2)
        assert ((0 <= X[:, 0]) & (X[:, 0] <= 1) & (2 <= X[:, 1]) & (X[:, 1] <= 3)).all()
        np.testing.assert_equal(copy.test_y, y_of(X))

    def test_resample_test_name_identifies_draw(self):
        """Default name "<name>_test_<hash>": same draw, same name. (clause)"""
        ds = _sum_ds()
        a, b, c = ds.resample_test(seed=1), ds.resample_test(seed=1), ds.resample_test(seed=2)
        assert re.fullmatch(r"sum_test_[0-9a-f]{8}", a.dataset_name)
        assert a.dataset_name == b.dataset_name != c.dataset_name
        assert ds.resample_test(seed=1, dataset_name="x").dataset_name == "x"
        # detail: the hash covers every split of the copy, so other train data gives another name
        other_train = _sum_ds(n_samples=3, seed=5).resample_test(seed=1)
        assert other_train.dataset_name != a.dataset_name

    @pytest.mark.parametrize(
        "seed, test_cached, test_source",
        [(1, False, lambda: SampleSource(4, 1, _WIDE).to_dict()), (None, True, lambda: None)],
        ids=["seeded", "unseeded"],
    )
    def test_resample_test_saves_and_reloads(self, seed, test_cached, test_source):
        """The copy saves train and aux under its name and reloads. (clause)"""
        ds = _sum_ds()
        ds.aux_data["drawn"] = DataSplit(arrays={"X": ds.resample(3, 7)[0]}, data_source=SampleSource(3, 7))
        wide = ds.resample_test(samplers=_WIDE, seed=seed)
        d = wide.to_dict()
        name = wide.dataset_name
        # detail: the copy's train and aux splits have no source, so their arrays are saved
        assert d["data_source"] is None and d["aux"]["drawn"]["data_source"] is None
        assert data_cache.dataset_path("b", "1", name).exists()
        assert data_cache.dataset_path("b", "1", f"{name}/aux/drawn").exists()
        assert data_cache.dataset_path("b", "1", f"{name}/test").exists() is test_cached
        assert d["test"]["data_source"] == test_source()
        restored = Dataset.from_dict(d)
        np.testing.assert_array_equal(restored.X, ds.X)
        np.testing.assert_array_equal(restored.test_X, wide.test_X)
        np.testing.assert_array_equal(restored.aux_data["drawn"].X, ds.aux_data["drawn"].X)

    @pytest.mark.parametrize(
        "make, kwargs, match",
        [
            (_sampled, {}, "test"),
            (_sampled, {"n": 0, "seed": 0}, r"\bn\b"),
            (_sampled, {"n": 3, "samplers": [(0, 1)]}, "samplers"),
            (_ds, {"n": 3}, "samplers"),
        ],
        ids=["n-none-without-test", "n-zero", "wrong-count-samplers", "no-samplers"],
    )
    def test_resample_test_invalid_raises(self, make, kwargs, match):
        """No test split with n=None, n < 1 or bad samplers raise. (clause)"""
        with pytest.raises(ValueError, match=match):
            make().resample_test(**kwargs)


# --------------------------------------------------------------------------------------------- #
# with_noise
# --------------------------------------------------------------------------------------------- #
def _rms(y):
    return np.sqrt(np.mean(y**2))


class TestWithNoise:
    def test_with_noise_changes_only_train_y(self):
        """Only train y gets noise; threshold kept, self unchanged, no file. (clause)"""
        ds = _sum_ds(success_threshold=0.05)
        ds.aux_data["extra"] = DataSplit(arrays={"X": np.ones((2, 2))})
        y, files = ds.y.copy(), _files(data_cache.data_root())
        noisy = ds.with_noise(0.1, seed=1)
        assert noisy is not ds and not np.array_equal(noisy.y, ds.y)
        np.testing.assert_array_equal(noisy.X, ds.X)
        np.testing.assert_array_equal(noisy.test_X, ds.test_X)
        np.testing.assert_array_equal(noisy.test_y, ds.test_y)
        np.testing.assert_array_equal(noisy.aux_data["extra"].X, ds.aux_data["extra"].X)
        np.testing.assert_array_equal(ds.y, y)
        assert (ds.dataset_name, ds.dataset_metadata) == ("sum", None)
        assert _files(data_cache.data_root()) == files
        assert noisy.success_threshold == ds.success_threshold == 0.05

    @pytest.mark.parametrize(
        "kind, dist, scale_of",
        [
            ("gaussian", stats.norm(0, 1), np.std),
            ("uniform", stats.uniform(-np.sqrt(3), 2 * np.sqrt(3)), np.std),
            ("laplace", stats.laplace(0, 1 / np.sqrt(2)), np.std),
            ("srbench", stats.norm(0, 1), _rms),
        ],
        ids=["gaussian", "uniform", "laplace", "srbench"],
    )
    def test_with_noise_scale(self, kind, dist, scale_of):
        """Noise / (level * std(y)), or rms(y) for srbench, follows the kind's unit-std law. (clause)"""
        # y in [2, 4]: rms(y) ~ 3.05 differs from std(y) ~ 0.58, so the wrong scale fails.
        ds = _sum_ds(n_samples=20000)
        z = (ds.with_noise(0.1, kind=kind, seed=1).y - ds.y) / (0.1 * scale_of(ds.y))
        assert stats.kstest(z, dist.cdf).pvalue > 0.01

    @pytest.mark.parametrize("kind", ["gaussian", "uniform", "laplace", "srbench"])
    def test_with_noise_level_zero_is_clean_renamed_copy(self, kind):
        """Level 0 adds no noise but renames the copy. (boundary)"""
        ds = _sum_ds()
        clean = ds.with_noise(0, kind=kind, seed=1)
        np.testing.assert_array_equal(clean.y, ds.y)
        assert re.fullmatch(r"sum_noise0_[0-9a-f]{8}", clean.dataset_name)
        assert clean.dataset_metadata["noise"]["level"] == 0

    def test_with_noise_seed_and_name(self):
        """Same seed, same noise and name "<name>_noise<level>_<hash>"; other draws differ. (clause)"""
        ds = _sum_ds()
        a, b, c = ds.with_noise(0.01, seed=1), ds.with_noise(0.01, seed=1), ds.with_noise(0.01, seed=2)
        assert re.fullmatch(r"sum_noise0\.01_[0-9a-f]{8}", a.dataset_name)
        np.testing.assert_array_equal(a.y, b.y)
        assert a.dataset_name == b.dataset_name != c.dataset_name
        assert ds.with_noise(0.01).dataset_name != ds.with_noise(0.01).dataset_name
        assert ds.with_noise(0.01, seed=1, dataset_name="x").dataset_name == "x"

    def test_with_noise_metadata(self):
        """dataset_metadata gains a "noise" entry; the given dict is not changed. (clause)"""
        ds = _sum_ds(dataset_metadata={"citation": "c"})
        noisy = ds.with_noise(0.01, kind="laplace", seed=3)
        assert noisy.dataset_metadata == {
            "citation": "c",
            "noise": {"base": "sum", "level": 0.01, "kind": "laplace", "seed": 3},
        }
        assert ds.dataset_metadata == {"citation": "c"}

    def test_with_noise_seeded_regenerates_from_source(self):
        """Seeded: a NoisySource rebuilds the same noisy data, sharing the base's cache file. (clause)"""
        ds = _sum_ds()
        noisy = ds.with_noise(0.1, kind="uniform", seed=1)
        d = noisy.to_dict()
        assert d["data_source"] == NoisySource(SampleSource(10, 0), "sum", 0.1, kind="uniform", seed=1).to_dict()
        assert not data_cache.dataset_path("b", "1", noisy.dataset_name).exists()  # not saved, regenerated
        restored = Dataset.from_dict(d)
        np.testing.assert_array_equal(restored.X, ds.X)
        np.testing.assert_array_equal(restored.y, noisy.y)
        np.testing.assert_array_equal(restored.test_y, ds.test_y)
        assert data_cache.dataset_path("b", "1", "sum").exists()  # the base data, for the clean dataset too

    def test_with_noise_unseeded_saves_arrays(self):
        """Unseeded: no source, the arrays are saved under the copy's name and reload. (clause)"""
        noisy = _sum_ds().with_noise(0.1)
        d = noisy.to_dict()
        assert d["data_source"] is None
        np.testing.assert_array_equal(Dataset.from_dict(d).y, noisy.y)

    def test_with_noise_from_ground_truth(self):
        """Without y, y is computed from the ground truth, then noised. (clause)"""
        noisy = _ds(y=None).with_noise(0.01, seed=0)
        clean = _X2[:, 0] + _X2[:, 1]
        assert noisy.data_source is None and not np.array_equal(noisy.y, clean)
        np.testing.assert_allclose(noisy.y, clean, atol=0.1 * _rms(clean))

    @pytest.mark.parametrize(
        "make, kwargs, error, match",
        [
            (lambda: _sampled(ranking_function="bed"), {"level": 0.1}, ValueError, "does not use"),
            (_ds, {"level": -0.1}, ValueError, "level"),
            (_ds, {"level": float("nan")}, ValueError, "level"),
            (_ds, {"level": "0.1"}, TypeError, "level"),
            (_ds, {"level": True}, TypeError, "level"),
            (_ds, {"level": 0.1, "kind": "cauchy"}, ValueError, "kind"),
            (lambda: _ds(y=None, ground_truth=None), {"level": 0.1}, ValueError, "ground truth"),
            (lambda: _ds(y=np.array([1, 2, 3, 4, 5, np.inf])), {"level": 0.1}, ValueError, "finite"),
        ],
        ids=["bed", "negative", "nan", "string", "bool", "kind", "no-y-no-truth", "infinite-y"],
    )
    def test_with_noise_invalid_raises(self, make, kwargs, error, match):
        """A ranking without targets, a bad level or kind, or no usable y raise. (clause)"""
        with pytest.raises(error, match=match):
            make().with_noise(**kwargs)

    @pytest.mark.parametrize("kind, value", [("gaussian", 3.0), ("srbench", 0.0)], ids=["constant", "srbench-zero"])
    def test_with_noise_constant_y_adds_nothing(self, kind, value):
        """Constant y (all-zero for srbench): noise std 0, a clean copy under a new name. (detail)"""
        # Decided: no error; the formula gives std 0, so y stays and only the name changes.
        y = np.full(6, value)
        noisy = Dataset(_X2, _lib2(), y=y, dataset_name="z").with_noise(0.1, kind=kind, seed=1)
        np.testing.assert_array_equal(noisy.y, y)
        assert re.fullmatch(r"z_noise0\.1_[0-9a-f]{8}", noisy.dataset_name)


# --------------------------------------------------------------------------------------------- #
# to_dict, from_dict
# --------------------------------------------------------------------------------------------- #
def _rich():
    return Dataset(
        _X2,
        _lib2(),
        y=_Y2,
        ground_truth=Expression(["C_0", "*", "X_0", "+", "X_1"], _lib2(), [Constant("C_0", value=1.0)]),
        samplers=_samplers(),
        constant_bounds=(-2, 2),
        advisory_constraints=[MaxTreeDepth(4)],
        required_constraints=[NoNesting("sin")],
        max_expr_length=12,
        settings=Settings(minimize={"tol": 1e-3}),
        ranking_resample=True,
        variables={"X_0": VariableInfo("a")},
        target=VariableInfo("F"),
        named_constants={"pi": VariableInfo("circle constant")},
        reference_grammar=_grammar(),
        default_constant=Constant(prior=UniformSampling(-1, 1), bounds=(-2, 2)),
        max_constants=-1,
        original_equation="F = C*a + X_1",
        dataset_metadata={"citation": "x"},
        description="Toy",
        test_X=_X2[:2] + 1,
        test_y=_Y2[:2],
        aux_data={"extra": {"X": np.ones((2, 2)), "z": np.arange(2.0)}},
        seed=3,
        success_threshold=0.5,
        budget=100,
        dataset_name="rich",
        benchmark="b",
        version="1",
    )


_CLASH = dict(dataset_name="clash", benchmark="b", version="1")
_REFUSED = r"(?s)(?=.*\[Dataset\.to_dict\])(?=.*data_cache\.remove\('b', '1', 'clash'\))"


def _from_samplers(seed):
    return Dataset.from_samplers(_GT, _samplers(), n_samples=6, seed=seed, **_CLASH)


def _with_nan():
    return Dataset(np.where(_X2 > 0.5, np.nan, _X2), _lib2(), y=_Y2, **_CLASH)


def _same_object(make):
    ds = make()
    return ds, ds


def _with_list_aux():
    ds = _ds(**_CLASH)
    ds.aux_data["points"] = DataSplit(arrays={"X": [[1.0, 2.0]]})
    return ds


class TestSerialization:
    @pytest.mark.parametrize(
        "as_path, change",
        [(False, {}), (True, {}), (False, {"ground_truth": None, "ground_truth_constants": None}),
         (False, {"ranking_function": "bed"})],
        ids=["dict", "json-path", "no-ground-truth", "bed"],
    )  # fmt: skip
    def test_round_trip(self, tmp_path, as_path, change):
        """from_dict(to_dict()) gives the same dict and arrays. (clause)"""
        ds = _rich()
        ds.aux_data["later"] = DataSplit(arrays={"X": np.full((1, 2), 4.0)})
        d = json.loads(json.dumps(ds.to_dict()))
        assert d["ground_truth_constants"] == [Constant("C_0", value=1.0).to_dict()]
        d.update(change)
        if as_path:
            (tmp_path / "ds.json").write_text(json.dumps(d))
        restored = Dataset.from_dict(tmp_path / "ds.json" if as_path else d)
        assert restored.to_dict() == d
        np.testing.assert_array_equal(restored.X, ds.X)
        np.testing.assert_array_equal(restored.y, ds.y)
        np.testing.assert_array_equal(restored.test_X, ds.test_X)
        np.testing.assert_array_equal(restored.aux_data["extra"].arrays["z"], np.arange(2.0))
        np.testing.assert_array_equal(restored.aux_data["later"].X, np.full((1, 2), 4.0))

    def test_to_dict_caches_only_source_less_splits(self):
        """to_dict writes splits without a data_source, not the others. (clause)"""
        ds = _sampled(test_X=_X2[:2], test_y=_Y2[:2], dataset_name="src", benchmark="b", version="1")
        ds.data_source = SampleSource(3, 0)
        ds.to_dict()
        assert not data_cache.dataset_path("b", "1", "src").exists()
        assert data_cache.dataset_path("b", "1", "src/test").exists()

    @pytest.mark.parametrize(
        "first, second",
        [
            (lambda: _ds(**_CLASH), lambda first: Dataset(_X2 + 1, _lib2(), y=_Y2 + 2, **_CLASH)),
            (lambda: _sampled(**_CLASH), lambda first: first.resample_inplace(3)),
            (
                lambda: _sampled(test_X=_X2[:2], test_y=_Y2[:2], **_CLASH),
                lambda first: _sampled(test_X=_X2[:2] + 5, test_y=_Y2[:2] + 10, **_CLASH),
            ),
            (lambda: _from_samplers(0), lambda first: _from_samplers(5)),
            (lambda: _ds(**_CLASH), lambda first: Dataset(_X2, _lib2(), ranking_function="bed", **_CLASH)),
            (
                lambda: _sampled(test_X=_X2[:2], test_y=_Y2[:2], **_CLASH),
                lambda first: first.resample_test(2, seed=0, dataset_name="clash"),
            ),
            (
                lambda: Dataset(np.arange(6.0).reshape(3, 2), _lib2(), y=np.ones(3), **_CLASH),
                lambda first: Dataset(
                    np.arange(6.0, dtype=np.float32).reshape(3, 2), _lib2(), y=np.ones(3, dtype=np.float32), **_CLASH
                ),
            ),
        ],
        ids=[
            "other-dataset",
            "changed-unseeded",
            "test-split-differs",
            "sourced-split-differs",
            "other-array-names",
            "resample-test-own-name",
            "other-dtype",
        ],
    )
    def test_to_dict_refuses_other_cached_data(self, first, second):
        """to_dict never replaces cached data: other data raises. (clause)"""
        ds = first()
        X = ds.X.copy()
        d = ds.to_dict()
        Dataset.from_dict(d)  # also caches source-backed splits
        with pytest.raises(ValueError, match=_REFUSED):
            second(ds).to_dict()
        np.testing.assert_array_equal(Dataset.from_dict(d).X, X)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: _same_object(lambda: _ds(**_CLASH)),
            lambda: (_ds(**_CLASH), _ds(**_CLASH)),
            lambda: (_with_nan(), _with_nan()),
            lambda: _same_object(_with_list_aux),
        ],
        ids=["same-object", "equal-copy", "nan-values", "aux-list-values"],
    )
    def test_to_dict_accepts_identical_cached_data(self, make):
        """Saving the same data again is accepted; NaN equals NaN. (implied)"""
        # aux-list-values (regression): aux arrays given as lists crashed the second save
        a, b = make()
        assert b.to_dict() == a.to_dict()

    @pytest.mark.parametrize(
        "first, second, missing",
        [
            (dict(test_X=_X2[:2], test_y=_Y2[:2]), dict(test_X=_X2[:2] + 5, test_y=_Y2[:2]), "clash"),
            (
                dict(test_X=_X2[:2], test_y=_Y2[:2], aux_data={"extra": {"X": np.ones((2, 2))}}),
                dict(test_X=_X2[:2], test_y=_Y2[:2], aux_data={"extra": {"X": np.zeros((2, 2))}}),
                "clash/test",
            ),
        ],
        ids=["train-missing-test-differs", "test-missing-aux-differs"],
    )
    def test_to_dict_writes_nothing_if_it_raises(self, first, second, missing):
        """If a later split differs, an earlier missing one is not written. (clause)"""
        _sampled(**first, **_CLASH).to_dict()
        path = data_cache.dataset_path("b", "1", missing)
        path.unlink()
        with pytest.raises(ValueError, match=_REFUSED):
            _sampled(**second, **_CLASH).to_dict()
        assert not path.exists()

    @pytest.mark.parametrize(
        "kwargs, match",
        [({"version": "1"}, "benchmark"), ({"benchmark": "b"}, "version")],
        ids=["benchmark", "version"],
    )
    def test_to_dict_requires_benchmark_and_version(self, kwargs, match):
        """to_dict raises ValueError if benchmark or version is None. (clause)"""
        with pytest.raises(ValueError, match=match):
            _ds(**kwargs).to_dict()

    @pytest.mark.parametrize(
        "make, error, match",
        [
            (lambda d: {**d, "format_version": 1}, ValueError, "format_version"),
            (lambda d: {**d, "format_version": 7}, ValueError, "format_version"),
            ("not-cached", FileNotFoundError, None),
            (
                lambda d: json.loads(json.dumps(d).replace("SRToolkit.dataset.sampling", "no_such_module")),
                ImportError,
                "no_such_module",
            ),
            (lambda d: "dataset.zip", ValueError, "share.load"),
            (
                lambda d: {**d, "ground_truth": None, "ground_truth_constants": [Constant("C_0", value=1.0).to_dict()]},
                ValueError,
                "ground_truth",
            ),
            (
                lambda d: {**d, "ground_truth_constants": [Constant("C_5", value=1.0).to_dict()]},
                ValueError,
                "C_5",
            ),
            (
                lambda d: {
                    **{k: v for k, v in d.items() if k not in ("settings", "ranking_resample")},
                    "format_version": 4,
                    "kwargs": {"not_a_setting": 1},
                },
                ValueError,
                "not_a_setting",
            ),
        ],
        ids=[
            "format-1",
            "format-7",
            "not-cached",
            "bad-import",
            "zip",
            "gt-constants-without-gt",
            "gt-constants-misfit",
            "old-kwargs-unknown",
        ],
    )
    def test_from_dict_invalid_raises(self, make, error, match):
        """from_dict raises on bad formats, missing data and bad configs. (clause)"""
        d = _rich().to_dict()
        if make == "not-cached":
            data_cache.remove("b", "1", "rich")
            bad = d
        else:
            bad = make(d)
        with pytest.raises(error, match=match):
            Dataset.from_dict(bad)

    @pytest.mark.parametrize(
        "version, seed_kwargs, resample, make",
        [(2, {"ranking_seed": None}, True, _sampled), (3, {"ranking_seed": None}, True, _sampled),
         (4, {"ranking_seed": None}, True, _sampled), (5, {}, True, _sampled), (3, {}, False, _sampled),
         (3, {}, False, _ds)],
        ids=["2", "3", "4", "5", "3-no-ranking-seed", "3-no-samplers"],
    )  # fmt: skip
    def test_migrates_old_formats(self, version, seed_kwargs, resample, make):
        """Formats 2-5 load with the same objective as the equivalent dataset. (detail)"""
        new = make(
            constant_bounds=(-3, 3),
            max_constants=4,
            max_expr_length=12,
            settings=Settings(minimize={"tol": 1e-3}),
            ranking_resample=resample,
            benchmark="b",
            version="1",
            dataset_name="old",
            budget=50,
        )
        d6 = new.to_dict()
        d5 = {**{k: v for k, v in d6.items() if k != "budget"}, "format_version": 5, "max_evaluations": 50}
        kwargs = {"tol": 1e-3, **seed_kwargs}
        if version == 5:
            old = d5
        elif version == 4:
            old = {k: v for k, v in d5.items() if k not in ("settings", "ranking_resample")}
            old.update(format_version=4, kwargs=kwargs)
        else:
            bk = d5["background_knowledge"]
            old = {k: v for k, v in d5.items()
                   if k not in ("settings", "ranking_resample", "background_knowledge", "required_constraints",
                                "ground_truth_constants")}  # fmt: skip
            kwargs.update(constant_bounds=[-3, 3], max_constants=4, max_expr_length=12)
            old.update(format_version=version, kwargs=kwargs, symbol_library=bk["symbol_library"],
                       samplers=bk["samplers"])  # fmt: skip
            if version == 2:
                old.pop("test"), old.pop("aux")
        restored = Dataset.from_dict(old)
        assert restored.to_dict() == d6
        np.testing.assert_array_equal(restored.X, new.X)  # also arrays from the cache, without samplers

    def test_from_dict_reads_max_evaluations(self):
        """In format 5 a negative max_evaluations is no limit and 0 is invalid. (clause)"""
        old = {**{k: v for k, v in _rich().to_dict().items() if k != "budget"}, "format_version": 5}
        assert Dataset.from_dict({**old, "max_evaluations": -1}).budget == Budget()
        with pytest.raises(ValueError, match="proposed"):
            Dataset.from_dict({**old, "max_evaluations": 0})

    def test_v3_cache_loads_without_drift(self, tmp_path, monkeypatch):
        """A real format-3 file and cache load and re-save without warnings. (detail)"""
        # the only real-file oracle: the golden v3 config and cache saved by an older release
        shutil.copytree(_GOLDEN / "cache", tmp_path / "cache")
        monkeypatch.setattr("SRToolkit.dataset.data_cache.data_root", lambda: tmp_path / "cache")
        cached_X = np.load(tmp_path / "cache" / "golden_bench" / "1_0_0" / "ds.npz")["X"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            ds = Dataset.from_dict(_v3_config())
            restored = Dataset.from_dict(ds.to_dict())
        np.testing.assert_array_equal(ds.X, cached_X)
        np.testing.assert_array_equal(restored.X, cached_X)

    def test_dataset_names_with_separators_do_not_collide(self):
        """A dataset "ds__test" does not overwrite the test split of "ds". (regression)"""
        ds = _ds(test_X=_X2[:2] + 1, test_y=_Y2[:2], dataset_name="ds", benchmark="b", version="1")
        other = Dataset(np.full((2, 2), 5.0), _lib2(), y=np.zeros(2), dataset_name="ds__test", benchmark="b",
                        version="1")  # fmt: skip
        d, other_d = ds.to_dict(), other.to_dict()
        np.testing.assert_array_equal(Dataset.from_dict(d).test_X, _X2[:2] + 1)
        np.testing.assert_array_equal(Dataset.from_dict(other_d).X, np.full((2, 2), 5.0))

    @pytest.mark.parametrize("given, saved", [("z = x + y", "z = x + y"), (None, None)], ids=["given", "derived"])
    def test_to_dict_saves_given_equation_only(self, given, saved):
        """original_equation is saved as given; None when derived. (detail)"""
        ds = _ds(original_equation=given, benchmark="b", version="1")
        assert ds.to_dict()["original_equation"] == saved

    def test_to_dict_format6_keys(self):
        """The format 6 key list. (detail)"""
        # golden: the key list is the format decision itself
        assert set(_ds(benchmark="b", version="1").to_dict()) == {
            "format_version", "dataset_name", "benchmark", "version", "ranking_function", "budget",
            "success_threshold", "original_equation", "seed", "dataset_metadata", "settings",
            "ranking_resample", "ground_truth", "ground_truth_constants", "arrays", "data_source", "test", "aux",
            "background_knowledge", "required_constraints",
        }  # fmt: skip

    @pytest.mark.parametrize("method", ["to_dict", "refresh"])
    def test_invalid_aux_key_added_later_raises_on_save(self, method):
        """An invalid aux key added after construction raises when saved. (detail)"""
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0, benchmark="b", version="1")
        ds.aux_data["a/b"] = DataSplit(arrays={"X": np.zeros((2, 2))})
        with pytest.raises(ValueError, match="a/b"):
            getattr(ds, method)()

    def test_resample_inplace_then_save_raises(self):
        """Saving after a seeded resample_inplace refuses the old data. (regression)"""
        # The old code saved only the new SampleSource, so from_dict reloaded the old cached rows.
        ds = _sampled(**_CLASH)
        ds.to_dict()
        ds.resample_inplace(3, seed=1)
        with pytest.raises(ValueError, match=_REFUSED):
            ds.to_dict()


# --------------------------------------------------------------------------------------------- #
# from_samplers
# --------------------------------------------------------------------------------------------- #
class TestFromSamplers:
    def test_from_samplers_seeded(self):
        """Seeded: X = resample(n, seed), test = resample(n_test, seed+1). (detail)"""
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=100, seed=0, n_test=20)
        np.testing.assert_allclose(ds.y, ds.X[:, 0] + ds.X[:, 1])
        assert ((0 <= ds.X[:, 0]) & (ds.X[:, 0] <= 1) & (2 <= ds.X[:, 1]) & (ds.X[:, 1] <= 3)).all()
        np.testing.assert_array_equal(ds.X, ds.resample(100, 0)[0])
        np.testing.assert_array_equal(ds.test_X, ds.resample(20, 1)[0])
        np.testing.assert_allclose(ds.test_y, ds.test_X[:, 0] + ds.test_X[:, 1])
        assert ds.data_source.to_dict() == SampleSource(100, 0).to_dict()
        assert ds.test.data_source.to_dict() == SampleSource(20, 1).to_dict()

    def test_from_samplers_defaults(self):
        """Defaults: 10000 rows, "rmse", "unnamed", no resampling. (clause)"""
        ds = Dataset.from_samplers(_GT, _samplers(), seed=0)
        assert (ds.X.shape, ds.ranking_function, ds.dataset_name, ds.ranking_resample) == (
            (10000, 2), "rmse", "unnamed", False,
        )  # fmt: skip

    def test_from_samplers_unseeded_has_no_source(self):
        """Unseeded: no data_source on train or test; arrays are saved. (clause)"""
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=5, n_test=3, benchmark="b", version="1")
        assert (ds.data_source, ds.test.data_source) == (None, None)
        restored = Dataset.from_dict(ds.to_dict())
        np.testing.assert_array_equal(restored.X, ds.X)
        np.testing.assert_array_equal(restored.test_X, ds.test_X)

    @pytest.mark.parametrize(
        "samplers, gt, kwargs, expected_library",
        [
            (_samplers(), _GT, {}, _lib2()),
            ({"X_1": UniformSampling(2, 3), "X_0": UniformSampling(0, 1)}, _GT, {}, _lib2()),
            (_samplers(), Expression(_GT, _lib_pm()), {}, _lib_pm()),
            (_samplers(), _GT, {"symbol_library": _lib_pm()}, _lib_pm()),
        ],
        ids=["list", "mapping", "expression-library", "explicit-library"],
    )
    def test_from_samplers_library_and_samplers(self, samplers, gt, kwargs, expected_library):
        """Samplers list or mapping; library given, Expression's or default. (clause)"""
        ds = Dataset.from_samplers(gt, samplers, n_samples=5, seed=0, **kwargs)
        reference = Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0)
        np.testing.assert_array_equal(ds.X, reference.X)
        assert ds.symbol_library.to_dict() == expected_library.to_dict()

    def test_from_samplers_forwards_arguments(self):
        """Other arguments pass through; seed is the draw seed only. (clause)"""
        args = dict(
            max_constants=3, success_threshold=0.1, original_equation="z = a + b", budget=50,
            dataset_name="fs", description="Toy", settings=Settings(minimize={"tol": 1e-3}),
            dataset_metadata={"citation": "x"}, variables={"X_0": VariableInfo("a")}, target=VariableInfo("F"),
            named_constants={"pi": VariableInfo("circle constant")}, constant_bounds=(-2, 2),
            default_constant=Constant(prior=UniformSampling(-1, 1), bounds=(-2, 2)), reference_grammar=_grammar(),
            max_expr_length=12, required_constraints=[NoNesting("sin")], advisory_constraints=[MaxTreeDepth(4)],
            ranking_resample=True,
        )  # fmt: skip
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=4, **args)
        direct = Dataset(ds.X, _lib2(), y=ds.y, ground_truth=_GT, samplers=_samplers(), **args)
        assert ds.background_knowledge.to_dict() == direct.background_knowledge.to_dict()
        assert _multiset(ds.required_constraints) == _multiset(direct.required_constraints)
        assert str(ds) == str(direct)
        assert (ds.budget, ds.dataset_name, ds.seed) == (Budget(proposed=50), "fs", None)
        assert (ds.dataset_metadata, ds.ranking_resample) == ({"citation": "x"}, True)
        # unseeded: the test split is drawn unseeded too
        bed = Dataset.from_samplers(_GT, _samplers(), n_samples=5, n_test=3, ranking_function="bed")
        assert (bed.y, bed.test_y, bed.test_X.shape) == (None, None, (3, 2))

    def test_from_samplers_test_samplers(self):
        """test_samplers: test split drawn from them, seed + 1, saved. (clause)"""
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=10, seed=0, n_test=4, test_samplers=_WIDE,
                                   benchmark="b", version="1")  # fmt: skip
        np.testing.assert_array_equal(ds.X, ds.resample(10, 0)[0])
        np.testing.assert_array_equal(ds.test_X, ds.resample(4, 1, samplers=_WIDE)[0])  # detail: seed + 1
        assert ds.test.data_source.to_dict() == SampleSource(4, 1, _WIDE).to_dict()
        np.testing.assert_array_equal(Dataset.from_dict(ds.to_dict()).test_X, ds.test_X)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"samplers": []}, "samplers"),
            ({"ground_truth": Expression(["C_0", "*", "X_0"], _lib2(), [Constant("C_0", value=1.0)])}, "C_0"),
            ({"budget": 0}, "proposed"),
            ({"test_samplers": _WIDE}, "n_test"),
        ],
        ids=["empty", "unfixed-constant", "zero-budget", "test-samplers-without-n-test"],
    )
    def test_from_samplers_invalid_raises(self, kwargs, match):
        """Empty samplers, uncomputable y or a bad argument raise. (clause)"""
        args = {"ground_truth": _GT, "samplers": _samplers(), **kwargs}
        with pytest.raises(ValueError, match=match):
            Dataset.from_samplers(n_samples=5, seed=0, **args)

    @pytest.mark.parametrize("test_samplers", [[], [(5, 10)]], ids=["empty", "wrong-count"])
    def test_from_samplers_invalid_test_samplers_raise(self, test_samplers):
        """Invalid test_samplers raise ValueError naming test_samplers. (implied)"""
        with pytest.raises(ValueError, match="test_samplers"):
            Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0, n_test=3, test_samplers=test_samplers)

    def test_from_samplers_requires_samplers(self):
        """samplers is required: omitting it is a TypeError. (clause)"""
        with pytest.raises(TypeError, match="samplers"):
            Dataset.from_samplers(_GT)


# --------------------------------------------------------------------------------------------- #
# refresh
# --------------------------------------------------------------------------------------------- #
class TestRefresh:
    def test_refresh_regenerates_source_splits(self):
        """refresh reproduces seeded data, overwriting the cache. (clause)"""
        ds = Dataset.from_samplers(
            _GT, _samplers(), n_samples=5, seed=0, n_test=3, benchmark="b", version="1", dataset_name="r"
        )
        ds.aux_data["extra"] = DataSplit(arrays={"X": np.ones((2, 2))})
        ds.aux_data["drawn"] = DataSplit(arrays={"X": np.ones((4, 2))}, data_source=SampleSource(4, 7))
        d = ds.to_dict()
        loaded = Dataset.from_dict(d)  # "drawn" is not cached: generated from its source
        drawn = ds.resample(4, 7)[0]
        np.testing.assert_array_equal(loaded.aux_data["drawn"].X, drawn)
        train, aux = data_cache.dataset_path("b", "1", "r"), data_cache.dataset_path("b", "1", "r/aux/drawn")
        np.savez(train, X=np.zeros((5, 2)), y=np.zeros(5))  # corrupted cache files
        np.savez(aux, X=np.zeros((4, 2)), y=np.zeros(4))
        loaded.refresh()
        np.testing.assert_array_equal(loaded.X, ds.X)
        np.testing.assert_array_equal(loaded.test_X, ds.test_X)
        np.testing.assert_array_equal(np.load(train)["X"], ds.X)
        np.testing.assert_array_equal(np.load(aux)["X"], drawn)  # listed after a source-less split
        assert data_cache.dataset_path("b", "1", "r/aux/extra").exists()

    def test_refresh_checks_source_less_splits_first(self):
        """Other cached data for a source-less split raises before writing. (clause)"""
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0, **_CLASH)
        ds.aux_data["extra"] = DataSplit(arrays={"X": np.ones((2, 2))})
        ds.to_dict()
        train, aux = data_cache.dataset_path("b", "1", "clash"), data_cache.dataset_path("b", "1", "clash/aux/extra")
        np.savez(train, X=np.zeros((5, 2)), y=np.zeros(5))
        np.savez(aux, X=np.zeros((2, 2)))
        with pytest.raises(ValueError, match=r"(?s)(?=.*\[Dataset\.refresh\])(?=.*data_cache\.remove)"):
            ds.refresh()
        np.testing.assert_array_equal(np.load(train)["X"], np.zeros((5, 2)))  # not regenerated

    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: _ds(benchmark="b", version="1"), "data_source"),
            (
                lambda: _sampled(
                    benchmark="b",
                    version="1",
                    aux_data={"a": DataSplit(arrays={"X": np.zeros((3, 2))}, data_source=SampleSource(3, 0))},
                ),
                "data_source",
            ),  # fmt: skip
            (lambda: Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0, version="1"), "benchmark"),
            (lambda: Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0, benchmark="b"), "version"),
        ],
        ids=["no-source", "aux-source-only", "no-benchmark", "no-version"],
    )
    def test_refresh_invalid_raises(self, make, match):
        """refresh needs a train data_source, benchmark and version. (clause)"""
        with pytest.raises(ValueError, match=match):
            make().refresh()


# --------------------------------------------------------------------------------------------- #
# replace
# --------------------------------------------------------------------------------------------- #
class TestReplace:
    def test_replace_changes_only_given_values(self):
        """Given arguments change, None included; everything else and the original are kept. (clause)"""
        ds = _sampled(success_threshold=0.5, budget=10, seed=3, test_X=_X2 + 1, test_y=_Y2 + 2, max_constants=2,
                      ranking_resample=True, description="Toy", dataset_metadata={"a": 1}, aux_data={"extra": {"X": _X2}},
                      settings=Settings(minimize={"tol": 0.001}), benchmark="replace_kept", version="1.0.0")  # fmt: skip
        before = ds.to_dict()
        settings = Settings(estimation={"num_starts": 2})
        new = ds.replace(budget=7, settings=settings)
        changes = {"budget": Budget(proposed=7).to_dict(), "settings": settings.to_dict()}
        assert new.to_dict() == {**before, **changes}
        for split in ("X", "y", "test_X", "test_y"):
            np.testing.assert_array_equal(getattr(new, split), getattr(ds, split))
        assert ds.to_dict() == before
        unlimited = ds.replace(budget=None, success_threshold=None)
        assert (unlimited.budget, unlimited.success_threshold) == (Budget(), None)

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({"ranking_function": "bed"}, None),
            ({"ranking_function": "bed", "success_threshold": 2}, 2.0),
            ({"ranking_function": "rmse"}, 0.5),
            ({"ranking_function": "SRToolkit.evaluation.ranking.RMSERanking"}, 0.5),
        ],
        ids=["other", "other-given", "same", "same-by-path"],
    )
    def test_replace_threshold_follows_the_ranking(self, kwargs, expected):
        """Another ranking resets the threshold unless one is given. (clause)"""
        new = _ds(success_threshold=0.5).replace(**kwargs)
        assert (new.ranking_function, new.success_threshold) == (kwargs["ranking_function"], expected)

    def test_replace_copy_is_independent(self):
        """New data, aux entries and metadata of the copy do not reach the original. (clause)"""
        ds = Dataset.from_samplers(_GT, _samplers(), n_samples=5, seed=0, dataset_metadata={"a": 1})
        X, source = ds.X.copy(), ds.data_source
        new = ds.replace(budget=5)
        assert new.data_source is source is not None
        new.X = new.X + 1
        new.aux_data["extra"] = DataSplit({"X": X})
        new.dataset_metadata["b"] = 2
        np.testing.assert_array_equal(ds.X, X)
        assert (ds.data_source, ds.aux_data, ds.dataset_metadata) == (source, {}, {"a": 1})

    def test_replace_copy_refresh_keeps_the_original(self):
        """Refreshing a BED copy keeps y in the shared cache and in the original's splits. (regression)"""
        # Regression: the copy regenerated the shared files without y, and shared the test split object.
        kwargs = dict(n_samples=5, n_test=4, seed=0, benchmark="replace_refresh", version="1.0.0")
        ds = Dataset.from_samplers(_GT, _samplers(), **kwargs)
        config, test_y = ds.to_dict(), ds.test_y.copy()
        new = ds.replace(ranking_function="bed")
        new.refresh()
        for dataset in (ds, Dataset.from_dict(config)):
            np.testing.assert_array_equal(dataset.test_y, test_y)
            np.testing.assert_array_equal(dataset.y, new.y)
        data_cache.remove("replace_refresh")  # the copy's config is the first to be loaded
        Dataset.from_dict(new.to_dict())
        np.testing.assert_array_equal(Dataset.from_dict(config).test_y, test_y)

    @pytest.mark.parametrize("old, new", [("rmse", "bed"), ("bed", "rmse")])
    def test_replace_copy_works_as_any_dataset(self, tmp_path, old, new):
        """A copy can be shared, extended to a straight run's result and switched back; the original is kept. (implied)"""
        kwargs = dict(
            n_samples=12, n_test=4, seed=0, budget=6, success_threshold=-1.0, benchmark="replace_use", version="1"
        )
        ds = Dataset.from_samplers(["X_0", "*", "X_1"], _samplers(), ranking_function=old, **kwargs)
        config = ds.to_dict()
        copied = ds.replace(ranking_function=new, success_threshold=-1.0)
        share.save(copied, str(tmp_path / "d.zip"))
        data_cache.remove("replace_use")
        loaded = share.load(str(tmp_path / "d.zip"))
        assert loaded.to_dict() == copied.to_dict()
        for split in ("X", "y", "test_X", "test_y"):
            np.testing.assert_array_equal(getattr(loaded, split), getattr(copied, split))
            np.testing.assert_array_equal(getattr(copied.replace(ranking_function=old), split), getattr(ds, split))
        first = copied.evaluate_approach(
            SteppedApproach(), 1, initial_seed=0, verbose=False, checkpoint_dir=tmp_path, keep_checkpoint=True
        )[0]
        extended = copied.extend_run(SteppedApproach(), first.checkpoint["path"], budget=12)[0]
        straight = copied.replace(budget=12).evaluate_approach(SteppedApproach(), 1, initial_seed=0, verbose=False)[0]
        assert (extended.ranking, extended.evaluation_calls) == (new, straight.evaluation_calls)
        assert extended.min_error == straight.min_error
        assert ds.to_dict() == config

    def test_replace_with_bed_runs_and_round_trips(self):
        """A copy ranked by BED scores the truth as a success, also after saving and loading. (clause)"""
        ds = _sampled(success_threshold=1e-30, benchmark="replace", version="1.0.0")
        ds.to_dict()  # caches the data of the original under the same name
        new = ds.replace(ranking_function="bed")
        for dataset in (new, Dataset.from_dict(new.to_dict())):
            evaluator = dataset.create_evaluator()
            assert evaluator.evaluate_expr(ds.ground_truth).error < evaluator.success_threshold

    def test_replace_computes_missing_targets(self):
        """A ranking that needs targets gets them from the ground truth, or keeps the given y. (clause)"""
        ds = _sampled(ranking_function="bed", y=None)
        assert ds.y is None
        np.testing.assert_allclose(ds.replace(ranking_function="rmse").y, _X2[:, 0] + _X2[:, 1])
        # Regression: the test split got none, so runs were not scored on it.
        drawn = Dataset.from_samplers(_GT, _samplers(), n_samples=5, n_test=4, seed=0, ranking_function="bed")
        rmse = drawn.replace(ranking_function="rmse")
        assert drawn.test_y is None
        np.testing.assert_allclose(rmse.test_y, rmse.test_X[:, 0] + rmse.test_X[:, 1])
        assert _run_once(rmse, _GT).augmentations["test_rmse"]["best_value"] == pytest.approx(0, abs=1e-12)
        no_truth = _ds(ranking_function="bed", ground_truth=None)
        np.testing.assert_array_equal(no_truth.replace(ranking_function="rmse").y, _Y2)

    @pytest.mark.parametrize(
        "ds_kwargs, kwargs, error, match",
        [
            ({}, {"ranking_function": "nope"}, ValueError, "nope"),
            ({}, {"ranking_function": "no_such_module.Ranking"}, ImportError, "no_such_module.Ranking"),
            (
                {"ranking_function": "bed", "y": None, "ground_truth": None},
                {"ranking_function": "rmse"},
                ValueError,
                "targets",
            ),
            ({"ground_truth": None}, {"ranking_function": f"{__name__}._NeedsTruth"}, ValueError, "ground truth"),
            ({}, {"success_threshold": True}, TypeError, "success_threshold"),
            ({}, {"budget": "many"}, TypeError, "int or None"),
            ({}, {"settings": {"estimation": {}}}, TypeError, "settings"),
            ({}, {"settings": None}, TypeError, "settings"),
            ({}, {"settings": Settings(evaluator={"max_constants": 2})}, ValueError, "max_constants"),
        ],
        ids=[
            "unknown",
            "import",
            "no-targets",
            "no-truth",
            "threshold",
            "budget",
            "settings-dict",
            "settings-none",
            "limits",
        ],
    )
    def test_replace_invalid_raises(self, ds_kwargs, kwargs, error, match):
        """Unknown ranking, missing targets, bad threshold, budget or settings. (clause)"""
        with pytest.raises(error, match=match):
            _ds(**ds_kwargs).replace(**kwargs)
