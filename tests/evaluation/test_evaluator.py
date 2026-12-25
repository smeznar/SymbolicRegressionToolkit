import dataclasses
import gc
import logging
import math
import os
import random
import re
import shutil
import signal
import sqlite3
import threading
import warnings
import weakref
from contextlib import contextmanager, nullcontext
from unittest.mock import ANY, patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import SignalAfter, SteppedApproach, infix_expressions, result_answers, result_dict, send_signal

from SRToolkit.dataset.background_knowledge import BackgroundKnowledge, VariableInfo
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.evaluation import model_store
from SRToolkit.evaluation.callbacks import (
    BestExpressionFound,
    Callback,
    CallbackDispatcher,
    EarlyStoppingCallback,
    ExprEvaluated,
)
from SRToolkit.evaluation.evaluator import Evaluator, evaluate_metric
from SRToolkit.evaluation.model_store import ModelStore
from SRToolkit.evaluation.parameter_estimator import ScipyMinimize
from SRToolkit.evaluation.ranking import RankingFunction, RankingResult, RMSERanking
from SRToolkit.evaluation.results import Results
from SRToolkit.utils.expression import Expression, canonicalise
from SRToolkit.utils.expression_constraints import (
    ExpressionConstraint,
    MaxConstants,
    MaxTreeDepth,
    MaxTreeSize,
    OutputBounds,
    RequiredVariables,
)
from SRToolkit.utils.expression_simplifier import DefaultRules, fold, simplify
from SRToolkit.utils.expression_tree import ExpressionParseError, tokens_to_tree
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.grammar import Grammar, MaxDepth, MaxNodes
from SRToolkit.utils.settings import Settings, SettingsSection
from SRToolkit.utils.symbol_library import LEAF, SymbolLibrary
from SRToolkit.utils.types import Budget, CheckResult

# ── Shared data ────────────────────────────────────────────────────────────────

_X = np.array([[1.0, 2.0], [8.0, 4.0], [5.0, 4.0], [7.0, 9.0]])
_y = np.array([3.0, 0.0, 3.0, 11.0])  # y = 2*X_1 - X_0; optimal: ["C","*","X_1","-","X_0"]
_EXACT = ["C", "*", "X_1", "-", "X_0"]  # fits _y exactly with C = 2
_INF = float("inf")
_NINE_CONSTANTS = ["C"] + ["+", "C"] * 8
_STD_Y = math.sqrt(16.6875)  # best constant fit to _y: mean 4.25, squared deviations sum 66.75, /4

_X_BED = np.random.default_rng(0).random((20, 2)) - 0.5
_LIB_BED = SymbolLibrary.default_symbols(2)
_LIB1 = lambda: SymbolLibrary.default_symbols(1)  # noqa: E731
_LIB2 = lambda: SymbolLibrary.default_symbols(2)  # noqa: E731
_X1 = _X[:, :1]

_X3 = np.array([[1.0], [2.0], [3.0]])
_y3 = 2 * _X3[:, 0]
_y3_affine = 2 * _X3[:, 0] + 2  # fitted by C_0*X_0 + C_0 with C_0 = 2
_RMS_X = math.sqrt(14 / 3)  # root mean square of _X3, 2.1602
_CX0 = ["C", "*", "X_0"]
_E = ["C_0", "*", "X_0"]
_BOUNDED_E = Expression(_E, free_constants=[Constant("C_0", bounds=(0.0, 1.0))])
_MIXED = ["C", "*", "X_0", "+", "C_0", "*", "X_1", "+", "C", "*", "C_0"]  # parameters C, C_0, C
_OUT_OF_BOUNDS = Constant("C_0", value=9.0)  # outside the default bounds (-5, 5)

# Models 0 (X_0), 1 (C*X_0, error ~0), a hit, 2 (invalid), 3 (X_0+C), a hit: trace [0, 1, 0, 2, 3, 1].
_CX = np.array([[1.0], [2.0], [3.0]])
_CY = 2 * _CX[:, 0]
_CALLS = [["X_0"], ["C", "*", "X_0"], ["X_0"], ["X_0", "X_0"], ["X_0", "+", "C"], ["C", "*", "X_0"]]
_SCORED = []  # one entry per expression scored by a _CountingRMSE
_CHECK_LOG = []  # "<label>.<stage>" per check of a _LogCheck, "score" per score of a _LoggingRMSE

# Exact ties in top_models: X_0*X_1 and X_1*X_0 (same error, same length); X_0 and X_0+X_0-X_0
# (same error, lengths 1 and 5). "X_0 +" is invalid (error inf). Two cache hits.
_TIE_CALLS = [
    ["X_0"],
    ["X_1"],
    ["X_0"],
    ["X_0", "+"],
    ["X_0", "*", "X_1"],
    ["X_1", "*", "X_0"],
    ["X_0", "+", "X_0", "-", "X_0"],
    ["C"],
    ["X_1"],
    ["C", "*", "X_1", "-", "X_0"],
]

_LOGGER = "SRToolkit.evaluation.evaluator"
_GT_A = Constant("C_0", value=1.0, fixed=True)
_GT_B = Constant("C_1", value=2.0, fixed=True)
_GT_TOKENS = ["C_0", "*", "X_0", "+", "C_1"]


# ── Helpers ────────────────────────────────────────────────────────────────────


class PanicException(BaseException):
    """Stands in for pyo3's PanicException, which egglog raises on a Rust panic."""


def _make_se(**kwargs):
    defaults = dict(seed=42, success_threshold=-1)
    defaults.update(kwargs)
    return Evaluator(_X, _y, **defaults)


def _ev(**kwargs):
    # An evaluator on _X, _y with an explicit two-variable library and no success threshold.
    args = dict(symbol_library=SymbolLibrary.default_symbols(2), seed=0, success_threshold=-1)
    args.update(kwargs)
    return Evaluator(_X, args.pop("y", _y), **args)


def _fix(label, value):
    return Constant(label=label, value=value, fixed=True)


def _spec_se(**kwargs):
    return Evaluator(_X3, _y3, symbol_library=SymbolLibrary.default_symbols(1), seed=0, success_threshold=-1, **kwargs)


def _bounded_se(calls, X=_X3, y=_y3, stop=True, **kwargs):
    # A run on y = 2*x whose constants are held in [0, 1], stopped after the calls. The RMSE of c*x is
    # |c - 2| * _RMS_X, so the search ends at c = 1 and c = 2, outside the bounds, is exact.
    se = Evaluator(X, y, seed=0, constant_bounds=(0.0, 1.0), **kwargs)
    for expr in calls:
        se.evaluate_expr(expr)
    if stop:
        se.stop("done")
    return se


def _canon_se(lib=None, **kwargs):
    lib = SymbolLibrary.default_symbols(1) if lib is None else lib
    return Evaluator(_X3, _y3_affine, symbol_library=lib, seed=0, success_threshold=-1, **kwargs)


def _labels(model):
    return None if model.free_constants is None else [c.label for c in model.free_constants]


def _rounded(parameters):
    return None if parameters is None else np.round(parameters, 6).tolist()


def _file_bytes(path):
    return path.read_bytes() if path.exists() else None


@contextmanager
def _no_user_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


def _log_messages(caplog):
    return [r.getMessage() for r in caplog.records if r.name == _LOGGER]


def _raising_metric(predict, X, y):
    raise RuntimeError("boom")


def _max_abs_residual(predict, X, y):
    return float(np.max(np.abs(predict(X) - y)))


def _violation(constraint, stage, message, amount):
    return CheckResult(
        passed=False, message=message, amount=amount, implemented=True, constraint=constraint, stage=stage
    )


def _raised(constraint, stage, error="RuntimeError: boom"):
    # The recorded result of a check that raised.
    return CheckResult(
        passed=False,
        message=f"raised {error}",
        amount=_INF,
        constraint=constraint,
        stage=stage,
        error=error,
    )


def _fit_ranking():
    """Scores every expression 0.1 with fitted constant 2.0 and some ranking data."""
    return _FixedRanking(RankingResult(score=0.1, parameters=np.array([2.0]), extra={"k": 1}))


def _u_library():
    """``u`` is a named constant 10, so ``u - X_0`` and ``u- X_0`` (unary minus) both join to "u-X_0"."""
    lib = SymbolLibrary.from_symbol_list(["-", "u-"], 1)
    lib.add_symbol("u", "lit", 5, "10.0")
    return lib


def _lib_pmc():
    return SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)


def _task_parts(**kwargs):
    # The parts of a task's background knowledge, as Evaluator takes them (flat).
    parts = dict(
        advisory_constraints=[MaxTreeDepth(4)],
        description="Toy task",
        variables={"X_0": VariableInfo("x", "position")},
        target=VariableInfo("F"),
    )
    parts.update(kwargs)
    return parts


def _bk_from_parts(lib, advisory_constraints=(), constant_bounds=(-5.0, 5.0), **parts):
    return BackgroundKnowledge(lib, constraints=advisory_constraints, constant_bounds=constant_bounds, **parts)


# ── Rankings, constraints and callbacks used by the tests ──────────────────────


class _SetupRecordingRanking(RankingFunction):
    """Records the task facts, settings and seed its setup receives; scores every expression 0."""

    name = "setup_recording"

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        self.ground_truth = ground_truth
        self.background_knowledge = background_knowledge
        self.settings = settings
        self.seed = seed

    def score(self, expr):
        return RankingResult(score=0.0)


class _FixedRanking(RankingFunction):
    """Returns a fixed RankingResult, or raises if it is an exception."""

    name = "fixed"

    def __init__(self, outcome):
        self.outcome = outcome

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        pass

    def score(self, expr):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class _ScriptedRanking(RankingFunction):
    """Gives the next outcome at each score, or raises it if it is an exception."""

    name = "scripted"
    needs_targets = True

    def __init__(self, *outcomes):
        self.outcomes = iter(outcomes)

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        pass

    def score(self, expr):
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _RenamedRMSE(RMSERanking):
    name = "renamed_rmse"


class _CountingRanking(RankingFunction):
    name = "counting"

    def __init__(self):
        self.calls = 0

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        pass

    def score(self, expr):
        self.calls += 1
        return RankingResult(score=0.5, parameters=np.array([2.0]), extra={"k": 1})


class _ExprRecordingRanking(RMSERanking):
    """RMSE that records the expressions it is given."""

    def __init__(self):
        super().__init__()
        self.received = []

    def score(self, expr):
        self.received.append(expr)
        return super().score(expr)


class _CountingRMSE(RMSERanking):
    def score(self, expr):
        _SCORED.append(expr)
        return super().score(expr)


class _LoggingRMSE(RMSERanking):
    def score(self, expr):
        _CHECK_LOG.append("score")
        return super().score(expr)


class _OddAmount(ExpressionConstraint):
    """Fails every expression with an amount that cannot be saved."""

    def pre_check(self, expr):
        return CheckResult(passed=False, message="odd", amount=object())


class _LogCheck(ExpressionConstraint):
    """Logs each check it runs to _CHECK_LOG; passes or fails each stage as told."""

    def __init__(self, label, pre_ok=True, post_ok=True):
        self.label, self.pre_ok, self.post_ok = label, pre_ok, post_ok

    def pre_check(self, expr):
        _CHECK_LOG.append(f"{self.label}.pre")
        return CheckResult(passed=self.pre_ok, message="no")

    def post_check(self, model):
        _CHECK_LOG.append(f"{self.label}.post")
        return CheckResult(passed=self.post_ok, message="no")


class _Boom(ExpressionConstraint):
    def pre_check(self, expr):
        raise RuntimeError("boom")


class _BoomPost(ExpressionConstraint):
    def post_check(self, model):
        raise RuntimeError("boom")


class _BoomAbove(ExpressionConstraint):
    """Its post-check raises for a first parameter above 1.5."""

    def post_check(self, model):
        if model.parameters[0] > 1.5:
            raise RuntimeError("boom")
        return CheckResult()


class _ReturnsBool(ExpressionConstraint):
    def pre_check(self, expr):
        return True


class _Spy(ExpressionConstraint):
    """Records what its checks receive; the lists are shared with the evaluator's shallow copy."""

    def __init__(self):
        self.pre = []
        self.post = []

    def pre_check(self, expr):
        self.pre.append(expr)
        return CheckResult()

    def post_check(self, model):
        self.post.append(model)
        return CheckResult()


class _Unimpl(ExpressionConstraint):
    def pre_check(self, expr):
        return CheckResult(passed=False, implemented=False)

    def post_check(self, model):
        return CheckResult(passed=False, implemented=False)


class _Recorder(Callback):
    def __init__(self):
        self.events = []
        self.best = []

    def on_expr_evaluated(self, event):
        self.events.append(event)

    def on_best_expression(self, event):
        self.best.append(event)


class _StopWith(Callback):
    """Asks to stop with the given values, returned from on_expr_evaluated / on_best_expression."""

    def __init__(self, on_expr=None, on_best=None):
        self.on_expr, self.on_best = on_expr, on_best

    def on_expr_evaluated(self, event):
        return self.on_expr

    def on_best_expression(self, event):
        return self.on_best


class _SkipLog(Callback):
    """Records skip events and returns ``reason`` from on_skip (None: continue)."""

    def __init__(self, reason=None):
        self.skips = []
        self.reason = reason

    def on_skip(self, event):
        self.skips.append(event)
        return self.reason


class _StateLog(Callback):
    def __init__(self, state=None):
        self.log = []
        self.seen = 0
        self.state = state

    def on_expr_evaluated(self, event):
        self.seen += 1
        self.log.append("eval")

    def on_best_expression(self, event):
        self.log.append("best")

    def get_state(self):
        return {"seen": self.seen} if self.state is None else self.state

    def set_state(self, state):
        self.log.append(("set_state", state))
        self.seen = state["seen"]


class _StopOnNextCall(Callback):
    def on_expr_evaluated(self, event):
        return "callback"  # a string stops with that reason


class _ArrayConfig(Callback):
    # A callback whose config holds a tuple and an array, as SRToolkit's encoder saves them.
    def to_dict(self):
        return {**super().to_dict(), "window": (1, 2), "weights": np.array([0.5, 1.5])}


class _SetConfig(Callback):
    # A callback whose config holds a set, which cannot be saved.
    def to_dict(self):
        return {**super().to_dict(), "limit": {1}}


class _UnsaveablePrior(UniformSampling):
    def to_dict(self):
        return {**super().to_dict(), "extra": object()}


@dataclasses.dataclass(frozen=True, eq=False)
class _FingerprintSection(SettingsSection):
    """A custom section, to check that the fingerprint covers every section."""

    name = "custom"
    a: float = 1.0


_NO_THRESHOLD_RANKING = _FixedRanking(RankingResult(score=0.3))  # its default success threshold is None
_FIRST_CALLS = [lambda se: se.evaluate_expr(["X_0"]), lambda se: se.count_skip("rejected")]
_FIRST_CALL_IDS = ["evaluate_expr", "count_skip"]


# ── Checkpoint helpers ─────────────────────────────────────────────────────────


def _ckpt_se(checkpoint=None, **kwargs):
    args = dict(seed=0, success_threshold=-1, ranking_function=_CountingRMSE())
    args.update(kwargs)
    return Evaluator(_CX, _CY, checkpoint=checkpoint, **args)


def _evaluate(se, calls):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # calls after a stop
        for expr in calls:
            se.evaluate_expr(expr)


def _snapshot(se):
    return [m.to_dict() for m in se.models], se.trace()


def _saved_run(path, calls=_CALLS, **kwargs):
    se = _ckpt_se(path, **kwargs)
    _evaluate(se, calls)
    se.close()


def _stepped(path=None, resume=False, signal_after=None, approach=None, **kwargs):
    # One session of a SteppedApproach (batches of 2) run through Approach.run.
    se = _ckpt_se(path, resume=resume, **kwargs)
    approach = approach or SteppedApproach()
    if signal_after is not None:
        se.register_callbacks(SignalAfter(signal_after))
    with se.stop_on_signals():
        approach.run(se, seed=0)
    return se, approach


def _committed(path) -> tuple[int, int]:
    # (models, history rows) visible to a separate connection, i.e. what survives a crash now.
    with sqlite3.connect(path) as con:
        return tuple(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("models", "history"))


def _raise_boom():
    raise RuntimeError("boom")


def _sentinel_handler(signum, frame):
    raise AssertionError("the previous handler was called")


# ── evaluate_metric ────────────────────────────────────────────────────────────


class TestEvaluateMetric:
    @pytest.mark.parametrize(
        "expr, parameters, y, metric, expected",
        [
            (["C", "*", "X_0"], np.array([2.0]), np.array([2.0, 4.0, 7.0]), "mse", 1 / 3),
            (["C", "*", "X_0"], np.array([2.0]), np.array([2.0, 4.0, 7.0]), "rmse", math.sqrt(1 / 3)),
            (["C", "*", "X_0"], np.array([2.0]), np.array([2.0, 4.0, 7.0]), "mae", 1 / 3),
            (["C", "*", "X_0"], np.array([2.0]), np.array([2.0, 4.0, 7.0]), "r2", 105 / 114),
            (["X_0", "+", "X_0"], None, np.array([2.0, 4.0, 6.0]), "mse", 0.0),
            (["C", "*", "X_0"], np.array([2.0]), np.array([2.0, 4.0, 7.0]), _max_abs_residual, 1.0),
        ],
        ids=["mse", "rmse", "mae", "r2", "no-parameters", "callable"],
    )
    def test_evaluate_metric_builtin_values(self, expr, parameters, y, metric, expected):
        """Built-in and callable metrics use the given parameters, no refit. (clause)"""
        # Predictions 2, 4, 6 against 2, 4, 7: residuals 0, 0, 1; mean of y 13/3, total sum of
        # squares 114/9, so R2 = 1 - 1 / (114/9). A refit (C = 31/14) would give other values.
        X = np.array([[1.0], [2.0], [3.0]])
        value = evaluate_metric(expr, parameters, X, y, metric, SymbolLibrary.default_symbols(1))
        assert value == pytest.approx(expected, abs=1e-12)

    def test_evaluate_metric_defaults_to_r2_in_the_given_library(self):
        """metric defaults to r2; tokens are read in symbol_library. (clause)"""
        # x + x predicts 2, 4, 6 against 2, 4, 7: R2 = 1 - 1 / (114/9) = 105/114, as above.
        lib = SymbolLibrary.from_symbol_list(["+"], num_variables=0)
        lib.add_symbol("x", "var", LEAF, "")  # a token the default library does not have
        X = np.array([[1.0], [2.0], [3.0]])
        value = evaluate_metric(["x", "+", "x"], None, X, np.array([2.0, 4.0, 7.0]), symbol_library=lib)
        assert value == pytest.approx(105 / 114, abs=1e-12)

    def test_evaluate_metric_raising_metric_gives_nan(self):
        """A metric that raises gives NaN with a UserWarning. (clause)"""
        X, y = np.array([[1.0], [2.0]]), np.array([1.0, 2.0])
        with pytest.warns(UserWarning):
            value = evaluate_metric(["X_0"], None, X, y, _raising_metric, SymbolLibrary.default_symbols(1))
        assert math.isnan(value)

    @pytest.mark.parametrize(
        "expr, X",
        [
            (["X_0", "/", "X_0"], np.array([[0.0], [1.0]])),
            (["X_0", "/", "(", "X_0", "-", "X_0", ")"], np.array([[1.0], [2.0]])),
            (["exp", "(", "X_0", ")"], np.array([[1000.0], [1000.0]])),
        ],
        ids=["invalid", "divide", "overflow"],
    )
    def test_evaluate_metric_silences_numpy_warnings(self, expr, X):
        """NumPy warnings of the model are silenced; the value is not finite. (detail)"""
        # Decided: get_metric delegates here, so one test covers both. 0/0, x/0 and exp(1000) give nan/inf.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            value = evaluate_metric(expr, None, X, np.array([1.0, 2.0]), "mse", SymbolLibrary.default_symbols(1))
        assert not math.isfinite(value)

    @pytest.mark.parametrize(
        "expr, metric, exc, match",
        [
            (["X_0"], "nope", ValueError, "metric"),
            (["X_0"], 3, TypeError, "metric"),
            ("X_0", "mse", TypeError, None),
            (["X_0", "+"], "mse", ExpressionParseError, None),
        ],
        ids=["unknown-metric", "metric-int", "expr-str", "malformed"],
    )
    def test_evaluate_metric_invalid_input_raises(self, expr, metric, exc, match):
        """Bad metric or expression raises the documented error. (clause)"""
        X, y = np.array([[1.0], [2.0]]), np.array([1.0, 2.0])
        with pytest.raises(exc, match=match):
            evaluate_metric(expr, None, X, y, metric, SymbolLibrary.default_symbols(1))


# ── Evaluator: constructor, attributes, constraints, background knowledge ─────


class TestEvaluator:
    @pytest.mark.parametrize(
        "make_se, threshold, stop_reason",
        [
            (lambda: _ev(success_threshold=None), 1e-7, "success_threshold"),
            (lambda: _ev(success_threshold=-1), -1, None),
            (lambda: _ev(success_threshold=0.5, ranking_function=_FixedRanking(RankingResult(score=0.5))), 0.5, None),
        ],
        ids=["none-uses-ranking-default", "negative-never-reached", "equal-is-not-below"],
    )
    def test_success_threshold_default_negative_and_equal(self, make_se, threshold, stop_reason):
        """None: the ranking's 1e-7; negative: never; equal is not below. (clause)"""
        se = make_se()
        se.evaluate_expr(_EXACT)
        assert (se.success_threshold, se.stop_reason) == (threshold, stop_reason)

    def test_rmse_generates_y_from_ground_truth(self):
        """RMSE without y scores against y generated from ground_truth. (clause)"""
        # X_1*X_1 gives y = 4, 16, 16, 81; X_0 = 1, 8, 5, 7 misses by 3, 8, 11, 74 (squares sum 5670).
        se = _ev(y=None, ground_truth=["X_1", "*", "X_1"])
        assert se.evaluate_expr(["X_1", "*", "X_1"]).error == pytest.approx(0.0, abs=1e-12)
        assert se.evaluate_expr(["X_0"]).error == pytest.approx(math.sqrt(5670 / 4))

    @pytest.mark.parametrize(
        "evaluator_settings, expected_seed", [({}, 7), ({"ranking_seed": 3}, 3)], ids=["seed", "ranking-seed-wins"]
    )
    def test_ranking_setup_gets_task_facts_and_settings(self, evaluator_settings, expected_seed):
        """Setup gets ground truth, bk, settings and seed or ranking_seed. (clause)"""
        specs = [Constant("C_0", value=1.0, fixed=True)]
        settings = Settings(minimize={"max_iter": 3}, evaluator=evaluator_settings)
        ranking = _SetupRecordingRanking()
        gt = Expression(["C_0", "*", "X_0"], free_constants=specs)
        se = Evaluator(_X, _y, ranking_function=ranking, ground_truth=gt, settings=settings, seed=7)
        assert ranking.ground_truth is se.ground_truth
        assert se.ground_truth == gt
        assert se.ground_truth.symbol_library is se.symbol_library
        assert ranking.background_knowledge is se.background_knowledge
        assert ranking.settings is settings
        assert se.settings is settings
        assert ranking.seed == expected_seed

    def test_seed_leaves_global_numpy_state(self):
        """Building with a seed leaves NumPy's global random state alone. (clause)"""
        np.random.seed(0)
        expected = np.random.random()
        np.random.seed(0)
        _ev(seed=5)
        assert np.random.random() == expected

    @pytest.mark.parametrize(
        "shape, match",
        [((4, 1), "X has 1 columns"), ((4, 3), "X has 3 columns"), ((4,), "X must be a 2D array")],
        ids=["narrower", "wider", "one-dimensional"],
    )
    def test_x_column_count_must_match_library(self, shape, match):
        """X needs exactly one column per variable of the library. (clause)"""
        with pytest.raises(ValueError, match=match):
            Evaluator(np.ones(shape), _y, symbol_library=SymbolLibrary.default_symbols(2))

    def test_default_library_has_one_variable_per_column(self):
        """With no library given or active, it has X.shape[1] variables. (clause)"""
        assert Evaluator(_X, _y).symbol_library.get_symbols_of_type("var") == ["X_0", "X_1"]

    def test_constraints_are_set_up_copies(self):
        """Constraints are set up on copies; advisory ones are the bk's. (clause)"""
        required, depth, spy = _Spy(), MaxTreeDepth(3), _Spy()
        se = _ev(required_constraints=[required], advisory_constraints=[depth, spy])
        assert (required.symbol_library, depth.symbol_library, spy.symbol_library) == (None, None, None)
        copies = [se.required_constraints[-1], *se.advisory_constraints]
        assert [type(c) for c in copies] == [_Spy, MaxTreeDepth, _Spy]
        assert [c.symbol_library is se.symbol_library for c in copies] == [True, True, True]
        assert list(se.background_knowledge.constraints) == list(se.advisory_constraints)

    @pytest.mark.parametrize(
        "evaluator_settings, listed, expected",
        [
            ({}, [MaxTreeDepth(4)], [("MaxConstants", 8), ("MaxTreeDepth", 4)]),
            (
                {"max_constants": 3, "max_expr_length": 20},
                [MaxTreeDepth(4)],
                [("MaxConstants", 3), ("MaxTreeSize", 20), ("MaxTreeDepth", 4)],
            ),
            (
                {"max_expr_length": 10},
                [MaxTreeDepth(4)],
                [("MaxConstants", 8), ("MaxTreeSize", 10), ("MaxTreeDepth", 4)],
            ),
            ({"max_constants": -1}, [MaxTreeDepth(4)], [("MaxTreeDepth", 4)]),
            ({"max_constants": -5}, [MaxTreeDepth(4)], [("MaxTreeDepth", 4)]),
            ({"max_constants": 0}, [MaxTreeDepth(4)], [("MaxConstants", 0), ("MaxTreeDepth", 4)]),
            ({"max_constants": -1, "max_expr_length": 0}, [], [("MaxTreeSize", 0)]),
            ({"max_constants": np.int64(2)}, [], [("MaxConstants", 2)]),
            ({}, [], [("MaxConstants", 8)]),
            ({}, None, [("MaxConstants", 8)]),
            ({}, [MaxTreeDepth(4), MaxConstants(3)], [("MaxTreeDepth", 4), ("MaxConstants", 3)]),
            ({"max_constants": 2}, [MaxConstants(2)], [("MaxConstants", 2)]),
            ({}, [MaxTreeSize(4)], [("MaxConstants", 8), ("MaxTreeSize", 4)]),
            ({"max_expr_length": 0}, [MaxTreeSize(0)], [("MaxConstants", 8), ("MaxTreeSize", 0)]),
            (
                {"max_constants": -1, "max_expr_length": -1},
                [MaxConstants(3), MaxTreeSize(4)],
                [("MaxConstants", 3), ("MaxTreeSize", 4)],
            ),
            ({"max_constants": 8}, [MaxConstants(3)], [("MaxConstants", 3)]),
        ],
        ids=[
            "default",
            "both",
            "max-expr-length",
            "disabled-minus-1",
            "disabled-minus-5",
            "zero",
            "zero-is-a-limit",
            "numpy-int",
            "empty-list",
            "none-is-empty-list",
            "listed-replaces-default",
            "agreeing-setting",
            "list-MaxTreeSize-default-setting",
            "agreeing-zero-limit",
            "negative-settings-keep-listed",
            "default-written-keeps-listed",
        ],
    )
    def test_required_constraints_prefix(self, evaluator_settings, listed, expected):
        """Settings add MaxConstants/MaxTreeSize first unless off or listed. (clause)"""
        run_settings = Settings(evaluator=evaluator_settings)
        se = _ev(required_constraints=listed, settings=run_settings)
        rebuilt = _ev(required_constraints=se.required_constraints, settings=run_settings)
        assert isinstance(se.required_constraints, tuple)
        assert [(type(c).__name__, c.limit) for c in se.required_constraints] == expected
        assert [(type(c).__name__, c.limit) for c in rebuilt.required_constraints] == expected

    def test_describe_and_priors_match_dataset(self):
        """describe/priors equal the dataset's and leave out the answer. (clause)"""
        ds = Dataset(
            _X,
            SymbolLibrary.default_symbols(2),
            y=_y,
            ground_truth=["X_1", "+", "X_1", "-", "X_0"],
            success_threshold=0.001,
            budget=123,
            advisory_constraints=[MaxTreeDepth(4)],
            description="A toy task.",
        )
        se = ds.create_evaluator()
        text = se.describe()
        assert (text, se.priors()) == (ds.describe(), ds.priors())
        assert se.describe() == se.background_knowledge.describe(list(se.required_constraints))
        assert se.priors() == {
            "required": [c.summary() for c in se.required_constraints],
            "advisory": [{"kind": "max_tree_depth", "limit": 4}],
        }
        assert [s in text.lower() for s in ("x_1+x_1-x_0", "0.001", "123", "rmse")] == [False] * 4
        assert not text.endswith("\n")

    @pytest.mark.parametrize(
        "full",
        [True, False],
        ids=["all-parts", "defaults"],
    )
    def test_background_knowledge_built_from_arguments(self, full):
        """The bk is built from the constraints, bounds, samplers and parts. (clause)"""
        lib = SymbolLibrary.from_symbol_list(["+", "*", "C", "pi"], num_variables=2)
        grammar = Grammar.from_symbol_library(lib)
        kwargs = (
            _task_parts(
                advisory_constraints=[MaxTreeDepth(4)],
                reference_grammar=grammar,
                named_constants={"pi": VariableInfo("pi")},
                constant_bounds=(-2, 2),
                samplers=[UniformSampling(0, 1), UniformSampling(2, 3)],
            )
            if full
            else {}
        )
        given = kwargs.get("advisory_constraints", [])
        se = Evaluator(_X, _y, symbol_library=lib, **kwargs)
        bk = se.background_knowledge
        expected = _bk_from_parts(lib, **kwargs)
        assert bk.to_dict() == expected.to_dict()
        assert bk.symbol_library is lib
        assert se.advisory_constraints is bk.constraints
        assert [c.symbol_library for c in bk.constraints] == [lib] * len(given)
        assert [g.symbol_library for g in given] == [None] * len(given)
        assert [c is g for c in bk.constraints for g in given] == [False] * len(given)
        with pytest.raises(AttributeError):
            se.background_knowledge = expected

    def test_sampler_pairs_accepted(self):
        """samplers takes (low, high) pairs, as for BackgroundKnowledge. (clause)"""
        lib = SymbolLibrary.default_symbols(2)
        se = Evaluator(_X, _y, symbol_library=lib, samplers={"X_1": (2, 3), "X_0": [0, 1]})
        assert se.background_knowledge.samplers == (UniformSampling(0, 1), UniformSampling(2, 3))

    def test_register_callbacks_adds(self):
        """A callback or dispatcher adds to those registered; None adds none. (clause)"""
        first, second = _Recorder(), _Recorder()
        dispatcher = CallbackDispatcher([second])
        se = _ev()
        se.register_callbacks(first)
        se.register_callbacks(dispatcher)
        se.register_callbacks(None)
        se.evaluate_expr(["X_0"])
        assert (len(first.events), len(second.events), dispatcher.get_callbacks()) == (1, 1, [second])

    def test_register_callbacks_rejects_list(self):
        """A list of callbacks raises TypeError naming its type. (implied)"""
        with pytest.raises(TypeError, match=r"callbacks\] .*got list"):
            _ev().register_callbacks([_Recorder()])

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"budget": 0}, ValueError, "Budget.*proposed"),
            ({"budget": -1}, ValueError, "Budget.*proposed"),
            ({"budget": 10.0}, TypeError, "Budget.*proposed"),
            ({"y": None}, ValueError, "either target values y or a ground truth"),
            (
                {"y": None, "ground_truth": ["X_0", "+", "C_1", "+", "C"]},
                ValueError,
                r"contains a free constant \(C, C_1\)",
            ),
            ({"ranking_function": "invalid"}, ValueError, "'invalid' is not supported"),
            ({"required_constraints": MaxTreeSize(5)}, TypeError, "required_constraints"),
            ({"advisory_constraints": [3]}, TypeError, "advisory_constraints"),
            ({"required_constraints": [MaxDepth(3)]}, TypeError, "MaxDepth"),
            ({"advisory_constraints": [MaxNodes(3)]}, TypeError, "MaxNodes"),
            ({"required_constraints": "MaxTreeSize"}, TypeError, "M"),
            (
                {"required_constraints": [MaxDepth(3)], "settings": Settings(evaluator={"max_constants": 3})},
                TypeError,
                "MaxDepth",
            ),
            ({"settings": {"evaluator": {"simplify_expr": True}}}, TypeError, "settings must be a Settings"),
            ({"settings": Settings().evaluator}, TypeError, "settings must be a Settings"),
            ({"ground_truth": ["X_0", "+"]}, ExpressionParseError, r"^\[Evaluator\] .*'ground_truth' does not parse"),
            (
                {"ground_truth": Expression(["C_0", "*", "X_0"], free_constants=[Constant("C_0", value=9.0)])},
                ValueError,
                r"^\[Evaluator\] .*outside",
            ),
            ({"ground_truth": np.array(["X_0"])}, ValueError, "ground_truth"),
            ({"y": None, "ranking_function": "bed"}, ValueError, "a ground truth .* a precomputed bed_gt .* or target"),
            ({"ground_truth": "not_valid", "ranking_function": "bed"}, TypeError, r"^\[Evaluator\] ground_truth must"),
            ({"snapshot_interval": 0}, ValueError, "snapshot_interval"),
            ({"snapshot_interval": -1}, ValueError, "snapshot_interval"),
            ({"snapshot_interval": float("nan")}, ValueError, "snapshot_interval"),
            ({"checkpoint": ""}, ValueError, "checkpoint"),
            ({"resume": True}, ValueError, "resume"),
            (
                {"settings": Settings(evaluator={"max_constants": 5}), "required_constraints": [MaxConstants(3)]},
                ValueError,
                "max_constants",
            ),
            (
                {"settings": Settings(evaluator={"max_constants": 0}), "required_constraints": [MaxConstants(3)]},
                ValueError,
                "max_constants",
            ),
            (
                {"settings": Settings(evaluator={"max_expr_length": 5}), "required_constraints": [MaxTreeSize(4)]},
                ValueError,
                "max_expr_length",
            ),
            ({"required_constraints": [OutputBounds(np.zeros((1, 3)), lower=0.0)]}, ValueError, "3"),
            ({"advisory_constraints": [RequiredVariables(["X0"])]}, ValueError, "X0"),
            ({"variables": {"X_9": VariableInfo("z")}}, ValueError, "X_9"),
            ({"constant_bounds": (5.0, -5.0)}, ValueError, "constant_bounds"),
            ({"samplers": [UniformSampling(0, 1)]}, ValueError, "samplers"),
            ({"default_constant": Constant("C_0")}, ValueError, "default_constant"),
            ({"ranking_function": "no_such.Ranking"}, ImportError, "no_such"),
        ],
        ids=[
            "budget-zero",
            "budget-negative",
            "budget-float",
            "rmse-without-y-or-ground-truth",
            "rmse-ground-truth-free-constant",
            "ranking-unknown-name",
            "single-constraint",
            "advisory-not-a-constraint",
            "grammar-constraint",
            "grammar-constraint-advisory",
            "string",
            "type-checked-before-values",
            "settings-dict",
            "settings-section",
            "ground-truth-malformed",
            "ground-truth-spec-outside-default-bounds",
            "ground-truth-ndarray",
            "bed-without-ground-truth-bed-gt-or-y",
            "bed-ground-truth-type",
            "snapshot-interval-zero",
            "snapshot-interval-negative",
            "snapshot-interval-nan",
            "checkpoint-empty",
            "resume-without-checkpoint",
            "max-constants-disagrees",
            "max-constants-zero-disagrees",
            "max-expr-length-disagrees",
            "setup-error-propagates",
            "advisory-setup-error-propagates",
            "unknown-variable",
            "constant-bounds-reversed",
            "samplers-count",
            "default-constant-labelled",
            "ranking-not-importable",
        ],
    )
    def test_init_invalid_arguments_raise(self, kwargs, exc, match):
        """Invalid constructor arguments raise, naming the argument. (implied)"""
        with pytest.raises(exc, match=match):
            _ev(**kwargs)


# ── Evaluator.evaluate_expr ────────────────────────────────────────────────────


class TestEvaluateExpr:
    @pytest.mark.parametrize(
        "make_se, expr, status, error, detail, parameters, warning",
        [
            (_ev, _EXACT, "ok", 0.0, "", [2.0], None),
            (_ev, ["C", "*", "X_1", "X_0"], "invalid", _INF, ".+", None, None),
            (_ev, ["(", "X_0"], "invalid", _INF, r".*unclosed '\('.*", None, None),
            (_ev, _NINE_CONSTANTS, "rejected", _INF, re.escape("MaxConstants: 9 constants, limit 8"), None, None),
            (
                lambda: _ev(
                    ranking_function=_fit_ranking(), required_constraints=[OutputBounds([[0.0, -1.0]], lower=0.0)]
                ),
                _EXACT,
                "rejected",
                _INF,
                r"OutputBounds: .*",
                [2.0],
                None,
            ),
            (_ev, ["log", "(", "X_0", "-", "X_0", ")"], "undefined", _INF, "rmse score is inf", ANY, None),
            (
                lambda: _ev(ranking_function=_FixedRanking(RankingResult(1.0, status="rejected", status_detail="r"))),
                ["X_0"],
                "rejected",
                _INF,
                "r",
                None,
                None,
            ),
            (
                lambda: _ev(ranking_function=_FixedRanking(RankingResult(_INF, status="rejected"))),
                ["X_0"],
                "rejected",
                _INF,
                "rejected by the ranking",
                None,
                None,
            ),
            (
                lambda: _ev(ranking_function=_FixedRanking(RankingResult(score=math.nan))),
                ["X_0"],
                "undefined",
                _INF,
                "fixed score is nan",
                None,
                None,
            ),
            (
                lambda: _ev(
                    ranking_function=_FixedRanking(
                        RankingResult(score=0.3, status="undefined", status_detail="no finite behaviour")
                    )
                ),
                ["X_0"],
                "undefined",
                _INF,
                "no finite behaviour",
                None,
                None,
            ),
            (
                lambda: _ev(ranking_function=_FixedRanking(RuntimeError("boom"))),
                ["X_0"],
                "error",
                _INF,
                "RuntimeError: boom",
                None,
                "expression X_0: RuntimeError: boom",
            ),
            *[
                (
                    lambda status=status: _ev(ranking_function=_FixedRanking(RankingResult(score=0.3, status=status))),
                    ["X_0"],
                    "error",
                    _INF,
                    re.escape(f"the fixed ranking returned a status it may not set: {status!r}"),
                    None,
                    "status it may not set",
                )
                for status in ("ok", "invalid", "error", "weird")
            ],
            (
                lambda: _ev(settings=Settings(evaluator={"max_constants": 12})),
                _NINE_CONSTANTS,
                "ok",
                _STD_Y,
                "",
                ANY,
                None,
            ),
            (
                lambda: _ev(settings=Settings(evaluator={"max_constants": -1})),
                _NINE_CONSTANTS,
                "ok",
                _STD_Y,
                "",
                ANY,
                None,
            ),
            (lambda: _ev(required_constraints=[MaxConstants(12)]), _NINE_CONSTANTS, "ok", _STD_Y, "", ANY, None),
            (_ev, ["C"] + ["+", "C"] * 7, "ok", _STD_Y, "", ANY, None),
            (_ev, ["X_0"] + ["+", "X_0"] * 50, "ok", math.sqrt(87997), "", ANY, None),  # 101 tokens: no default limit
            *[
                (
                    lambda mode=mode: _ev(settings=Settings(evaluator={"fold_constants": mode})),
                    ["C", "*", "X_7"],
                    "invalid",
                    _INF,
                    r".*X_7.*",
                    None,
                    None,
                )
                for mode in ("none", "default")
            ],
        ],
        ids=[
            "ok",
            "parse-error",
            "unclosed-bracket",
            "pre-check-rejected",
            "post-check-rejected",
            "rmse-nonfinite",
            "ranking-rejected",
            "ranking-rejected-no-detail",
            "ranking-nan",
            "ranking-undefined-finite-score",
            "ranking-raises",
            "ranking-status-ok",
            "ranking-status-invalid",
            "ranking-status-error",
            "ranking-status-weird",
            "estimator-limit-12",
            "estimator-limit-disabled",
            "estimator-limit-explicit-constraint",
            "eight-constants-at-limit",
            "long-101-tokens",
            "unknown-symbol",
            "unknown-symbol-folding",
        ],
    )
    def test_status_per_outcome(self, make_se, expr, status, error, detail, parameters, warning):
        """Each outcome gets its status, error, detail; the model is stored. (clause)"""
        # Hand values: C*X_1-X_0 fits y exactly with C = 2; nine constants fit the best constant,
        # std of y (_STD_Y); residuals of X_0 are 2, -8, -2, 4 (sqrt 22).
        se = make_se()
        with pytest.warns(UserWarning, match=warning) if warning else nullcontext():
            model = se.evaluate_expr(expr)
        assert model == se.models[0]
        assert (model.status, model.error) == (status, pytest.approx(error, rel=1e-3, abs=1e-6))
        assert re.fullmatch(detail, model.status_detail or "")
        assert _rounded(model.parameters) == parameters

    @pytest.mark.parametrize(
        "parameters, extra, advisory, path",
        [
            (np.array([1.5]), {"fit": object()}, [], r"ranking_data\['fit'\]"),
            (np.array([1 + 2j]), {"iterations": 3}, [], "parameters"),
            (np.array([1.5]), {"iterations": 3}, [_OddAmount()], r"advisory_violations\[0\]"),
        ],
        ids=["extra", "complex-parameters", "advisory-amount"],
    )
    def test_unsaveable_model_gives_error_with_warning(self, parameters, extra, advisory, path):
        """A model that cannot be saved is stored as an emptied error. (detail)"""
        # Decided (module docs, status 3): status "error", empty ranking_data, no parameters, a warning;
        # it never counts as a success.
        outcome = RankingResult(score=0.0, parameters=parameters, extra=extra)
        se = Evaluator(
            _X, _y, ranking_function=_FixedRanking(outcome), success_threshold=1.0, advisory_constraints=advisory
        )
        with pytest.warns(UserWarning, match="cannot be saved"):
            assert se.evaluate_expr(["X_0"]).error == np.inf
        model = se.models[0]
        assert (model.status, model.error, model.ranking_data, model.parameters) == ("error", np.inf, {}, None)
        assert model.advisory_violations == []
        assert model.status_detail.startswith("the model cannot be saved: ")
        assert re.search(path, model.status_detail)
        assert se.stop_reason is None  # the score 0.0 below the threshold does not count

    @pytest.mark.parametrize(
        "operation",
        [
            lambda: np.log(np.zeros(1)),
            lambda: np.sqrt(-np.ones(1)),
            lambda: np.exp(np.full(1, 1000.0)),
        ],
        ids=["divide", "invalid", "overflow"],
    )
    @pytest.mark.parametrize("verbose, warns", [(0, False), (1, False), (2, True)], ids=["0", "1", "2"])
    def test_numpy_warnings_surface_only_at_verbose_2(self, operation, verbose, warns):
        """NumPy warnings during evaluation surface only at verbose=2. (clause)"""

        class _WarningRanking(_FixedRanking):
            def score(self, expr):
                operation()
                return RankingResult(score=0.1)

        se = Evaluator(_X, _y, ranking_function=_WarningRanking(None), success_threshold=-1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            se.evaluate_expr(["X_0"], verbose=verbose)
        assert any(issubclass(w.category, RuntimeWarning) for w in caught) is warns

    @pytest.mark.parametrize(
        "kwargs, warm, expr, count, pieces, absent",
        [
            ({}, [], ["X_0"], 0, lambda m: [], []),
            ({"verbose": 0}, [["X_0"]], ["X_0"], 0, lambda m: [], []),
            (
                {"verbose": 1},
                [],
                ["C", "*", "X_0"],
                1,
                lambda m: ["C*X_0", "ok", str(m.error), f"parameters {m.parameters}"],
                [" ("],
            ),
            (
                {"verbose": 1},
                [],
                ["X_0", "X_0"],
                1,
                lambda m: ["X_0X_0", "invalid", f"({m.status_detail})"],
                ["parameters"],
            ),
            ({"verbose": 1}, [], _NINE_CONSTANTS, 1, lambda m: ["rejected", f"({m.status_detail})"], ["parameters"]),
            ({"verbose": 1}, [["X_0", "+", "X_1"]], ["X_0", "+", "X_1"], 1, lambda m: ["X_0+X_1"], []),
        ],
        ids=["default-silent-new", "silent-hit", "new-ok", "new-with-detail", "new-rejected", "cache-hit"],
    )
    def test_verbose_logs_at_debug(self, caplog, kwargs, warm, expr, count, pieces, absent):
        """verbose=1 logs each outcome at DEBUG; the default logs none. (clause)"""
        se = _ev()
        for earlier in warm:
            se.evaluate_expr(earlier)
        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            model = se.evaluate_expr(expr, **kwargs)
        records = [r for r in caplog.records if r.name == _LOGGER]
        message = " ".join(r.getMessage() for r in records)
        assert [r.levelno for r in records] == [logging.DEBUG] * count
        assert [p in message for p in pieces(model)] == [True] * len(pieces(model))
        assert [p in message for p in absent] == [False] * len(absent)

    def test_repeat_is_counted_cache_hit(self):
        """A repeat is not rescored; it is counted, traced and a copy. (clause)"""
        se = _ev(ranking_function=_CountingRanking())
        se.evaluate_expr(["X_0"])
        se.evaluate_expr(["X_1"])
        repeat = se.evaluate_expr(["X_0"])
        assert (se.ranking.calls, se.trace(), se.total_evaluations) == (2, [0, 1, 0], 3)
        assert [m.expr for m in se.models] == [["X_0"], ["X_1"]]
        assert repeat.expr == ["X_0"]  # the entry it hits, not the latest model
        for model in (repeat, se.models[0], se.evaluate_expr(["X_0"])):
            model.expr.append("+")
            model.ranking_data["x"] = 1
            model.parameters[0] = 99.0
            model.error = 99.0
        stored = se.models[0]
        assert (stored.expr, stored.ranking_data, stored.error) == (["X_0"], {"k": 1}, 0.5)
        np.testing.assert_array_equal(stored.parameters, [2.0])

    def test_callbacks_get_every_call_and_each_improvement(self):
        """on_expr_evaluated sees every call, on_best_expression each gain. (clause)"""
        # Calls: invalid, A, B, A, invalid with A the best. Failed models never become best; a cache hit
        # is never a new best and carries its status. The evaluator has no experiment id: "".
        se = _ev()
        recorder = _Recorder()
        se.register_callbacks(recorder)
        bad = ["C", "*", "X_1", "X_0"]
        se.evaluate_expr(bad)
        a = se.evaluate_expr(_EXACT)
        b = se.evaluate_expr(["X_0"])
        se.evaluate_expr(_EXACT)
        se.evaluate_expr(bad)
        assert a.error < b.error
        events = [dataclasses.replace(e, counts={}, wall_time=0.0) for e in recorder.events]
        assert events == [
            ExprEvaluated("C*X_1X_0", _INF, 1, "", False, "invalid"),
            ExprEvaluated("C*X_1-X_0", a.error, 2, "", True, "ok"),
            ExprEvaluated("X_0", b.error, 3, "", False, "ok"),
            ExprEvaluated("C*X_1-X_0", a.error, 4, "", False, "ok"),
            ExprEvaluated("C*X_1X_0", _INF, 5, "", False, "invalid"),
        ]
        best = [dataclasses.replace(e, counts={}, wall_time=0.0) for e in recorder.best]
        assert best == [BestExpressionFound("", "C*X_1-X_0", a.error, 2)]

    @pytest.mark.parametrize(
        "settings, call, exc, match",
        [
            ({}, lambda se: se.evaluate_expr("X_0"), TypeError, None),
            (
                {},
                lambda se: se.evaluate_expr(Expression(_E, free_constants=[_OUT_OF_BOUNDS])),
                ValueError,
                "outside 'bounds'",
            ),
            (
                {},
                lambda se: se.evaluate_expr(Expression(_E + ["X_0"], free_constants=[_OUT_OF_BOUNDS])),
                ValueError,
                "outside 'bounds'",
            ),
            (
                {"settings": Settings(evaluator={"simplify_expr": True})},
                lambda se: se.evaluate_expr(Expression(_E, free_constants=[_OUT_OF_BOUNDS])),
                ValueError,
                "outside 'bounds'",
            ),
            (
                {},
                lambda se: se.check_constraints(Expression(_E, free_constants=[_OUT_OF_BOUNDS])),
                ValueError,
                "outside 'bounds'",
            ),
            (
                {},
                lambda se: se.check_constraints(Expression(_E + ["X_0"], free_constants=[_OUT_OF_BOUNDS])),
                ValueError,
                "outside 'bounds'",
            ),
            (
                {"settings": Settings(evaluator={"fold_constants": "default"})},
                lambda se: se.evaluate_expr(
                    Expression(["C_1", "*", "C", "*", "X_0"], free_constants=[Constant("C_1", value=10.0)])
                ),
                ValueError,
                "outside 'bounds'",
            ),
            (
                {},
                lambda se: se.evaluate_expr(
                    Expression(_E, free_constants=[Constant(label="C_0", prior=_UnsaveablePrior(0, 1))])
                ),
                TypeError,
                None,
            ),
            # Regression: specs were once the second argument; an old-style call was taken as verbose,
            # scored "error" and counted before raising. verbose is keyword-only now.
            ({}, lambda se: se.evaluate_expr(_E, [_fix("C_0", 1.0)]), TypeError, None),
        ],
        ids=[
            "str",
            "spec-outside-bounds",
            "malformed-with-unfit-spec",
            "simplify",
            "check-constraints",
            "check-constraints-malformed",
            "fold-label-with-unfit-spec",
            "unsaveable-spec",
            "old-style-specs-argument",
        ],
    )
    def test_evaluate_expr_invalid_input_records_nothing(self, settings, call, exc, match):
        """Bad input raises before anything is recorded or counted. (clause)"""
        # Specs are checked against the input, before simplifying: no "Unable to simplify" warning.
        se = _ev(**settings)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(exc, match=match):
                call(se)
        assert (se.models, se.trace(), se.total_evaluations) == ([], [], 0)

    @pytest.mark.parametrize(
        "evaluator, tokens, specs, stored, kept, repeat, models",
        [
            (
                {},
                ["C_0", "*", "X_0", "X_0"],
                [_fix("C_0", 1.0)],
                ["C_0", "*", "X_0", "X_0"],
                ["C_0"],
                ["C_0", "*", "X_0", "X_0"],
                2,
            ),
            (
                {"simplify_expr": True},
                ["C_0", "*", "X_0", "X_0"],
                [_fix("C_0", 1.0)],
                ["C_0", "*", "X_0", "X_0"],
                ["C_0"],
                ["C_0", "*", "X_0", "X_0"],
                2,
            ),
            ({"simplify_expr": True}, ["X_0", "+"], None, ["X_0", "+"], None, ["X_0", "+"], 1),
            (
                {"fold_constants": "keep"},
                ["C", "*", "*", "X_0"],
                None,
                ["C", "*", "*", "X_0"],
                None,
                ["C", "*", "*", "X_0"],
                1,
            ),
            (
                {"canonicalise_constants": True},
                ["C_3", "*", "X_0", "X_0", "C_3"],
                None,
                ["C_0", "*", "X_0", "X_0", "C_0"],
                None,
                ["C_5", "*", "X_0", "X_0", "C_5"],
                1,
            ),
        ],
        ids=["plain-specs", "simplify-specs", "simplify", "fold-keep", "canonicalise"],
    )
    def test_malformed_input_is_invalid_without_warning(self, evaluator, tokens, specs, stored, kept, repeat, models):
        """A malformed input is invalid, kept with its specs, no warning. (clause)"""
        # Specs key the model; with canonicalise_constants the tokens are canonicalised token-wise.
        se = _ev(settings=Settings(evaluator=evaluator))
        with _no_user_warning():
            model = se.evaluate_expr(Expression(tokens, free_constants=specs))
            se.evaluate_expr(repeat)
        assert (model.status, model.error, model.expr, _labels(model), len(se.models)) == (
            "invalid",
            _INF,
            stored,
            kept,
            models,
        )

    def test_expression_in_other_library_uses_evaluators(self):
        """Evaluation and checks read another library's Expression in ours. (implied)"""
        # C_1 is the named constant 50 in the evaluator's library, so C_1 * C_1 * X_0 fits y = 2500 x exactly
        # with no parameters and passes MaxConstants(0). Read in the default library, C_1 would be a free
        # constant, which fold_constants folds to C * X_0, one constant, failing MaxConstants(0).
        lib = SymbolLibrary.default_symbols(1)
        lib.add_symbol("C_1", "lit", 5, "50.0")
        se = Evaluator(
            _X3,
            _X3[:, 0] * 2500.0,
            symbol_library=lib,
            seed=0,
            success_threshold=-1,
            required_constraints=[MaxConstants(0)],
            settings=Settings(evaluator={"fold_constants": "default"}),
        )
        expr = Expression(["C_1", "*", "C_1", "*", "X_0"], SymbolLibrary.default_symbols(1))
        assert se.check_constraints(expr) == ([], [])
        model = se.evaluate_expr(expr)
        assert (model.status, model.expr) == ("ok", ["C_1", "*", "C_1", "*", "X_0"])
        assert model.error < 1e-9
        assert model.parameters.size == 0

    # Reason: regression (#cache-key: the cache was keyed on "".join(tokens), so token lists that
    # join to the same string shared one entry).
    @pytest.mark.parametrize(
        "lib, X, y, first, second, second_error, second_status",
        [
            (
                lambda: SymbolLibrary.default_symbols(2),
                _X,
                _X[:, 0] * _X[:, 1],
                ["X_1", "*", "X_0"],
                ["X_1", "*", "X", "_0"],
                math.inf,
                "invalid",
            ),
            (
                lambda: _u_library(),
                np.array([[1.0], [2.0]]),
                np.array([-1.0, -2.0]),
                ["u", "-", "X_0"],
                ["u-", "X_0"],
                0.0,
                "ok",  # first: residual 10, RMSE 10
            ),
        ],
        ids=["typo", "custom-lib"],
    )
    def test_cache_key_distinguishes_token_lists_with_equal_join(
        self, lib, X, y, first, second, second_error, second_status
    ):
        """Token lists that join to one string are separate models. (regression)"""
        se = Evaluator(X, y, symbol_library=lib(), seed=0, success_threshold=-1)
        se.evaluate_expr(first)
        assert se.evaluate_expr(second).error == pytest.approx(second_error)
        assert len(se.models) == 2
        assert se.models[1].status == second_status


# ── Evaluator stopping ─────────────────────────────────────────────────────────


class TestStopping:
    @pytest.mark.parametrize(
        "make_se, calls, callback, reason",
        [
            (lambda: _ev(budget=2), [["X_0"], ["X_1"]], None, "budget:proposed"),
            (lambda: _ev(budget=2), [["X_0"], ["X_0"]], None, "budget:proposed"),
            (lambda: _ev(success_threshold=1e-6), [["X_0"], _EXACT], None, "success_threshold"),
            (lambda: _ev(budget=1, success_threshold=1e-3), [_EXACT], None, "success_threshold"),
            (lambda: _ev(budget=1), [["X_0"]], _StopWith(on_expr="custom"), "budget:proposed"),
        ],
        ids=["budget-new-model", "budget-cache-hit", "threshold", "threshold-wins-over-budget", "evaluator-first"],
    )
    def test_stop_reasons_of_the_evaluator(self, make_se, calls, callback, reason):
        """The last budgeted call or success stops; it returns its model. (clause)"""
        se = make_se()
        se.register_callbacks(callback)
        for expr in calls[:-1]:
            se.evaluate_expr(expr)
        assert se.stop_reason is None
        returned = se.evaluate_expr(calls[-1])
        assert se.stop_reason == reason
        assert returned == se.models[se.trace()[-1]]

    @pytest.mark.parametrize(
        "budget, rows, reason",
        [
            (Budget(generated=3), 3, "budget:generated"),
            (Budget(proposed=3), 4, "budget:proposed"),
            (Budget(unique=3), 5, "budget:unique"),
            (Budget(scored=3), 7, "budget:scored"),
            (Budget(time=6), 6, "budget:time"),
            (Budget(scored=2, unique=3), 5, "budget:unique"),
            (Budget(), 8, None),
        ],
        ids=["generated", "proposed", "unique", "scored", "time-at-a-skip", "two-at-once", "none"],
    )
    def test_budget_stops_at_each_limit(self, monkeypatch, budget, rows, reason):
        """Each limit stops the run at the call or skip that reaches it. (clause)"""
        now = [0.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
        se = _ckpt_se(budget=budget)
        # new | repeat | skip | invalid, so not scored | new | skip | new | repeat, one second each
        for expr in (["X_0"], ["X_0"], None, ["X_0", "+"], ["X_0", "+", "X_0"], None, ["C", "*", "X_0"], ["X_0"]):
            now[0] += 1
            if se.should_stop:
                break
            se.count_skip("x") if expr is None else se.evaluate_expr(expr)
        assert (se.counts["generated"], se.stop_reason) == (rows, reason)

    @pytest.mark.parametrize(
        "make_cb, warm, act, reason, skips",
        [
            (lambda: _StopWith(on_expr="custom"), lambda se: None, lambda se: se.evaluate_expr(["X_0"]), "custom", []),
            (
                lambda: _StopWith(on_best="plateau"),
                lambda se: None,
                lambda se: se.evaluate_expr(["X_0"]),
                "plateau",
                [],
            ),
            (
                lambda: _StopWith(on_expr="plateau"),
                lambda se: se.evaluate_expr(["X_0"]),
                lambda se: se.evaluate_expr(["X_0"]),
                "plateau",
                [],
            ),
            (
                lambda: _StopWith(on_expr=False),
                lambda se: None,
                lambda se: se.evaluate_expr(["X_0"]),
                "callback:_StopWith",
                [],
            ),
            (
                lambda: _SkipLog("enough"),
                lambda se: None,
                lambda se: (se.evaluate_expr(["X_0"]), se.count_skip("rejected")),
                "enough",
                [("rejected", 1, 1)],
            ),
        ],
        ids=["on_expr_evaluated", "on_best_expression", "cache-hit", "returns-False", "on_skip"],
    )
    def test_callback_stop_reasons(self, make_cb, warm, act, reason, skips):
        """A callback's stop request stops with its reason (False: its class). (clause)"""
        se = _ev()
        warm(se)
        cb = make_cb()
        se.register_callbacks(cb)
        act(se)
        assert se.stop_reason == reason
        assert [(e.reason, e.skips_in_a_row, e.evaluation_number) for e in getattr(cb, "skips", [])] == skips

    @pytest.mark.parametrize("expr", [["X_1"], ["X_0"]], ids=["new", "cached"])
    def test_stopped_evaluator_ignores_calls(self, expr):
        """After a stop the first reason stays; calls warn, are not counted. (clause)"""
        # Decided: the warning names the stop reason; no callback fires.
        se = _ev()
        se.evaluate_expr(["X_0"])
        se.stop("exhausted")
        se.stop("other")
        recorder = _Recorder()
        se.register_callbacks(recorder)
        with pytest.warns(UserWarning, match="exhausted"):
            assert se.evaluate_expr(expr) is None
        assert (se.stop_reason, se.total_evaluations, se.trace(), len(se.models)) == ("exhausted", 1, [0], 1)
        assert recorder.events == []

    @pytest.mark.parametrize("method", ["stop", "count_skip"])
    @pytest.mark.parametrize("reason", ["", 3, None], ids=["empty", "int", "none"])
    def test_bad_reason_raises(self, method, reason):
        """stop and count_skip raise ValueError for a non-str or empty reason. (clause)"""
        se = _ev()
        with pytest.raises(ValueError, match="reason"):
            getattr(se, method)(reason)
        assert se.skips == {}

    @pytest.mark.parametrize(
        "constraints, score, expr, status, scored",
        [
            ([], 1.0, ["X_0"], "ok", True),
            ([], np.nan, ["X_0"], "undefined", True),
            ([], RuntimeError("boom"), ["X_0"], "error", True),
            ([], 1.0, ["X_0", "+"], "invalid", False),
            ([MaxTreeSize(1)], 1.0, ["X_0", "+", "X_0"], "rejected", False),
            ([_LogCheck("c", post_ok=False)], 1.0, ["X_0"], "rejected", True),
            ([_Boom()], 1.0, ["X_0"], "error", False),
            ([_BoomPost()], 1.0, ["X_0"], "error", True),
        ],
        ids=["ok", "undefined", "ranking-raises", "invalid", "pre-check", "post-check", "pre-raises", "post-raises"],
    )
    def test_scored_tells_whether_the_ranking_was_called(self, constraints, score, expr, status, scored):
        """scored is True exactly if the ranking function was called. (clause)"""
        outcome = score if isinstance(score, Exception) else RankingResult(score=score)
        se = _ev(ranking_function=_FixedRanking(outcome), required_constraints=constraints)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = se.evaluate_expr(expr)
        assert (model.status, model.scored, se.trace("scored")) == (status, scored, [0] if scored else [])


# ── Constraints ────────────────────────────────────────────────────────────────
# Expected values follow the module docs "Evaluation statuses" and "Constraints". Constraint
# objects are built inside the tests (or in lambdas), never at import time.


class TestConstraints:
    @pytest.mark.filterwarnings("ignore::UserWarning")
    @pytest.mark.parametrize(
        "ranking, expr, status, expected",
        [
            (
                lambda: "rmse",
                ["X_0", "-", "X_1"],
                "ok",
                [
                    _violation("MaxTreeDepth", "pre", "depth 2, limit 1", 1.0),
                    _violation("OutputBounds", "post", "output outside [0.5, inf] at 1 of 1 point", 0.5),
                ],
            ),
            (
                lambda: "rmse",
                ["X_0", "-", "X_1", "-", "X_1"],
                "rejected",
                [_violation("MaxTreeDepth", "pre", "depth 3, limit 1", 2.0)],
            ),
            (
                lambda: "rmse",
                ["C", "*", "C", "*", "X_1"],
                "rejected",
                [_violation("MaxTreeDepth", "pre", "depth 3, limit 1", 2.0)],
            ),
            (
                lambda: "rmse",
                ["log", "(", "X_0", "-", "X_0", ")"],
                "undefined",
                [_violation("MaxTreeDepth", "pre", "depth 3, limit 1", 2.0)],
            ),
            (
                lambda: _FixedRanking(RuntimeError("boom")),
                ["X_0", "+", "X_1"],
                "error",
                [_violation("MaxTreeDepth", "pre", "depth 2, limit 1", 1.0)],
            ),
            (lambda: "rmse", ["C", "C"], "invalid", []),
        ],
        ids=[
            "ok-pre-then-post",
            "rejected-by-post-no-advisory-post",
            "rejected-by-pre",
            "undefined",
            "error",
            "invalid-before-constraints",
        ],
    )
    def test_advisory_violations_recorded_by_stage(self, ranking, expr, status, expected):
        """Failed advisory checks are recorded by stage; outcome unchanged. (clause)"""
        # At the point (1, 1): X_0 - X_1 = 0 passes the required lower bound 0 but not the advisory
        # 0.5; X_0 - X_1 - X_1 = -1 fails the required bound (and would fail the advisory one).
        point = [[1.0, 1.0]]

        def build(advisory):
            return Evaluator(
                _X,
                _y,
                symbol_library=_LIB2(),
                ranking_function=ranking(),
                seed=42,
                success_threshold=-1,
                required_constraints=[MaxConstants(1), OutputBounds(point, lower=0.0)],
                advisory_constraints=advisory,
            )

        advised, plain = build([MaxTreeDepth(1), OutputBounds(point, lower=0.5)]), build([])
        advised.evaluate_expr(expr)
        plain.evaluate_expr(expr)
        model = advised.models[0]
        assert (model.status, model.advisory_violations) == (status, expected)
        assert (model.error, model.status) == (plain.models[0].error, plain.models[0].status)
        assert plain.models[0].advisory_violations == []

    @pytest.mark.parametrize(
        "make_expr, evaluator, allowed, labels",
        [
            (lambda sl: ["X_0", "+", "C"], {}, {"X_0+C"}, []),
            (
                lambda sl: Expression.from_tree(tokens_to_tree(["(", "X_0", "+", "C", ")"], sl), sl),
                {},
                {"X_0+C"},
                [],
            ),
            # simplified: C + X_1 in either order (same-cost forms may come back in either order)
            (lambda sl: ["C", "+", "X_0", "*", "X_1", "/", "X_0"], {"simplify_expr": True}, {"C+X_1", "X_1+C"}, []),
            (
                lambda sl: ["C_3", "*", "X_0", "+", "C_3"],
                {"canonicalise_constants": True},
                {"C_0*X_0+C_0"},
                [],
            ),
            (
                lambda sl: Expression(["C_0", "*", "X_0"], sl, [Constant("C_0", bounds=(0.0, 3.0))]),
                {},
                {"C_0*X_0"},
                ["C_0"],
            ),
        ],
        ids=["list", "tree-written-out", "simplified", "canonicalised", "with-specs"],
    )
    def test_checks_and_ranking_receive_the_stored_form(self, make_expr, evaluator, allowed, labels):
        """Checks and the ranking get one shared Expression, the stored form. (clause)"""
        required, advisory, ranking = _Spy(), _Spy(), _ExprRecordingRanking()
        se = _make_se(
            symbol_library=_LIB2(),
            required_constraints=[required],
            advisory_constraints=[advisory],
            ranking_function=ranking,
            settings=Settings(evaluator=evaluator),
        )
        se.evaluate_expr(make_expr(se.symbol_library))
        model = se.models[0]
        [received] = ranking.received
        assert "".join(model.expr) in allowed
        assert required.pre[0] is received and advisory.pre[0] is received
        assert list(received.tokens) == model.expr
        assert [m.expr for m in required.post + advisory.post] == [model.expr, model.expr]
        np.testing.assert_array_equal(required.post[0].parameters, model.parameters)
        assert [c.label for c in received.free_constants] == labels

    @pytest.mark.parametrize(
        "make, detail, parameters, ranking_data",
        [
            (_Boom, "_Boom.pre_check raised RuntimeError: boom", None, {}),
            (_BoomPost, "_BoomPost.post_check raised RuntimeError: boom", [2.0], {"k": 1}),
            (
                _ReturnsBool,
                "_ReturnsBool.pre_check raised TypeError: pre_check returned bool, expected CheckResult",
                None,
                {},
            ),
        ],
        ids=["pre_check", "post_check", "returns-non-CheckResult"],
    )
    def test_required_check_exception_gives_error_status(self, make, detail, parameters, ranking_data):
        """A required check that raises or returns no CheckResult gives error. (detail)"""
        # A pre-check that raises stops before scoring; a post-check that raises keeps the fit. The
        # advisory pre-checks ran before and stay recorded, as for every parsed expression.
        se = Evaluator(
            _X,
            _y,
            symbol_library=_LIB2(),
            ranking_function=_fit_ranking(),
            success_threshold=-1,
            required_constraints=[make()],
            advisory_constraints=[MaxTreeDepth(1)],
        )
        recorder = _Recorder()
        se.register_callbacks(recorder)
        check = detail.split(" ")[0]  # "<Class>.<check>"
        with pytest.warns(UserWarning, match=check.replace(".", r".*")):
            assert se.evaluate_expr(_EXACT).error == _INF
        model = se.models[0]
        assert (model.status, model.error, model.status_detail) == ("error", _INF, detail)
        assert model.expr == _EXACT
        assert model.advisory_violations == [_violation("MaxTreeDepth", "pre", "depth 3, limit 1", 2.0)]
        assert (None if model.parameters is None else model.parameters.tolist()) == parameters
        assert model.ranking_data == ranking_data
        assert (se.total_evaluations, len(recorder.events)) == (1, 1)
        assert se.evaluate_expr(_EXACT).error == _INF
        assert (se.total_evaluations, len(se.models)) == (2, 1)

    @pytest.mark.parametrize(
        "make, stage, error, expected",
        [
            (
                _Boom,
                "pre",
                "RuntimeError: boom",
                lambda raised: [
                    raised,
                    _violation("MaxTreeDepth", "pre", "depth 2, limit 1", 1.0),
                    _violation("OutputBounds", "post", "output outside [100.0, inf] at 1 of 1 point", 98.0),
                ],
            ),
            (
                _BoomPost,
                "post",
                "RuntimeError: boom",
                lambda raised: [
                    _violation("MaxTreeDepth", "pre", "depth 2, limit 1", 1.0),
                    raised,
                    _violation("OutputBounds", "post", "output outside [100.0, inf] at 1 of 1 point", 98.0),
                ],
            ),
            (
                _ReturnsBool,
                "pre",
                "TypeError: pre_check returned bool, expected CheckResult",
                lambda raised: [
                    raised,
                    _violation("MaxTreeDepth", "pre", "depth 2, limit 1", 1.0),
                    _violation("OutputBounds", "post", "output outside [100.0, inf] at 1 of 1 point", 98.0),
                ],
            ),
        ],
        ids=["pre", "post", "returns-bool"],
    )
    def test_advisory_check_exception_is_recorded_with_error(self, make, stage, error, expected):
        """A raising advisory check is recorded with its error; the rest run. (detail)"""
        # X_0 + X_0 has height 2 and is 2 at the point (1, 1); the error and status are unchanged.
        plain = _make_se(symbol_library=_LIB2())
        advised = _make_se(
            symbol_library=_LIB2(),
            advisory_constraints=[make(), MaxTreeDepth(1), OutputBounds([[1.0, 1.0]], lower=100.0)],
        )
        plain.evaluate_expr(["X_0", "+", "X_0"])
        with pytest.warns(UserWarning, match=f"{make.__name__}.*{stage}_check"):
            advised.evaluate_expr(["X_0", "+", "X_0"])
        model = advised.models[0]
        assert (model.status, model.error) == ("ok", plain.models[0].error)
        assert model.advisory_violations == expected(_raised(make.__name__, stage, error))

    def test_unimplemented_results_are_ignored(self):
        """A check that reports it is not implemented is skipped. (detail)"""
        se = _make_se(symbol_library=_LIB2(), required_constraints=[_Unimpl()], advisory_constraints=[_Unimpl()])
        se.evaluate_expr(["X_0"])
        assert (se.models[0].status, se.models[0].advisory_violations) == ("ok", [])
        assert se.check_constraints(["X_0"]) == ([], [])

    @pytest.mark.parametrize(
        "req1_pre, req1_post, log, status, detail, parameters",
        [
            (
                True,
                True,
                ["adv.pre", "req1.pre", "req2.pre", "score", "req1.post", "req2.post", "adv.post"],
                "ok",
                None,
                [2.0],
            ),
            (False, True, ["adv.pre", "req1.pre"], "rejected", "_LogCheck: no", None),
            (
                True,
                False,
                ["adv.pre", "req1.pre", "req2.pre", "score", "req1.post"],
                "rejected",
                "_LogCheck: no",
                [2.0],
            ),
        ],
        ids=["all-pass", "required-pre-fails", "required-post-fails"],
    )
    def test_check_order(self, req1_pre, req1_post, log, status, detail, parameters):
        """Checks run in the documented order; a failure ends its stage. (clause)"""
        _CHECK_LOG.clear()
        se = _ev(
            ranking_function=_LoggingRMSE(),
            required_constraints=[_LogCheck("req1", req1_pre, req1_post), _LogCheck("req2")],
            advisory_constraints=[_LogCheck("adv")],
        )
        model = se.evaluate_expr(_EXACT)
        assert _CHECK_LOG == log
        assert (model.status, model.status_detail, _rounded(model.parameters)) == (status, detail, parameters)


class TestCheckConstraints:
    def test_check_constraints_reports_all_failures(self):
        """Every failed pre-check is reported, split by role, at no cost. (clause)"""
        # C * sin(X_0 + C): 2 constants, 6 nodes, height 4. OutputBounds has no pre-check.
        recorder = _Recorder()
        se = Evaluator(
            _X1,
            _y,
            symbol_library=_LIB1(),
            required_constraints=[MaxConstants(1), MaxTreeSize(3), OutputBounds([[1.0]], lower=0.0)],
            advisory_constraints=[MaxTreeDepth(2), RequiredVariables()],
        )
        se.register_callbacks(recorder)
        expr = ["C", "*", "sin", "(", "X_0", "+", "C", ")"]
        assert se.check_constraints(expr) == (
            [
                _violation("MaxConstants", "pre", "2 constants, limit 1", 1.0),
                _violation("MaxTreeSize", "pre", "6 nodes, limit 3", 3.0),
            ],
            [_violation("MaxTreeDepth", "pre", "depth 4, limit 2", 2.0)],
        )
        assert se.check_constraints(["X_0"]) == ([], [])
        assert (se.total_evaluations, len(se.models), recorder.events) == (0, 0, [])
        assert se.evaluate_expr(["X_0"]).status == "ok"

    @settings(max_examples=60, deadline=None)
    @given(tokens=infix_expressions(), as_tree=st.booleans())
    def test_check_constraints_required_empty_iff_not_rejected(self, tokens, as_tree):
        """No required failure means evaluate_expr does not reject. (clause)"""
        library = _LIB2()
        se = Evaluator(
            _X,
            _y,
            symbol_library=library,
            ranking_function=_FixedRanking(RankingResult(score=0.0)),
            success_threshold=-1,
            required_constraints=[MaxConstants(1), MaxTreeDepth(3), MaxTreeSize(9)],
        )
        expr = Expression.from_tree(tokens_to_tree(tokens, library), library) if as_tree else tokens
        failed, _ = se.check_constraints(expr)
        se.evaluate_expr(expr)
        expected = ("rejected", f"{failed[0].constraint}: {failed[0].message}") if failed else ("ok", None)
        assert (se.models[0].status, se.models[0].status_detail) == expected

    @pytest.mark.parametrize(
        "fold, expr, specs, failed, status",
        [
            ("keep", ["C", "*", "C", "*", "X_0"], None, [], "ok"),
            ("default", ["C", "*", "C", "*", "X_0"], None, [], "ok"),
            (
                "keep",
                ["C_0", "*", "C", "*", "X_0"],
                [Constant("C_0", bounds=(0.0, 3.0))],
                ["MaxConstants"],
                "rejected",
            ),
            ("keep", ["C_0", "*", "C", "*", "X_0"], None, [], "ok"),
        ],
        ids=["fold-keep", "fold-default", "spec-keeps-label", "no-spec"],
    )
    def test_check_constraints_checks_the_stored_form(self, fold, expr, specs, failed, status):
        """check_constraints agrees with evaluate_expr on the stored form. (regression)"""
        # check_constraints ran the pre-checks on the expression as given, evaluate_expr on its stored
        # form: with fold_constants, C*C*X_0 was reported by MaxConstants(1) but stored and accepted as
        # C*X_0. Specs "shape the stored form": with fold "keep" a spec'd C_0 is kept, so C_0*C*X_0 keeps
        # 2 constants; without the spec it folds to C*X_0.
        se = Evaluator(
            _X1,
            _y,
            symbol_library=_LIB1(),
            ranking_function=_FixedRanking(RankingResult(score=0.0)),
            success_threshold=-1,
            required_constraints=[MaxConstants(1)],
            settings=Settings(evaluator={"fold_constants": fold}),
        )
        required, _ = se.check_constraints(Expression(expr, free_constants=specs))
        se.evaluate_expr(Expression(expr, free_constants=specs))
        assert ([r.constraint for r in required], se.models[0].status) == (failed, status)

    @pytest.mark.parametrize(
        "check, error, match",
        [
            (_Boom, "RuntimeError: boom", r"_Boom\.pre_check raised RuntimeError: boom"),
            (
                _ReturnsBool,
                "TypeError: pre_check returned bool, expected CheckResult",
                r"_ReturnsBool\.pre_check raised TypeError: pre_check returned bool, expected CheckResult",
            ),
        ],
        ids=["raises", "returns-bool"],
    )
    def test_check_constraints_returns_raising_check(self, check, error, match):
        """A raising or non-CheckResult check is reported failed. (detail)"""
        se = Evaluator(
            _X1,
            _y,
            symbol_library=_LIB1(),
            required_constraints=[check(), MaxTreeSize(0)],
            advisory_constraints=[check()],
            settings=Settings(evaluator={"max_constants": -1}),
        )
        with pytest.warns(UserWarning, match=match) as record:
            required, advisory = se.check_constraints(["X_0"])
        assert len([w for w in record if issubclass(w.category, UserWarning)]) == 2
        assert (required, advisory) == (
            [_raised(check.__name__, "pre", error), _violation("MaxTreeSize", "pre", "1 node, limit 0", 1.0)],
            [_raised(check.__name__, "pre", error)],
        )

    @pytest.mark.parametrize(
        "make_se, make_expr, exc",
        [
            (
                lambda: _ev(settings=Settings(evaluator={"max_constants": -1})),
                lambda lib: ["X_0", "+"],
                ExpressionParseError,
            ),
            (lambda: _ev(), lambda lib: Expression(["C_0", "*", "X_0"], lib, [Constant("C_0", value=9.0)]), ValueError),
        ],
        ids=["malformed-without-constraints", "spec-outside-bounds"],
    )
    def test_check_constraints_invalid_input_raises(self, make_se, make_expr, exc):
        """Malformed input raises even with no constraints; bad specs too. (clause)"""
        se = make_se()
        with pytest.raises(exc):
            se.check_constraints(make_expr(se.symbol_library))


# ── Free-constant specs ────────────────────────────────────────────────────────


class TestFreeConstants:
    def test_specs_identify_models(self):
        """Specs make separate models, match in any order, stored sorted. (clause)"""
        lib = SymbolLibrary.default_symbols(2)
        expr, two = ["C_0", "*", "X_1", "-", "X_0"], ["C_0", "*", "X_1", "-", "C_1", "*", "X_0"]
        wide = Constant("C_0", prior=UniformSampling(0, 10), bounds=(0.0, 10.0))
        narrow = Constant("C_0", prior=UniformSampling(0, 5), bounds=(0.0, 5.0))
        c0, c1 = Constant("C_0", value=2.0, fixed=True), Constant("C_1", value=1.0, fixed=True)
        given = [c1, c0]
        se = _ev()
        se.evaluate_expr(expr)
        se.evaluate_expr(Expression(expr, lib, [wide]))
        se.evaluate_expr(Expression(expr, lib, [narrow]))
        se.evaluate_expr(Expression(two, lib, given))
        se.evaluate_expr(Expression(two, lib, [c0, c1]))
        se.evaluate_expr(Expression(two, lib, [_fix("C_1", 1.0), _fix("C_0", 2.0)]))  # equal by value
        se.evaluate_expr(Expression(expr, lib, []))  # an empty list means no specs
        assert se.trace() == [0, 1, 2, 3, 3, 3, 0]
        assert [m.free_constants for m in se.models] == [None, (wide,), (narrow,), (c0, c1)]
        assert [c.label for c in given] == ["C_1", "C_0"]  # the caller's list is not reordered
        # Fixed C_0 = 2, C_1 = 1 reproduce y = 2*X_1 - X_0 exactly.
        assert (se.models[3].error, _rounded(se.models[3].parameters)) == (pytest.approx(0, abs=1e-9), [2.0, 1.0])
        assert se.get_metric(Expression(two, lib, [c0, c1]), "mae") == pytest.approx(0, abs=1e-9)

    @pytest.mark.parametrize(
        "make_se, expr, expected, default",
        [
            (lambda: _ev(constant_bounds=(3.0, 4.0)), _EXACT, 3.0, uniform_default((3.0, 4.0))),
            (
                lambda: Evaluator(
                    np.array([[1.0], [2.0], [3.0], [4.0]]),
                    50.0 * np.array([1.0, 2.0, 3.0, 4.0]),
                    symbol_library=SymbolLibrary.default_symbols(1),
                    constant_bounds=(-2, 3),
                    default_constant=Constant(bounds=(0, float("inf"))),
                    seed=0,
                ),
                ["C", "*", "X_0"],
                50.0,
                Constant(prior=UniformSampling(-2.0, 3.0), bounds=(0, float("inf"))),
            ),
        ],
        ids=["bounds-only", "default-template"],
    )
    def test_constant_bounds_limit_fit(self, make_se, expr, expected, default):
        """constant_bounds and default_constant bound the fit. (clause)"""
        # The RMSE of C*X_1-X_0 is convex in C with its minimum at 2, so within [3, 4] the fit is 3.
        # y = 50 x: C reaches 50 only under the template's bounds (0, inf), not the uniform default.
        se = make_se()
        model = se.evaluate_expr(expr)
        assert model.parameters == pytest.approx([expected], abs=1e-4)
        assert se.default_constant.to_dict() == default.to_dict()
        assert se.background_knowledge.default_constant.to_dict() == default.to_dict()
        assert se.get_results()[0].default_constant.to_dict() == default.to_dict()

    # Reason: implied (specs are checked against the evaluator's symbol library, not the default one, also
    # on the simplify path, which checks them before simplifying): with the free constant renamed to K,
    # K_0 is a labelled constant that a spec can address.
    @pytest.mark.parametrize("simplify_expr", [False, True], ids=["plain", "simplify"])
    def test_specs_are_checked_with_the_evaluators_library(self, simplify_expr):
        """Specs are checked in the evaluator's library. (implied)"""
        se = Evaluator(
            _X3,
            _y3,
            symbol_library=SymbolLibrary.default_symbols(1, const_symbol="K"),
            seed=0,
            success_threshold=-1,
            settings=Settings(evaluator={"simplify_expr": simplify_expr}),
        )
        # y = 2x with K_0 bounded to [0, 1]: the fit hits K_0 = 1, residuals x, so RMSE sqrt(14/3). With
        # simplify_expr, evaluate_expr reuses the stored form check_constraints made, specs included.
        expr = Expression(["K_0", "*", "X_0"], se.symbol_library, [Constant("K_0", bounds=(0.0, 1.0))])
        assert se.check_constraints(expr) == ([], [])
        model = se.evaluate_expr(expr)
        assert model.error == pytest.approx(math.sqrt(14 / 3))


# ── Stored form: simplify, fold, canonicalise ──────────────────────────────────


class TestStoredForm:
    @pytest.mark.parametrize(
        "evaluator_settings, expr, reference",
        [
            ({"simplify_expr": True}, ["X_1", "*", "X_0", "/", "X_0"], lambda e, lib: simplify(e, lib).tokens),
            (
                {"fold_constants": "default"},
                ["C", "*", "C", "*", "X_0"],
                lambda e, lib: fold(e, lib, mode="default").tokens,
            ),
            (
                {"canonicalise_constants": True},
                ["C_3", "*", "X_0", "+", "C_3"],
                lambda e, lib: canonicalise(e, lib).tokens,
            ),
            (
                {"simplify_expr": True, "canonicalise_constants": True},
                ["C_5", "*", "X_0", "+", "C_5", "+", "C_2", "*", "X_1", "+", "C_2"],
                lambda e, lib: canonicalise(simplify(e, lib).tokens, lib).tokens,
            ),
            (
                {"simplify_expr": True, "fold_constants": "keep"},
                ["C", "*", "C", "*", "X_1", "*", "X_0", "/", "X_0"],
                lambda e, lib: simplify(e, lib, fold="keep").tokens,
            ),
            ({}, ["C", "*", "C", "*", "X_0"], lambda e, lib: e),
            (
                {"simplify_max_iterations": 5, "simplify_fold_aware": False},
                ["X_1", "*", "X_0", "/", "X_0"],
                lambda e, lib: e,
            ),
        ],
        ids=[
            "simplify",
            "fold-default",
            "canonicalise",
            "simplify-then-canonicalise",
            "simplify-with-fold",
            "default-keeps-input",
            "simplify-fields-inert",
        ],
    )
    def test_stored_form_matches_reference(self, evaluator_settings, expr, reference):
        """The stored form is the documented pipeline, at no cost. (clause)"""
        se = _ev(settings=Settings(evaluator=evaluator_settings))
        stored = se.stored_tokens(expr)
        assert (se.total_evaluations, len(se.models)) == (0, 0)
        expected = list(reference(expr, se.symbol_library))
        assert (stored, se.evaluate_expr(expr).expr) == (expected, expected)

    @pytest.mark.parametrize(
        "make_se, first, second, stored, trace, parameters",
        [
            (
                lambda: _ev(settings=Settings(evaluator={"simplify_expr": True})),
                ["X_1", "*", "X_0", "/", "X_0"],
                ["X_1"],
                ["X_1"],
                [0, 0],
                ANY,
            ),
            (
                lambda: _canon_se(settings=Settings(evaluator={"canonicalise_constants": True})),
                ["C_4", "*", "X_0", "+", "C_4"],
                ["C_1", "*", "X_0", "+", "C_1"],
                ["C_0", "*", "X_0", "+", "C_0"],
                [0, 0],
                [2.0],
            ),
            (
                lambda: _canon_se(
                    SymbolLibrary.default_symbols(1, const_symbol="K"),
                    settings=Settings(evaluator={"canonicalise_constants": True}),
                ),
                ["K_4", "*", "X_0", "+", "K_4"],
                ["K_1", "*", "X_0", "+", "K_1"],
                ["K_0", "*", "X_0", "+", "K_0"],
                [0, 0],
                [2.0],
            ),
            (
                lambda: _canon_se(),
                ["C_4", "*", "X_0", "+", "C_4"],
                ["C_1", "*", "X_0", "+", "C_1"],
                ["C_4", "*", "X_0", "+", "C_4"],
                [0, 1],
                [2.0],
            ),
        ],
        ids=["simplify", "canonicalise-C", "canonicalise-K", "default-keeps-labels"],
    )
    def test_inputs_with_one_stored_form_share_a_model(self, make_se, first, second, stored, trace, parameters):
        """Inputs with one stored form share a model, unmutated. (clause)"""
        se = make_se()
        given = list(first)
        se.evaluate_expr(first)
        se.evaluate_expr(second)
        assert first == given
        assert (se.models[0].expr, se.trace(), _rounded(se.models[0].parameters)) == (stored, trace, parameters)
        assert len(se.models) == trace[-1] + 1

    @settings(max_examples=10, deadline=None)
    @given(infix_expressions(max_leaves=5))
    def test_simplified_form_never_longer(self, expr):
        """With simplify_expr the stored form is never longer than the input. (detail)"""
        se = _ev(settings=Settings(evaluator={"simplify_expr": True}))
        assert len(se.stored_tokens(expr)) <= len(expr)

    @pytest.mark.parametrize(
        "evaluator, expr, specs, expected, kept",
        [
            (
                {"simplify_expr": True},
                ["C_1", "+", "C_2", "-", "C_1"],
                [Constant("C_1", value=1.0), Constant("C_2", value=2.0)],
                ["C_2"],
                ["C_2"],
            ),
            ({"simplify_expr": True}, ["X_0", "+", "C_1", "-", "2"], [_fix("C_1", 2.0)], ["X_0"], None),
            (
                {"fold_constants": "default"},
                ["C_0", "*", "C", "*", "X_0"],
                [Constant("C_0", bounds=(0.0, 3.0))],
                ["C", "*", "X_0"],
                None,
            ),
            (
                {"fold_constants": "keep"},
                ["C_0", "*", "C", "*", "X_0"],
                [Constant("C_0", bounds=(0.0, 3.0))],
                ["C_0", "*", "C", "*", "X_0"],
                ["C_0"],
            ),
            (
                {"simplify_expr": True, "canonicalise_constants": True},
                "C_5 * X_0 + C_5 + C_2 - C_2".split(),
                [_fix("C_2", 1.0)],
                ["C_0", "*", "X_0", "+", "C_0"],
                None,
            ),
            (
                {"canonicalise_constants": True},
                ["C_3", "*", "X_0", "+", "C_3"],
                [_fix("C_3", 1.0)],
                ["C_3", "*", "X_0", "+", "C_3"],
                ["C_3"],
            ),
        ],
        ids=[
            "simplify-cancelled",
            "simplify-fixed-combined",
            "fold-default",
            "fold-keep",
            "canonicalise-after-last-spec-drops",
            "canonicalise-skipped-with-spec",
        ],
    )
    def test_specs_of_removed_labels_are_dropped(self, evaluator, expr, specs, expected, kept):
        """Specs of labels that simplify or fold removes are dropped. (clause)"""
        # A fixed spec is used as its value; free_constants is None when no spec remains; with
        # canonicalise_constants the labels are renamed only once no specs are left.
        se = _spec_se(settings=Settings(evaluator=evaluator))
        se.evaluate_expr(Expression(expr, free_constants=specs))
        model = se.models[0]
        lib = se.symbol_library
        assert tokens_to_tree(model.expr, lib).to_list(lib) == tokens_to_tree(expected, lib).to_list(lib)
        assert _labels(model) == kept

    @pytest.mark.parametrize(
        "failure, evaluator, expr, stored, warm",
        [
            (Exception("bad"), {}, ["C", "*", "X_0"], ["C", "*", "X_0"], lambda se: None),
            (PanicException("boom"), {}, ["C", "*", "X_0"], ["C", "*", "X_0"], lambda se: None),
            (
                Exception("bad"),
                {"fold_constants": "keep"},
                ["C", "*", "C", "*", "X_0"],
                ["C", "*", "X_0"],
                lambda se: None,
            ),
            (
                Exception("bad"),
                {"canonicalise_constants": True},
                ["C_3", "*", "X_0", "+", "C_3"],
                ["C_0", "*", "X_0", "+", "C_0"],
                lambda se: None,
            ),
            (Exception("bad"), {}, ["C", "*", "X_0"], ["C", "*", "X_0"], lambda se: se.get_model(["C", "*", "X_0"])),
        ],
        ids=["exception", "panic", "folded", "canonicalised", "after-silent-lookup"],
    )
    def test_simplify_failure_keeps_input_with_warning(self, failure, evaluator, expr, stored, warm):
        """If simplification fails, the input is used, folded, with a warning. (clause)"""
        # A panic in egglog is a pyo3 PanicException, a BaseException, and used to crash the run (regression).
        # A silent lookup that filled the stored-form memory first must not swallow the warning.
        se = _ev(settings=Settings(evaluator={"simplify_expr": True, **evaluator}))
        plain = _ev(settings=Settings(evaluator=evaluator))
        with patch("SRToolkit.evaluation.evaluator.simplify", side_effect=failure):
            with _no_user_warning():
                warm(se)
            with pytest.warns(UserWarning, match="Unable to simplify"):
                model = se.evaluate_expr(expr)
        assert (model.expr, model.error) == (stored, plain.evaluate_expr(expr).error)

    def test_simplify_keyboard_interrupt_propagates(self):
        """A KeyboardInterrupt during simplification is not swallowed. (implied)"""
        se = _ev(settings=Settings(evaluator={"simplify_expr": True}))
        with patch("SRToolkit.evaluation.evaluator.simplify", side_effect=KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                se.evaluate_expr(["C", "*", "X_0"])

    @pytest.mark.parametrize(
        "size, inputs, simplified",
        [
            (100_000, [["X_0"], ["X_0"]], [["X_0"]]),
            (
                100_000,
                [Expression(_E), Expression(_E, free_constants=[_fix("C_0", 2.0)])],
                [_E, _E],
            ),
            (
                2,
                [["X_0"], ["X_1"], ["X_0"], ["X_0", "+", "X_1"], ["X_0"], ["X_1"]],
                [["X_0"], ["X_1"], ["X_0", "+", "X_1"], ["X_1"]],
            ),
        ],
        ids=["repeat", "specs-are-part-of-input", "lru-size-2"],
    )
    def test_stored_form_memory(self, monkeypatch, size, inputs, simplified):
        """Stored forms are remembered per input and specs; LRU is evicted. (clause)"""
        # With a limit of 2, a is used again before c arrives, so c evicts b, not a: simplify runs for
        # a, b, c and then b again.
        monkeypatch.setattr("SRToolkit.evaluation.evaluator._STORED_FORM_CACHE_SIZE", size)
        se = _ev(settings=Settings(evaluator={"simplify_expr": True, "fold_constants": "keep"}))
        with patch("SRToolkit.evaluation.evaluator.simplify", wraps=simplify) as spy:
            for expr in inputs:
                se.stored_tokens(expr)
        assert [list(call.args[0].tokens) for call in spy.call_args_list] == simplified

    # Reason: clause (Stored form: with simplify_expr "a repeated input is not simplified again and
    # gets the same stored form, even with a simplify_max_time limit"): simplify answers differently
    # on its second call, as a time limit can make it; evaluations and lookups all see the first answer.
    def test_repeated_input_is_simplified_once(self):
        """A repeated input is not simplified again and keeps its stored form. (clause)"""
        se = _make_se(settings=Settings(evaluator={"simplify_expr": True}))
        expr = ["X_0", "*", "X_1", "/", "X_0"]
        answers = [Expression(["X_1"], se.symbol_library), Expression(expr, se.symbol_library)]
        with patch("SRToolkit.evaluation.evaluator.simplify", side_effect=answers) as spy:
            se.evaluate_expr(expr)
            stored = [se.stored_tokens(expr), se.check_constraints(expr), se.get_model(expr) is not None]
            se.evaluate_expr(expr)
        assert (spy.call_count, stored, se.trace()) == (1, [["X_1"], ([], []), True], [0, 0])

    @pytest.mark.parametrize(
        "make_se, expr, stored, lookups",
        [
            (
                lambda: _ev(settings=Settings(evaluator={"simplify_expr": True})),
                ["X_0", "*", "X_1", "/", "X_0"],
                ["X_1"],
                [["X_0", "*", "X_1", "/", "X_0"], ["X_1"]],
            ),
            (
                lambda: _ev(settings=Settings(evaluator={"simplify_expr": True, "simplify_max_iterations": 0})),
                ["X_0", "*", "X_1", "/", "X_0"],
                ANY,
                [["X_0", "*", "X_1", "/", "X_0"]],
            ),
            (
                lambda: _ev(settings=Settings(evaluator={"fold_constants": "keep"})),
                ["C", "*", "C", "*", "X_0"],
                ["C", "*", "X_0"],
                [["C", "*", "C", "*", "X_0"], ["C", "*", "X_0"]],
            ),
            (
                lambda: _ev(
                    symbol_library=SymbolLibrary.default_symbols(2, const_symbol="K"),
                    settings=Settings(evaluator={"fold_constants": "keep"}),
                ),
                ["K", "*", "K", "*", "X_0"],
                ["K", "*", "X_0"],
                [["K", "*", "K", "*", "X_0"], ["K", "*", "X_0"]],
            ),
            (
                lambda: _ev(settings=Settings(evaluator={"canonicalise_constants": True})),
                ["C_0", "*", "X_0", "+", "C_0"],
                ["C_0", "*", "X_0", "+", "C_0"],
                [["C_3", "*", "X_0", "+", "C_3"]],
            ),
            (
                lambda: _ev(
                    symbol_library=SymbolLibrary.default_symbols(2, const_symbol="K"),
                    settings=Settings(evaluator={"canonicalise_constants": True}),
                ),
                ["K_0", "*", "X_0", "+", "K_0"],
                ["K_0", "*", "X_0", "+", "K_0"],
                [["K_3", "*", "X_0", "+", "K_3"]],
            ),
        ],
        ids=[
            "simplify",
            "simplify-no-steps",
            "fold-keep",
            "fold-K",
            "canonicalise",
            "canonicalise-K",
        ],
    )
    def test_lookups_find_the_model_from_the_input(self, make_se, expr, stored, lookups):
        """get_model, get_metric and stored_tokens find a model by its input. (clause)"""
        # Lookups use the stored form of evaluate_expr, with the evaluator's library, at no cost.
        se = make_se()
        se.evaluate_expr(expr)
        model = se.models[0]
        assert model.expr == stored
        assert [se.stored_tokens(e) for e in lookups] == [model.expr] * len(lookups)
        assert [se.get_model(e).to_dict() for e in lookups] == [model.to_dict()] * len(lookups)
        assert [se.get_metric(e, "mae") for e in lookups] == [se.get_metric(model.expr, "mae")] * len(lookups)
        assert se.total_evaluations == 1

    @pytest.mark.parametrize(
        "evaluator, stored",
        [
            ({}, ["C_0", "*", "X_0"]),
            ({"fold_constants": "keep"}, ANY),
            ({"simplify_expr": True}, ANY),
        ],
        ids=["plain", "fold", "simplify"],
    )
    def test_stored_tokens_ignores_unfit_specs(self, evaluator, stored):
        """A lookup with specs that do not fit finds nothing, silently. (detail)"""
        # Decided: the specs' values are not checked against default_constant; which tokens
        # stored_tokens returns then is unspecified, but it records nothing and does not warn. With
        # fold_constants such a lookup once raised (regression). C_0 = 9 is outside the bounds (-5, 5).
        se = _spec_se(settings=Settings(evaluator=evaluator))
        expr = Expression(["C_0", "*", "X_0"], free_constants=[Constant("C_0", value=9.0)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert se.stored_tokens(expr) == stored
            assert se.get_model(expr) is None
        assert (len(se.models), se.total_evaluations) == (0, 0)

    def test_simplify_settings_reach_simplify(self, monkeypatch):
        """Every simplify_* setting and fold_constants go to simplify. (clause)"""
        # simplify is replaced at the egglog boundary: limits such as max_time have no deterministic effect.
        seen = {}

        def spy(expr, **kwargs):
            seen.update(kwargs)
            return expr

        monkeypatch.setattr("SRToolkit.evaluation.evaluator.simplify", spy)
        rules = DefaultRules(exclude=["powers"])
        settings_given = {
            "simplify_expr": True,
            "simplify_rules": rules,
            "simplify_max_iterations": 3,
            "simplify_max_nodes": 50,
            "simplify_max_time": 2.5,
            "simplify_fold_aware": False,
            "fold_constants": "keep",
        }
        _ev(settings=Settings(evaluator=settings_given)).evaluate_expr(["X_0"])
        assert seen == {
            "rules": rules,
            "max_iterations": 3,
            "max_nodes": 50,
            "max_time": 2.5,
            "fold": "keep",
            "fold_aware": False,
        }


class TestGetModel:
    def test_get_model_is_free_and_spec_exact(self):
        """get_model costs nothing and matches only the same specs. (clause)"""
        recorder = _Recorder()
        se = _ev()
        se.register_callbacks(recorder)
        expr = ["C_0", "*", "X_1", "-", "X_0"]
        assert se.get_model(expr) is None
        se.evaluate_expr(expr)
        assert se.get_model(expr) == se.models[0]
        assert se.get_model(Expression(expr, se.symbol_library, [Constant("C_0", value=2.0, fixed=True)])) is None
        assert (se.total_evaluations, len(recorder.events)) == (1, 1)

    @pytest.mark.parametrize("method", ["get_model", "stored_tokens", "check_constraints", "get_metric"])
    @pytest.mark.parametrize("expr", ["X_0", None, 42], ids=["str", "None", "int"])
    def test_lookups_reject_non_expression(self, method, expr):
        """Lookups raise TypeError for input that is not an expression. (clause)"""
        with pytest.raises(TypeError, match="Expression"):
            getattr(_ev(), method)(expr)


# ── Skips reported by the approach (count_skip) ────────────────────────────────


class TestSkips:
    def test_count_skip_counts_by_reason(self):
        """Skips are counted by reason, cost no budget, reach on_skip. (clause)"""
        log = _SkipLog()
        se = _ev()
        se.register_callbacks(log)
        se.count_skip("rejected")
        se.count_skip("rejected")
        se.count_skip("x")
        assert (se.skips, se.total_evaluations) == ({"rejected": 2, "x": 1}, 0)
        assert [(e.reason, e.skips_in_a_row) for e in log.skips] == [("rejected", 1), ("rejected", 2), ("x", 3)]
        assert se.get_results()[0].skips == {"rejected": 2, "x": 1}

    # Reason: clause (count_skip: max_consecutive_skips skips in a row stop the run; every counted
    # evaluate_expr call, a cache hit too, resets the count; lookups do not).
    def test_skip_limit_stops_after_that_many_in_a_row(self):
        """max_consecutive_skips in a row stop; evaluations reset. (clause)"""
        se = _ckpt_se(settings=Settings(evaluator={"max_consecutive_skips": 3}))
        for _ in range(2):
            se.count_skip("a")
        se.evaluate_expr(["X_0"])  # new model
        for _ in range(2):
            se.count_skip("a")
        se.evaluate_expr(["X_0"])  # cache hit
        se.count_skip("a")
        se.get_model(["X_0"])  # lookups do not reset the count
        se.check_constraints(["X_0"])
        se.count_skip("a")
        assert not se.should_stop
        se.count_skip("a")
        assert se.stop_reason == "max_consecutive_skips"

    @pytest.mark.parametrize(
        "budget, in_a_row",
        [
            (None, [1, 1, 1]),
            (Budget(proposed=99), [1, 1, 1]),
            (Budget(generated=99), [0, 0, 0]),
            (Budget(unique=99), [1, 2, 1]),
            (Budget(scored=99, time=99), [1, 2, 3]),
        ],
        ids=["none", "proposed", "generated", "unique", "scored"],
    )
    def test_skip_limit_counts_what_uses_no_budget(self, budget, in_a_row):
        """max_consecutive_skips limits the calls and skips that raise no limited count. (clause)"""
        calls = [["X_0"], ["X_0"], ["X_0", "+", "X_0", "+", "X_0"]]  # a new model, a repeat, a rejected one
        seen = []
        for n in (1, 2, 3):
            se, log = _ckpt_se(budget=budget, required_constraints=[MaxTreeSize(3)]), _SkipLog()
            se.register_callbacks(log)
            _evaluate(se, calls[:n])
            se.count_skip("x")
            seen.append(log.skips[0].skips_in_a_row)
        assert seen == in_a_row

    def test_new_step_resets_the_skip_limit_only_with_a_step_budget(self):
        """With a limit on steps, a new step uses budget. (clause)"""
        reasons = []
        for budget in (Budget(steps=9), Budget(proposed=9)):
            se = _ckpt_se(budget=budget, settings=Settings(evaluator={"max_consecutive_skips": 2}))
            for _ in range(3):
                with se.step():
                    se.count_skip("x")
            reasons.append(se.stop_reason)
        assert reasons == [None, "max_consecutive_skips"]

    def test_count_skip_finds_the_model(self):
        """A skip saves and returns the model of its expression, found in its stored form. (clause)"""
        se = _ckpt_se(settings=Settings(evaluator={"simplify_expr": True}))
        model = se.evaluate_expr(["C", "*", "X_0"])
        repeated = se.count_skip("evaluated", ["C", "*", "X_0", "+", "0"])
        assert (repeated, se.count_skip("rejected", ["X_0"]), se.count_skip("not_expression")) == (model, None, None)
        assert (se.history.idx.tolist(), len(se.models)) == ([0, 0, -1, -1], 1)
        se.stop("done")
        assert se.count_skip("evaluated", ["C", "*", "X_0"]) == model  # still looked up, not recorded
        assert se.counts["generated"] == 4

    @pytest.mark.parametrize(
        "evaluator, before, reason",
        [
            ({}, 9999, "max_consecutive_skips"),
            ({"max_consecutive_skips": -1}, 9999, None),
            ({"max_consecutive_skips": 1}, 0, "max_consecutive_skips"),
            ({"max_consecutive_skips": np.int64(1)}, 0, "max_consecutive_skips"),
        ],
        ids=["default-10000", "negative-no-limit", "one", "numpy-one"],
    )
    def test_skip_limit_boundaries(self, evaluator, before, reason):
        """Default 10000 in a row; negative: no limit; 1 is the smallest. (boundary)"""
        # Regression: max_consecutive_skips=None raised ValueError; None means the default.
        se = _ckpt_se(settings=Settings(evaluator=evaluator))
        for _ in range(before):
            se.count_skip("a")
        assert not se.should_stop
        se.count_skip("a")
        assert se.stop_reason == reason

    def test_skip_limit_precedes_callback_stop(self):
        """The skip limit beats a callback's stop; skips after a stop are not recorded. (clause)"""
        # Decided: skips after a stop are neither recorded nor reported to on_skip, without a warning.
        se = _ev(settings=Settings(evaluator={"max_consecutive_skips": 1}))
        se.register_callbacks(_SkipLog(reason="callback"))
        se.count_skip("x")
        se.count_skip("x")
        assert (se.stop_reason, se.skips) == ("max_consecutive_skips", {"x": 1})
        stopped, log = _ev(), _SkipLog(reason="callback")
        stopped.register_callbacks(log)
        stopped.stop("done")
        with _no_user_warning():
            stopped.count_skip("rejected")
        assert (stopped.skips, len(log.skips), stopped.stop_reason) == ({}, 0, "done")

    # Reason: clause (a resume continues from the counts of its snapshot, or from zero without one; a
    # finished run keeps its counts).
    @pytest.mark.parametrize(
        "snapshot, finished, expected, after",
        [
            (True, False, {"rejected": 1}, {"rejected": 1, "evaluated": 1}),
            (False, False, {}, {"evaluated": 1}),
            (True, True, {"rejected": 2}, {"rejected": 2}),
        ],
        ids=["snapshot", "no-snapshot", "finished"],
    )
    def test_resume_restores_the_skips(self, tmp_path, snapshot, finished, expected, after):
        """A resume continues from the skip counts of its snapshot. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        se.evaluate_expr(["X_0"])
        se.count_skip("rejected")
        if snapshot:
            se.save_snapshot(b"state")
            assert Results.from_checkpoint(path)[0].skips == {"rejected": 1}  # saved with the snapshot
        se.count_skip("rejected")  # after the snapshot: a resume redoes it
        se.stop("done" if finished else "interrupted")
        se.close()
        resumed = _ckpt_se(path, resume=True)
        assert resumed.skips == expected
        assert Results.from_checkpoint(path)[0].skips == expected  # the file agrees before any new commit
        assert resumed.get_results()[0].skips == expected
        resumed.count_skip("evaluated")
        assert resumed.skips == after

    # Reason: clause (a resume continues from the skips in a row of its snapshot; one that already
    # meets the limit stops at once, as with the other limits).
    @pytest.mark.parametrize(
        "in_a_row, at_resume, after_one_more",
        [(2, None, "max_consecutive_skips"), (3, "max_consecutive_skips", "max_consecutive_skips")],
        ids=["below", "at-limit"],
    )
    def test_resume_restores_the_skips_in_a_row(self, tmp_path, in_a_row, at_resume, after_one_more):
        """A resume continues from the skips in a row of its snapshot. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path, settings=Settings(evaluator={"max_consecutive_skips": 3}))
        se.evaluate_expr(["X_0"])
        for _ in range(in_a_row):
            se.count_skip("a")
        se.save_snapshot(b"state")
        se.close()
        store = ModelStore(path, "resume")
        store.set_header("stop_reason", None)  # as extend_run does for a finished run
        store.close()
        resumed = _ckpt_se(path, resume=True, settings=Settings(evaluator={"max_consecutive_skips": 3}))
        assert resumed.stop_reason == at_resume
        resumed.count_skip("a")  # below: the 3rd in a row, so the count was restored, not reset
        assert resumed.stop_reason == after_one_more


# ── Callbacks and limits of a run ──────────────────────────────────────────────


class TestCallbacksAndLimits:
    # Regression (code review): without a checkpoint an unsaveable callback config was recorded unchecked,
    # so the run went on and only saving its results raised.
    # Also clause: the first counted call may be count_skip; nothing is counted, and the next call
    # raises again.
    @pytest.mark.parametrize("first_call", _FIRST_CALLS, ids=_FIRST_CALL_IDS)
    @pytest.mark.parametrize("with_checkpoint", [False, True], ids=["in-memory", "checkpoint"])
    def test_unsaveable_callback_config_raises_at_the_first_call(self, tmp_path, with_checkpoint, first_call):
        """An unsaveable callback config raises at the first call. (regression)"""
        se = _ckpt_se(tmp_path / "run.sqlite" if with_checkpoint else None)
        se.register_callbacks(_SetConfig())
        with pytest.raises(TypeError, match="callbacks"):
            first_call(se)
        with pytest.raises(TypeError, match="callbacks"):
            first_call(se)
        assert (se.total_evaluations, se.skips, se.limits[0]["callbacks"]) == (0, {}, None)

    # Reason: clause (the first segment holds the run's limits; its callbacks are recorded at the first
    # counted call, an evaluation or a skip, in the checkpoint too; a callback registered later is not
    # recorded, without a warning; a run without calls keeps its segment with callbacks None, also with
    # seed None).
    @pytest.mark.parametrize(
        "register, act, callbacks, seed",
        [
            (
                lambda: [EarlyStoppingCallback(budget=60)],
                lambda se: se.evaluate_expr(["X_0"]),
                [EarlyStoppingCallback(budget=60).to_dict()],
                0,
            ),
            (
                lambda: [EarlyStoppingCallback(budget=60)],
                lambda se: se.count_skip("rejected"),
                [EarlyStoppingCallback(budget=60).to_dict()],
                0,
            ),
            (lambda: [], lambda se: se.evaluate_expr(["X_0"]), [], 0),
            (
                lambda: [],
                lambda se: (
                    se.evaluate_expr(["X_0"]),
                    se.register_callbacks(_Recorder()),
                    se.evaluate_expr(["C", "*", "X_0"]),
                ),
                [],
                0,
            ),
            (lambda: [], lambda se: None, None, None),
        ],
        ids=["early-eval", "early-skip", "none", "late", "no-call"],
    )
    @pytest.mark.parametrize("with_checkpoint", [False, True], ids=["in-memory", "checkpoint"])
    def test_first_segment_records_limits_and_callbacks(
        self, tmp_path, with_checkpoint, register, act, callbacks, seed
    ):
        """The first segment holds the limits and the first call's callbacks. (clause)"""
        path = tmp_path / "run.sqlite" if with_checkpoint else None
        se = _ckpt_se(path, budget=np.int64(5), success_threshold=0.25, seed=seed)
        assert se.limits[0]["callbacks"] is None  # before the first call
        for cb in register():
            se.register_callbacks(cb)
        with _no_user_warning():
            act(se)
        expected = [
            {
                "calls": 0,
                "budget": Budget(proposed=5).to_dict(),
                "success_threshold": 0.25,
                "callbacks": callbacks,
                "previous_stop_reason": None,
            }
        ]
        assert se.limits == expected
        assert se.get_results()[0].limits == expected
        se.close()
        if with_checkpoint:
            assert Results.from_checkpoint(path)[0].limits == expected

    # Regression (dev-check): recording callbacks in a checkpoint used plain JSON, so a config holding an
    # array raised TypeError at the first evaluation, and tuples came back from the checkpoint as lists.
    def test_callback_configs_round_trip_through_the_checkpoint(self, tmp_path):
        """Callback configs with tuples and arrays survive the checkpoint. (regression)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        se.register_callbacks(_ArrayConfig())
        se.evaluate_expr(["X_0"])
        se.save_snapshot(b"state")
        recorded = se.get_results()[0].limits[0]["callbacks"][0]
        se.close()
        saved = Results.from_checkpoint(path)[0].limits[0]["callbacks"][0]
        for config in (recorded, saved):
            assert config["window"] == (1, 2)
            np.testing.assert_array_equal(config["weights"], [0.5, 1.5])
        se = _ckpt_se(path, resume=True)
        se.register_callbacks(_ArrayConfig())
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the same callbacks: no "callbacks differ" warning
            se.evaluate_expr(["X_0"])

    # Reason: clause (a plain resume with changed limits raises and points to extend_run; other changed
    # settings, which an extension cannot change either, get no such hint).
    @pytest.mark.parametrize(
        "changes, match",
        [
            ({"budget": 10}, "budget. Change limits with Dataset.extend_run"),
            ({"budget": 10, "success_threshold": 0.5}, "budget, success_threshold. Change"),
            ({"seed": 1}, r"seed\.$"),
            (
                {"settings": Settings(evaluator={"max_consecutive_skips": 5})},
                r"max_consecutive_skips\.$",
            ),  # a setting, not a limit
        ],
        ids=["budget", "both-limits", "seed", "skip-limit"],
    )
    def test_resume_with_changed_limits_points_to_extend_run(self, tmp_path, changes, match):
        """A resume with changed limits raises and points to extend_run. (clause)"""
        path = tmp_path / "run.sqlite"
        _saved_run(path, _CALLS[:2], budget=5)
        with pytest.raises(ValueError, match=match):
            _ckpt_se(path, resume=True, **{"budget": 5, **changes})

    # Reason: clause (a plain resume with other callbacks warns and records nothing; the same ones
    # are silent).
    @pytest.mark.parametrize("limit, warned", [(60, []), (120, [True])], ids=["same", "other"])
    def test_resume_with_other_callbacks_warns(self, tmp_path, limit, warned):
        """A resume with other callbacks warns; the same ones are silent. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        se.register_callbacks(EarlyStoppingCallback(budget=60))
        _evaluate(se, _CALLS[:2])
        se.save_snapshot(b"state")
        se.close()
        se = _ckpt_se(path, resume=True)
        se.register_callbacks(EarlyStoppingCallback(budget=limit))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            se.evaluate_expr(["X_0"])
        assert ["callbacks differ" in str(w.message) for w in caught] == warned
        assert se.limits[0]["callbacks"] == [EarlyStoppingCallback(budget=60).to_dict()]

    # Reason: clause (callback states are restored from the snapshot at the first counted call, an
    # evaluation or a skip, before on_skip; a callback without saved state keeps its own).
    @pytest.mark.parametrize(
        "first_call, saved_log, extra_log, skips",
        [
            (lambda se: se.evaluate_expr(["X_0"]), [("set_state", {"seen": 2}), "eval"], ["eval"], {}),
            (lambda se: se.count_skip("rejected"), [("set_state", {"seen": 2})], [], {"rejected": 1}),
        ],
        ids=["evaluate_expr", "count_skip"],
    )
    def test_callback_state_restored_from_snapshot(self, tmp_path, first_call, saved_log, extra_log, skips):
        """Callback states come back at the first counted call after a resume. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        se.register_callbacks(_StateLog())
        _evaluate(se, _CALLS[:2])
        se.save_snapshot(b"state")  # seen = 2
        se.close()
        se = _ckpt_se(path, resume=True)
        saved, extra = _StateLog(), _StateLog()  # the second has no saved state
        for cb in (saved, extra):
            se.register_callbacks(cb)
        first_call(se)
        assert (saved.log, extra.log) == (saved_log, extra_log)
        assert se.skips == skips

    def test_snapshot_before_the_first_call_keeps_callback_states(self, tmp_path):
        """A resumed session that saves a snapshot before any call keeps the saved states. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        se.register_callbacks(_StateLog())
        _evaluate(se, _CALLS[:2])
        se.save_snapshot(b"state")  # seen = 2
        se.close()
        se = _ckpt_se(path, resume=True)
        se.register_callbacks(_StateLog())
        se.save_snapshot(b"state")
        se.close()
        [saved] = ModelStore(path, "read").snapshot.callbacks
        assert saved["state"] == {"seen": 2}


# ── Evaluator.get_metric ───────────────────────────────────────────────────────


class TestGetMetric:
    @pytest.mark.parametrize(
        "make_se, args, expected",
        [
            (_ev, ("mse",), 22 / 4),
            (_ev, (), 1 - 22 / 66.75),
            (_ev, (_max_abs_residual,), 4.0),
            (lambda: _ev(ranking_function=_RenamedRMSE()), ("r2",), 1 - 22 / 66.75),
        ],
        ids=["mse", "default-r2", "callable", "renamed-ranking-with-targets"],
    )
    def test_get_metric_uses_fitted_model(self, make_se, args, expected):
        """get_metric scores the fitted model on X, y without budget. (clause)"""
        # C*X_1 by least squares: C = sum(X_1*y) / sum(X_1^2) = 117/117 = 1; residuals 1, -4, -1, 2:
        # SSE 22, SST 66.75 (mean of y 4.25), largest residual 4. The ranking's flag decides whether it
        # has targets, not its name.
        se = make_se()
        model = se.evaluate_expr(["C", "*", "X_1"])
        assert se.get_metric(["C", "*", "X_1"], *args) == pytest.approx(expected, rel=1e-3)
        assert se.get_metric(["C", "*", "X_1"], "rmse") == pytest.approx(model.error, rel=1e-9)
        assert se.total_evaluations == 1

    @pytest.mark.parametrize(
        "make_se, expr, metric",
        [
            (_ev, _NINE_CONSTANTS, "r2"),
            (_ev, ["X_0"], _raising_metric),
            (
                lambda: Evaluator(
                    _X_BED,
                    None,
                    symbol_library=_LIB_BED,
                    ranking_function="bed",
                    ground_truth=["X_0", "+", "X_1"],
                    seed=0,
                ),
                ["X_0"],
                "r2",
            ),
            (
                lambda: Evaluator(
                    _X, _y, ranking_function="bed", seed=0, settings=Settings(bed={"num_points_sampled": -1})
                ),
                ["X_1", "-", "X_0"],
                "r2",
            ),
            (lambda: _ev(y=None, ground_truth=["X_1", "*", "X_1"]), ["X_0"], "r2"),
        ],
        ids=["not-ok", "metric-raises", "bed", "bed-with-y", "y-generated"],
    )
    def test_get_metric_nan_cases(self, make_se, expr, metric):
        """get_metric gives NaN in the documented cases. (clause)"""
        se = make_se()
        se.evaluate_expr(expr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the raising metric warns
            assert math.isnan(se.get_metric(expr, metric))

    @pytest.mark.parametrize(
        "make_expr, metric, exc, match",
        [
            (lambda lib: ["X_0"], "r2", ValueError, "Expression 'X_0' has not been evaluated"),
            (
                lambda lib: Expression(["C_0", "*", "X_1", "-", "X_0"], lib, [Constant("C_0", value=2.0, fixed=True)]),
                "r2",
                ValueError,
                "has not been evaluated",
            ),
            (lambda lib: ["C_0", "*", "X_1", "-", "X_0"], "nope", ValueError, "Unknown metric"),
            (lambda lib: ["X_0"], "nope", ValueError, "Unknown metric"),  # the metric is checked first
            (
                lambda lib: ["C_0", "*", "X_1", "-", "X_0"],
                3,
                TypeError,
                r"^\[Evaluator\.get_metric\] metric must be a string or a callable",
            ),
        ],
        ids=["not-evaluated", "other-specs", "unknown-name", "unknown-name-not-evaluated", "metric-int"],
    )
    def test_get_metric_invalid_input_raises(self, make_expr, metric, exc, match):
        """An unevaluated model or a bad metric raises. (clause)"""
        se = _ev()
        se.evaluate_expr(["C_0", "*", "X_1", "-", "X_0"])
        with pytest.raises(exc, match=match):
            se.get_metric(make_expr(se.symbol_library), metric)


# ── Evaluator.get_results ──────────────────────────────────────────────────────


class TestGetResults:
    @pytest.mark.parametrize(
        "metadata, dataset_name, remaining",
        [
            ({"dataset_name": "toy", "fold": 3}, "toy", {"fold": 3}),
            ({"dataset_name": "only"}, "only", None),
        ],
        ids=["with-other-keys", "only-dataset-name"],
    )
    def test_get_results_collects_run(self, metadata, dataset_name, remaining):
        """get_results appends the run in place, says 'returned', runs on. (clause)"""
        se = _ev(metadata=metadata)
        se.evaluate_expr(["X_0"])
        se.evaluate_expr(["X_1"])
        se.evaluate_expr(["X_0"])
        results = Results()
        assert se.get_results("A", results=results) is results
        run = results[0]
        assert (len(results), run.num_evaluated, run.evaluation_calls) == (1, 2, 3)
        assert (run.approach_name, run.stop_reason, run.dataset_name, se.should_stop) == (
            "A",
            "returned",
            dataset_name,
            False,
        )
        assert run.metadata == remaining
        assert run.symbol_library is se.symbol_library
        assert 0 < run.wall_time <= se.wall_time
        se.evaluate_expr(["X_0", "+", "X_1"])  # the run goes on; the result is a snapshot
        assert (run.trace(), run.num_evaluated) == ([0, 1, 0], 2)

    @pytest.mark.parametrize(
        "top_k, kept", [(1, 1), (0, 0), (-1, 3), (10, 3)], ids=["one", "zero-none", "negative-all", "larger-all"]
    )
    def test_get_results_top_k(self, top_k, kept):
        """top_k best models are kept as top models; 0 none, negative all. (clause)"""
        se = _ev()
        se.evaluate_expr(["X_0"])
        se.evaluate_expr(["X_1"])
        se.evaluate_expr(_EXACT)
        run = se.get_results(top_k=top_k)[0]
        assert (len(run.top_models()), len(run.all_models)) == (kept, 3)

    # Reason: clause (keep_all_models=False keeps the top_k models and a RunSummary; the result
    # answers as the full one, including ties, a failed model and top_k above the finite models).
    @pytest.mark.parametrize("top_k", [1, 3, 20])
    def test_get_results_compact_answers_like_full(self, top_k):
        """Compact results answer like the full ones from top_k models. (clause)"""
        se = _make_se(seed=0, success_threshold=1e-3)
        for expr in _TIE_CALLS:
            se.evaluate_expr(expr)
        full = se.get_results("A", top_k)[0]
        compact = se.get_results("A", top_k, keep_all_models=False)[0]
        assert compact.summary is not None
        assert compact.all_models == full.top_models(top_k)
        assert (compact.stop_reason, compact.success_threshold, compact.checkpoint) == (full.stop_reason, 1e-3, None)
        assert compact.symbol_library is se.symbol_library
        # Errors: X_1 2.35 < C 4.09 < X_0 4.69 (length 1), X_0*X_1 31.7 (length 3), the last 6e-9.
        assert [m.expr for m in compact.pareto_front()] == [["X_1"], ["C", "*", "X_1", "-", "X_0"]]
        budgets = range(-1, len(_TIE_CALLS) + 3)
        np.testing.assert_equal(result_answers(compact, top_k, budgets), result_answers(full, top_k, budgets))

    @pytest.mark.parametrize("top_k", [0, -1])
    def test_compact_rejects_nonpositive_top_k(self, top_k):
        """Compact results need a positive top_k. (clause)"""
        se = _ev()
        se.evaluate_expr(["X_0"])
        with pytest.raises(ValueError, match="top_k"):
            se.get_results(top_k=top_k, keep_all_models=False)


class TestReevaluate:
    """Setup of most tests: y = 2*x and C in [0, 1], so the search ends at C = 1 with error _RMS_X."""

    def test_reevaluate_puts_better_constants_in_the_results(self):
        """Better constants replace the model's in the results only. (clause)"""
        se = _bounded_se([_CX0])
        model = se.reevaluate(_CX0, [2])
        assert (model.error, model.parameters.tolist(), model.ranking_data) == (0.0, [2.0], {})
        assert model.parameters.dtype == float  # also for ints
        assert model.search_error == pytest.approx(_RMS_X, abs=1e-5)
        assert model.search_parameters == pytest.approx([1.0], abs=1e-5)
        run = se.get_results()[0]
        assert (run.all_models, run.min_error, run.success) == ([model], 0.0, True)
        model.error = model.parameters[0] = 9.0  # a copy: the results do not change
        [stored] = se.get_results()[0].all_models
        assert (stored.error, stored.parameters.tolist()) == (0.0, [2.0])

    @pytest.mark.parametrize(
        "second, kept",
        [(1.75, 1.75), (1.25, 1.5), (2.5, 1.5)],
        ids=["better-again", "worse-again", "equal-again"],
    )
    def test_reevaluate_keeps_the_best_constants_and_the_search_values(self, second, kept):
        """Only an error below the current one counts; search_* stay. (clause)"""
        se = _bounded_se([_CX0])
        se.reevaluate(_CX0, [1.5])
        model = se.reevaluate(_CX0, [second])
        assert model.parameters.tolist() == [kept]
        assert model.error == pytest.approx((2 - kept) * _RMS_X)
        assert model.search_error == pytest.approx(_RMS_X, abs=1e-5)
        assert model.search_parameters == pytest.approx([1.0], abs=1e-5)
        assert se.get_results()[0].all_models == [model]

    @pytest.mark.parametrize(
        "make_kwargs, expr, parameters, warning",
        [
            (dict, _CX0, [0.5], None),
            (dict, ["X_0"], [], None),
            (lambda: {"required_constraints": [OutputBounds([[1.0]], upper=1.5)]}, _CX0, [2.0], None),
            (lambda: {"required_constraints": [_BoomAbove()]}, _CX0, [2.0], "boom"),
            (
                lambda: {
                    "ranking_function": _ScriptedRanking(
                        RankingResult(score=1.0, parameters=np.array([1.0])), RuntimeError("boom")
                    )
                },
                _CX0,
                [2.0],
                "boom",
            ),
            (
                lambda: {
                    "ranking_function": _ScriptedRanking(
                        RankingResult(score=1.0, parameters=np.array([1.0])),
                        RankingResult(score=0.1, parameters=np.array([2.0]), status="rejected"),
                    )
                },
                _CX0,
                [2.0],
                None,
            ),
            # Rejected for C = 1; C = 2 would pass, but the model stays rejected.
            (lambda: {"required_constraints": [OutputBounds([[1.0]], lower=1.5)]}, _CX0, [2.0], None),
            # Decided: a failed model is returned before its parameters are checked.
            (dict, ["X_0", "+"], [1.0], None),
        ],
        ids=[
            "worse",
            "no-constants",
            "required-post-fails",
            "required-post-raises",
            "ranking-raises",
            "ranking-rejects",
            "rejected-model",
            "invalid-model",
        ],
    )
    def test_reevaluate_leaves_the_model_unchanged(self, make_kwargs, expr, parameters, warning):
        """Constants not kept, or a failed model, change nothing. (clause)"""
        se = _bounded_se([expr], **make_kwargs())
        before = result_dict(se.get_results()[0])
        with pytest.warns(UserWarning, match=warning) if warning else nullcontext():
            model = se.reevaluate(expr, parameters)
        assert (model, model.search_error) == (se.get_model(expr), None)
        assert result_dict(se.get_results()[0]) == before

    @pytest.mark.parametrize(
        "bounds, before, after",
        [
            ({"upper": 1.5}, ["pre"], ["pre", "post"]),
            ({"lower": 1.5}, ["pre", "post"], ["pre"]),
        ],
        ids=["appears", "disappears"],
    )
    def test_reevaluate_updates_advisory_post_violations(self, bounds, before, after):
        """Post-check violations are those of the new constants. (clause)"""
        # At x = 1 the output is 1 in the search and 2 after, 0.5 from the bound; 3 nodes exceed the limit by 1.
        amounts = [1.0, 0.5]
        se = _bounded_se([_CX0], advisory_constraints=[MaxTreeSize(2), OutputBounds([[1.0]], **bounds)])
        se.reevaluate(_CX0, [2.0])
        searched, final = se.get_model(_CX0), se.get_results()[0].all_models[0]
        assert [v.stage for v in searched.advisory_violations] == before
        assert [v.stage for v in final.advisory_violations] == after
        assert [v.amount for v in searched.advisory_violations] == pytest.approx(amounts[: len(before)], abs=1e-5)
        assert [v.amount for v in final.advisory_violations] == pytest.approx(amounts[: len(after)])

    def test_reevaluate_is_not_a_part_of_the_search(self, tmp_path):
        """Models, trace, counts, callbacks and checkpoint stay. (clause)"""
        path, recorder = tmp_path / "run.sqlite", _Recorder()
        se = _bounded_se([], stop=False, budget=3, checkpoint=path)
        se.register_callbacks(recorder)
        _evaluate(se, [["X_0"], _CX0, ["X_0"]])
        searched = _snapshot(se)
        events, best = list(recorder.events), list(recorder.best)
        se.reevaluate(_CX0, [2.0])
        run = se.get_results()[0]  # commits the checkpoint
        assert (_snapshot(se), se.total_evaluations) == (searched, 3)
        assert se.get_model(_CX0).to_dict() == searched[0][1]
        assert (recorder.events, recorder.best) == (events, best)
        assert (run.stop_reason, run.success, run.calls_to_threshold()) == ("budget:proposed", True, None)
        se.close()
        resumed = _bounded_se([], stop=False, budget=3, checkpoint=path, resume=True)
        assert _snapshot(resumed) == searched
        assert resumed.reevaluate(_CX0, [2.0]).error == 0.0
        resumed.close()

    @pytest.mark.parametrize(
        "extra_symbol, X, y, tokens, specs, parameters",
        [
            (False, _X, 2 * _X[:, 0] + 3 * _X[:, 1] + 12, _MIXED, None, [2.0, 3.0, 4.0]),
            (
                False,
                _X,
                2 * _X[:, 0] + 3 * _X[:, 1] + 12,
                _MIXED,
                (Constant("C_0", bounds=(0.0, 1.0)),),
                [2.0, 3.0, 4.0],
            ),
            (True, _X3, 2 * _X3[:, 0] + 10, ["C", "*", "X_0", "+", "C_0"], None, [2.0]),
        ],
        ids=["bare-repeated-labelled", "with-spec", "C_0-is-a-symbol"],
    )
    def test_reevaluate_fixes_each_parameter_in_order(self, extra_symbol, X, y, tokens, specs, parameters):
        """The ranking gets each value as a fixed spec, in label order. (clause)"""
        # Integers, so the right order is exact and any other gives an error above 0.
        lib = SymbolLibrary.default_symbols(X.shape[1])
        if extra_symbol:
            lib.add_symbol("C_0", "lit", 5, "10.0")
        ranking = _ExprRecordingRanking()
        expr = tokens if specs is None else Expression(tokens, lib, specs)
        se = _bounded_se([expr], X, y, symbol_library=lib, ranking_function=ranking)
        model = se.reevaluate(expr, parameters)
        assert (model.error, model.parameters.tolist()) == (0.0, parameters)
        assert (model.expr, model.free_constants) == (tokens, specs)
        resolved = ranking.received[-1].resolve(se.background_knowledge.default_constant)
        assert [(c.fixed, c.value) for c in resolved] == [(True, value) for value in parameters]

    def test_reevaluate_takes_only_the_stored_expression(self):
        """The stored form is taken as it is, not simplified again. (clause)"""
        given_expr = ["C", "*", "X_0", "+", "C", "*", "X_0", "+", "X_0"]
        stored = ["C", "*", "X_0", "+", "X_0"]
        simplify_once = {"simplify_expr": True, "fold_constants": "default", "simplify_max_iterations": 1}
        se = _bounded_se([given_expr, _CX0], y=5 * _X3[:, 0], settings=Settings(evaluator=simplify_once))
        # Simplifying the stored form again would give the other model.
        assert (se.stored_tokens(given_expr), se.stored_tokens(stored)) == (stored, _CX0)
        model = se.reevaluate(stored, [4.0])
        assert (model.expr, model.error) == (stored, 0.0)  # 4*x + x = 5*x
        assert se.get_results()[0].all_models == [model, se.models[1]]
        with pytest.raises(ValueError, match="stored"):
            se.reevaluate(given_expr, [2.0, 2.0])

    def test_reevaluate_without_targets_only_stores_constants(self):
        """Without targets, constants are stored but not scored. (clause)"""
        # Decided: nothing is checked either. C = 3 breaks the required bound and meets the advisory one.
        ranking = _CountingRanking()
        se = _bounded_se(
            [_CX0],
            ranking_function=ranking,
            required_constraints=[OutputBounds([[1.0]], upper=2.5)],
            advisory_constraints=[OutputBounds([[1.0]], lower=2.5)],
        )
        searched = se.get_model(_CX0)
        assert len(searched.advisory_violations) == 1
        third = dataclasses.replace(
            searched, parameters=np.array([3.0]), search_error=0.5, search_parameters=np.array([2.0])
        )
        assert se.reevaluate(_CX0, [3.0]) == third
        assert se.get_results()[0].all_models == [third]
        fourth = dataclasses.replace(third, parameters=np.array([4.0]))  # still with the search's values
        assert se.reevaluate(_CX0, [4.0]) == fourth
        assert (searched.error, searched.ranking_data, ranking.calls) == (0.5, {"k": 1}, 1)

    @pytest.mark.parametrize(
        "stop, expr, parameters, exc, match",
        [
            (False, _BOUNDED_E, [2.0], RuntimeError, "stop"),
            (True, ["X_0"], [], ValueError, "stored"),
            (True, _E, [2.0], ValueError, "stored"),
            (True, _BOUNDED_E, [2.0, 3.0], ValueError, "parameters"),
            (True, _BOUNDED_E, [float("nan")], ValueError, "parameters"),
            (True, "C_0*X_0", [2.0], TypeError, "Expression"),
        ],
        ids=["not-stopped", "not-evaluated", "other-specs", "wrong-length", "nan", "str"],
    )
    def test_reevaluate_invalid_input_raises(self, stop, expr, parameters, exc, match):
        """A running search, unknown model or bad parameters raise. (clause)"""
        se = _bounded_se([_BOUNDED_E], stop=stop)
        with pytest.raises(exc, match=match):
            se.reevaluate(expr, parameters)


# ── Checkpoints and snapshots ──────────────────────────────────────────────────


class TestCheckpoints:
    def setup_method(self):
        _SCORED.clear()

    @pytest.mark.parametrize("signal_after", [3, 4], ids=["mid-step", "end-of-step"])
    def test_resumed_run_equals_uninterrupted_run(self, tmp_path, signal_after):
        """A run interrupted and resumed equals the uninterrupted run. (clause)"""
        straight, _ = _stepped(budget=10)
        path = tmp_path / "run.sqlite"
        first, _ = _stepped(path, signal_after=signal_after, budget=10)
        assert (first.stop_reason, first.total_evaluations) == ("interrupted", 4)  # the step was completed
        first.close()
        np.random.seed(123)  # the resumed run must not depend on the random states left behind
        random.seed(123)
        se, approach = _stepped(path, resume=True, budget=10)
        assert approach.started is False  # continued from the snapshot
        assert _snapshot(se) == _snapshot(straight)
        assert result_dict(se.get_results()[0]) == result_dict(straight.get_results()[0])

    @pytest.mark.parametrize("keep_all_models", [True, False], ids=["full", "compact"])
    def test_checkpoint_matches_memory_run(self, tmp_path, keep_all_models):
        """A checkpoint committed at stop gives the memory run's results. (clause)"""
        path = tmp_path / "run.sqlite"
        memory, saved = _ckpt_se(metadata={"source": "toy"}), _ckpt_se(path, metadata={"source": "toy"})
        _evaluate(memory, _CALLS)
        _evaluate(saved, _CALLS)
        memory.stop("done")
        saved.stop("done")
        expected = memory.get_results("A", top_k=2, keep_all_models=keep_all_models)[0].to_dict()
        actual = Results.from_checkpoint(path, "A", top_k=2, keep_all_models=keep_all_models)[0].to_dict()
        ignored = {"wall_time", "checkpoint"}
        assert {k: v for k, v in actual.items() if k not in ignored} == {
            k: v for k, v in expected.items() if k not in ignored
        }
        saved.close()

    @pytest.mark.parametrize(
        "kwargs, session, expected",
        [
            (
                {},
                lambda se: (
                    _evaluate(se, [["X_0"], ["C", "*", "X_0"]]),
                    se.save_snapshot(b"s"),
                    _evaluate(se, [["X_0", "+", "C"], ["X_0", "*", "X_0"]]),
                ),
                (b"s", 2, 2, None),
            ),
            ({}, lambda se: _evaluate(se, [["X_0"], ["C", "*", "X_0"]]), (None, 0, 0, None)),
            (
                {},
                lambda se: (_evaluate(se, [["X_0"]]), se.save_snapshot(b"s"), se.stop("done")),
                (b"s", 1, 1, "done"),
            ),
            ({"budget": 4}, lambda se: _evaluate(se, _CALLS[:4]), (None, 4, 3, "budget:proposed")),
            ({"success_threshold": 100.0}, lambda se: _evaluate(se, [["X_0"]]), (None, 1, 1, "success_threshold")),
            (
                {},
                lambda se: (SteppedApproach(stop_after_asks=2).run(se, seed=0), se.get_results()),
                (ANY, 4, ANY, "returned"),
            ),
            (
                {},
                lambda se: (
                    _evaluate(se, _CALLS[:2]),
                    se.save_snapshot(b"state"),
                    _evaluate(se, _CALLS[2:4]),
                    se.stop("done"),
                ),
                (b"state", 4, 3, "done"),
            ),
            ({}, lambda se: (_evaluate(se, _CALLS[:4]), se.stop("done")), (None, 4, 3, "done")),
        ],
        ids=[
            "from-snapshot",
            "no-snapshot-starts-over",
            "finished-stays-stopped",
            "finished-budget",
            "finished-threshold",
            "finished-returned",
            "finished-kept-whole-with-snapshot",
            "finished-kept-whole-no-snapshot",
        ],
    )
    def test_resume_starting_point(self, tmp_path, kwargs, session, expected):
        """Resume goes back to the last snapshot; a finished run stays. (clause)"""
        # A finished run is not cut back to its snapshot, nor emptied without one (a search approach).
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path, **kwargs)
        session(se)
        se.close()
        resumed = _ckpt_se(path, resume=True, **kwargs)
        state = getattr(resumed.resumed_from, "state", None)
        assert (state, resumed.total_evaluations, len(resumed.models), resumed.stop_reason) == expected

    @pytest.mark.parametrize(
        "limits, reason",
        [
            ({"success_threshold": 0.5}, "success_threshold"),
            ({"budget": 2}, "budget:proposed"),
            ({"success_threshold": 0.0}, None),  # error 0.0 is not strictly below 0.0
        ],
        ids=["threshold", "budget", "error-equals-threshold"],
    )
    def test_resume_meeting_a_limit_starts_stopped(self, tmp_path, limits, reason):
        """A resumed run that already meets a limit starts stopped. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path, **limits)
        _evaluate(se, [["X_0"], ["X_0", "+", "X_0"]])  # the 2nd call fits y = 2 X_0 exactly: error 0.0
        se.save_snapshot(b"s")
        se.close()
        store = ModelStore(path, "resume")
        store.set_header("stop_reason", None)  # as extend_run does when only the callbacks change
        store.close()
        resumed = _ckpt_se(path, resume=True, **limits)
        assert (resumed.stop_reason, resumed.total_evaluations) == (reason, 2)

    def test_time_budget_counts_until_the_snapshot(self, tmp_path, monkeypatch):
        """Earlier sessions count up to their snapshot; a resume with no time left starts stopped. (clause)"""
        now = [0.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
        path, reasons = tmp_path / "run.sqlite", []
        for start in (0.0, 100.0, 200.0):  # each session is saved after 4 s and killed after 7 s
            now[0] = start
            se = _ckpt_se(path, resume=start > 0, budget=Budget(time=8))
            reasons.append(se.stop_reason)
            now[0] += 4
            if se.stop_reason is None:
                se.save_snapshot(b"state")
            now[0] += 3
            se.close()
        assert reasons == [None, None, "budget:time"]

    def test_crash_resumes_from_last_snapshot(self, tmp_path, monkeypatch):
        """Models committed after the snapshot are cut back by a resume. (clause)"""
        # They stay readable until then, but a resume rewinds to the snapshot.
        now = [0.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        _evaluate(se, _CALLS[:2])
        se.save_snapshot(b"state")
        now[0] = 30.0
        _evaluate(se, _CALLS[2:4])  # a commit is due at the third call, the fourth stays pending
        crash = tmp_path / "crash"
        crash.mkdir()
        for suffix in ("", "-wal", "-shm"):  # the files as a crash would leave them
            if os.path.exists(f"{path}{suffix}"):
                shutil.copy(f"{path}{suffix}", crash / f"run.sqlite{suffix}")
        se.close()
        assert Results.from_checkpoint(crash / "run.sqlite")[0].trace() == [0, 1, 0]
        resumed = _ckpt_se(crash / "run.sqlite", resume=True)
        assert (resumed.resumed_from.state, resumed.resumed_from.num_calls) == (b"state", 2)
        assert (resumed.trace(), resumed.total_evaluations, resumed.stop_reason) == ([0, 1], 2, None)
        assert Results.from_checkpoint(crash / "run.sqlite")[0].trace() == [0, 1]  # rewound and committed

    def test_resume_restores_best_error(self, tmp_path):
        """A resumed run remembers its best error: a worse model is no best. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        _evaluate(se, [["X_0", "+", "C"], ["X_0"]])  # best error sqrt(2/3)
        se.save_snapshot(b"state")
        se.close()
        se = _ckpt_se(path, resume=True)
        cb = _StateLog()
        se.register_callbacks(cb)
        se.evaluate_expr(["C"])  # error sqrt(8/3): not a new best
        first = list(cb.log)
        se.evaluate_expr(["C", "*", "X_0"])  # error ~0
        assert (first, sorted(cb.log[len(first) :])) == (["eval"], ["best", "eval"])

    def test_snapshot_holds_state_callbacks_rngs_and_skips(self, tmp_path):
        """A snapshot holds the state, callback states, global RNGs and skips. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        cb = _StateLog()
        se.register_callbacks(cb)
        _evaluate(se, _CALLS[:2])
        se.count_skip("x")
        se.count_skip("x")
        np.random.seed(1)
        se.save_snapshot(b"state")
        expected = np.random.random()
        snap = ModelStore(path, "read").snapshot
        assert (snap.state, snap.num_calls, snap.num_models, snap.callbacks) == (
            b"state",
            2,
            2,
            CallbackDispatcher([cb]).get_state(),
        )
        se.close()
        np.random.seed(99)
        resumed = _ckpt_se(path, resume=True)
        model_store._restore_rngs(resumed.resumed_from.rngs)  # what the Approach step loop does on resume
        assert (np.random.random(), resumed.skips) == (expected, {"x": 2})

    @pytest.mark.parametrize(
        "started, resumed, match",
        [
            ({}, {"X": _CX + 1}, r"\bX\b"),
            ({}, {"y": _CY + 1}, r"\by\b"),
            ({}, {"ground_truth": ["C", "*", "X_0"]}, "ground_truth"),
            ({}, {"ranking_function": _CountingRMSE()}, "ranking_function"),
            # Settings are compared whether the ranking reads them or not: this one is not read, so it warns.
            pytest.param(
                {},
                {"settings": Settings(minimize={"max_iter": 50})},
                r"minimize\.max_iter",
                marks=pytest.mark.filterwarnings("ignore:.*minimize:UserWarning"),
            ),
            ({}, {"settings": Settings(evaluator={"simplify_expr": True})}, r"evaluator\.simplify_expr"),
            ({}, {"settings": Settings(evaluator={"canonicalise_constants": True})}, "canonicalise_constants"),
            (
                {},
                {"settings": Settings(evaluator={"simplify_rules": DefaultRules(exclude=["powers"])})},
                "simplify_rules",
            ),
            (
                {},
                {
                    "settings": Settings(
                        evaluator={"fold_constants": "none", "simplify_expr": False},
                        levenberg_marquardt={"max_steps": 50},
                    )
                },
                "max_steps",
            ),
            ({}, {"required_constraints": [MaxTreeDepth(10)]}, "required_constraints"),
            ({}, {"advisory_constraints": [MaxTreeDepth(10)]}, "advisory_constraints"),
            (
                {},
                {"symbol_library": SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=1)},
                "symbol_library",
            ),
            ({}, {"constant_bounds": (-1.0, 1.0)}, "default_constant"),
            ({}, {"seed": 1}, "seed"),
            ({}, {"budget": 7}, "budget"),  # no unmarked extended runs
            ({}, {"success_threshold": 0.5}, "success_threshold"),
            ({}, {"samplers": [UniformSampling(0.0, 1.0)]}, "samplers"),  # the library has X's one variable
            # The same default spec, so only the bounds differ.
            ({}, {"default_constant": uniform_default((-5, 5)), "constant_bounds": (-1.0, 1.0)}, "constant_bounds"),
            (
                {},
                {
                    "ground_truth": Expression(
                        ["C_0", "*", "X_0"], free_constants=[Constant("C_0", value=1.0, fixed=True)]
                    )
                },
                "ground_truth_constants",
            ),
            ({}, {"settings": Settings(custom=_FingerprintSection(a=2.0))}, r"custom\.a"),
            ({}, {"settings": Settings(estimation={"num_starts": 1})}, r"estimation\.num_starts"),
            ({}, {"settings": Settings(estimation={"estimator_class": "minimize"})}, r"estimation\.estimator_class"),
            # A number of starts left at None (2 for "minimize") is not that of a 2.0 run (1).
            (
                {"settings": Settings(estimation={"estimator_class": "minimize"})},
                {"settings": Settings(estimation={"estimator_class": "minimize", "num_starts": 1})},
                r"estimation\.num_starts",
            ),
            # The limits are compared as the MaxConstants / MaxTreeSize they add, not as settings; the
            # settings after them are still compared.
            (
                {},
                {"settings": Settings(evaluator={"max_constants": 3, "max_expr_length": 20, "ranking_seed": 1})},
                r"(?s)\A(?!.*evaluator\.max_)(?=.*evaluator\.ranking_seed).*required_constraints",
            ),
            # A part given at the start and given again with another value is a change.
            (
                {"ground_truth": Expression(_GT_TOKENS, free_constants=[_GT_A])},
                {"ground_truth": Expression(_GT_TOKENS, free_constants=[Constant("C_0", value=3.0, fixed=True)])},
                "ground_truth_constants",
            ),
            (
                {"settings": Settings(levenberg_marquardt={"max_steps": 50})},
                {"settings": Settings(levenberg_marquardt={"max_steps": 60})},
                r"levenberg_marquardt\.max_steps",
            ),
            # Accepted: a setting left out, passed at its default or as None is no change (regression:
            # the fingerprint hashed settings as passed). The defaults are the evaluator's own, simplify's
            # for simplify_*, the ranking's default_settings, and DefaultRules() for simplify_rules;
            # values compare as saved, so a tuple equals a list; snapshot_interval is not checked, and
            # limits and default_constant are checked on their own.
            ({}, {"settings": Settings(evaluator={"simplify_expr": False})}, None),
            ({}, {"settings": Settings(minimize={"method": "L-BFGS-B"})}, None),
            ({}, {"settings": Settings(evaluator={"simplify_max_iterations": 30, "simplify_fold_aware": True})}, None),
            ({}, {"settings": Settings(evaluator={"max_consecutive_skips": 10000})}, None),
            ({}, {"constant_bounds": [-5, 5]}, None),
            (
                {"ranking_function": "bed", "ground_truth": ["C", "*", "X_0"]},
                {
                    "ranking_function": "bed",
                    "ground_truth": ["C", "*", "X_0"],
                    "settings": Settings(bed={"num_consts_sampled": 32}, evaluator={"backend": "stack"}),
                },
                None,
            ),
            ({}, {"snapshot_interval": 10}, None),
            ({}, {"settings": Settings(evaluator={"canonicalise_constants": False, "fold_constants": "none"})}, None),
            ({}, {"settings": Settings(evaluator={"max_constants": 8})}, None),
            ({}, {"default_constant": uniform_default((-5, 5))}, None),
            ({}, {"settings": Settings(evaluator={"simplify_rules": DefaultRules()})}, None),
            ({}, {"settings": Settings(custom=_FingerprintSection())}, None),
            (
                {"ground_truth": Expression(_GT_TOKENS, free_constants=[_GT_A, _GT_B])},
                {"ground_truth": Expression(_GT_TOKENS, free_constants=[_GT_B, _GT_A])},
                None,
            ),
            ({"ground_truth": _GT_TOKENS}, {"ground_truth": Expression(_GT_TOKENS)}, None),
            (
                {"symbol_library": SymbolLibrary.default_symbols(1), "samplers": [UniformSampling(0.0, 1.0)]},
                {"symbol_library": SymbolLibrary.default_symbols(1), "samplers": {"X_0": UniformSampling(0.0, 1.0)}},
                None,
            ),
            (
                {"ranking_function": _NO_THRESHOLD_RANKING},
                {"ranking_function": _NO_THRESHOLD_RANKING},
                None,
            ),
            # The holdout section only scores the test split after the run, so it is no change.
            ({}, {"settings": Settings(holdout={"enabled": False, "metric": "r2", "scope": "top"})}, None),
            # Nor is the refit section: it only changes the constants after the run.
            (
                {},
                {"settings": Settings(refit={"enabled": False, "scope": "top", "steps": [{"settings": Settings()}]})},
                None,
            ),
        ],
        ids=[
            "X",
            "y",
            "ground_truth",
            "ranking",
            "unused-setting",
            "evaluator-setting",
            "canonicalise",
            "rules",
            "changed-after-defaults",
            "required",
            "advisory",
            "symbols",
            "default_constant",
            "seed",
            "budget:proposed",
            "success_threshold",
            "samplers",
            "constant_bounds",
            "ground_truth_constants",
            "custom-section",
            "num_starts",
            "estimator_class",
            "minimize-default-num_starts",
            "limits-as-constraints",
            "given-ground-truth-constants-changed",
            "given-setting-changed",
            "ok-default-bool",
            "ok-default-str",
            "ok-simplify-defaults",
            "ok-evaluator-defaults",
            "ok-tuple-as-list",
            "ok-bed-defaults",
            "ok-snapshot-interval",
            "ok-protocol-defaults",
            "ok-limit-default",
            "ok-default-constant",
            "ok-default-rules",
            "ok-custom-section-default",
            "ok-gt-constants-any-order",
            "ok-gt-list-as-expression",
            "ok-samplers-sequence-as-mapping",
            "ok-no-threshold",
            "ok-holdout-section",
            "ok-refit-section",
        ],
    )
    def test_resume_compares_the_fingerprint(self, tmp_path, started, resumed, match):
        """A resume must match the saved run in every part that changes it. (clause)"""
        path = tmp_path / "run.sqlite"
        base = {"X": _CX, "y": _CY, "seed": 0}
        se = Evaluator(**{**base, **started}, checkpoint=path)
        se.evaluate_expr(["X_0"])
        se.close()
        with pytest.raises(ValueError, match=match) if match else nullcontext() as info:
            Evaluator(**{**base, **resumed}, checkpoint=path, resume=True).close()
        assert info is None or "differ from the saved run" in str(info.value)
        Evaluator(**{**base, **started}, checkpoint=path, resume=True).close()  # the file is kept

    @pytest.mark.parametrize(
        "own, saved_parts, refused, match",
        [
            (1, set(), {}, r'estimation\.estimator_class, estimation\.num_starts\b.*"minimize"'),
            (
                2,
                {"estimation.num_starts"},
                {"estimator_class": "minimize", "num_starts": 1},
                r"saved run: estimation\.num_starts\b",
            ),
        ],
        ids=["default", "own-num_starts"],
    )
    def test_resume_of_2_0_checkpoint_needs_its_estimator(self, tmp_path, own, saved_parts, refused, match):
        """A 2.0 run resumes only with "minimize" and its own num_starts, 1 by default. (clause)"""
        path = tmp_path / "run.sqlite"
        settings = Settings(estimation={"estimator_class": "minimize", "num_starts": own})
        se = Evaluator(_CX, _CY, seed=0, settings=settings, checkpoint=path)
        saved = se._store.get_header("fingerprint", {})
        se.close()
        # The file is as 2.0 wrote it: no estimator, and num_starts only if the run set it.
        assert {part for part in saved if part.startswith("estimation.")} == saved_parts
        with pytest.raises(ValueError, match=match):
            Evaluator(_CX, _CY, seed=0, settings=Settings(estimation=refused), checkpoint=path, resume=True)
        Evaluator(_CX, _CY, seed=0, settings=settings, checkpoint=path, resume=True).close()

    @pytest.mark.parametrize(
        "prepare, kwargs, exc, match, left",
        [
            (lambda p: p.write_bytes(b"junk"), {}, FileExistsError, None, b"junk"),
            (lambda p: None, {"resume": True}, FileNotFoundError, None, None),
            (lambda p: p.write_text("keep"), {"resume": True}, ValueError, "checkpoint", b"keep"),
            (_saved_run, {"resume": True, "X": _CX + 1}, ValueError, "X", ANY),
            (
                _saved_run,
                {"resume": True, "settings": Settings(evaluator={"max_consecutive_skips": 5})},
                ValueError,
                "evaluator.max_consecutive_skips",
                ANY,
            ),
            (_saved_run, {"resume": True, "budget": 10}, ValueError, "budget", ANY),
            (lambda p: None, {"budget": 0}, ValueError, "proposed", None),
            (lambda p: None, {"metadata": {"f": object()}}, TypeError, "metadata", None),
        ],
        ids=[
            "exists",
            "missing",
            "not-a-checkpoint",
            "other-data",
            "other-setting",
            "other-budget",
            "constructor-fails",
            "unsaveable-metadata",
        ],
    )
    def test_checkpoint_open_errors(self, tmp_path, prepare, kwargs, exc, match, left):
        """An unusable checkpoint raises; no file is made or changed. (clause)"""
        path = tmp_path / "run.sqlite"
        prepare(path)
        args = dict(seed=0, success_threshold=-1, ranking_function=_CountingRMSE(), checkpoint=path)
        args.update(kwargs)
        with pytest.raises(exc, match=match):
            Evaluator(args.pop("X", _CX), _CY, **args)
        assert _file_bytes(path) == left
        assert sorted(p.name for p in tmp_path.iterdir()) == (["run.sqlite"] if path.exists() else [])  # no -wal/-shm

    @pytest.mark.parametrize(
        "kwargs, now, act, due",
        [
            ({"snapshot_interval": 1e-9}, 1.0, lambda se: None, False),
            ({"snapshot_interval": None}, 1e9, lambda se: se.evaluate_expr(["X_0"]), False),
            ({"snapshot_interval": 1e-9}, 1.0, lambda se: se.evaluate_expr(["X_0"]), True),
            (
                {"snapshot_interval": 1e-9},
                1.0,
                lambda se: (se.evaluate_expr(["X_0"]), se.save_snapshot(b"s")),
                False,
            ),
            ({}, 299.0, lambda se: se.evaluate_expr(["X_0"]), False),
            ({}, 300.0, lambda se: se.evaluate_expr(["X_0"]), True),
        ],
        ids=["no-call-yet", "interval-none", "due", "just-saved", "default-interval-299s", "default-interval-300s"],
    )
    @pytest.mark.parametrize("with_checkpoint", [True, False], ids=["checkpoint", "no-checkpoint"])
    def test_snapshot_due(self, tmp_path, monkeypatch, with_checkpoint, kwargs, now, act, due):
        """A snapshot is due after the interval once a call was counted. (clause)"""
        # Without a checkpoint a snapshot is never due and save_snapshot does nothing. The default
        # interval is 300 s.
        clock = [0.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: clock[0])
        se = _ckpt_se(tmp_path / "run.sqlite" if with_checkpoint else None, **kwargs)
        act(se)
        clock[0] = now
        assert se.snapshot_due is (due and with_checkpoint)
        assert se.save_snapshot(b"s") is None
        se.close()

    def test_unsaveable_callback_state_raises_at_snapshot(self, tmp_path):
        """An unsaveable callback state raises at the snapshot. (regression)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        se.register_callbacks(_StateLog(state={"f": object()}))
        se.evaluate_expr(["X_0"])
        se.count_skip("rejected")
        with pytest.raises(TypeError):
            se.save_snapshot(b"state")
        se.close()
        # Code review: the snapshot's skip counts were saved although the snapshot was not.
        store = ModelStore(path, "read")
        assert (store.snapshot, store.get_header("snapshot_unused_in_a_row")) == (None, None)

    def test_wall_time_ends_at_the_stop_and_adds_up_across_sessions(self, tmp_path, monkeypatch):
        """wall_time stops at the stop and adds up across sessions, up to the snapshot. (clause)"""
        now = [100.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])  # the same module as the evaluator's
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        now[0] = 108.0
        se.save_snapshot(b"state")
        now[0] = 110.0
        se.stop("interrupted")
        now[0] = 150.0  # after the stop: not counted
        assert (se.wall_time, se.get_results()[0].wall_time) == (10.0, 10.0)
        se.close()
        now[0] = 200.0
        se = _ckpt_se(path, resume=True)
        assert Results.from_checkpoint(path)[0].wall_time == 8.0  # the file agrees before any new commit
        now[0] = 205.0
        assert se.wall_time == 13.0  # still running: until now, plus the first session up to its snapshot
        se.stop("done")
        se.close()
        se = _ckpt_se(path, resume=True)  # a finished run resumes stopped
        now[0] = 300.0
        assert se.wall_time == 13.0
        se.close()
        assert Results.from_checkpoint(path)[0].wall_time == 13.0

    def test_resume_without_a_snapshot_starts_at_no_time(self, tmp_path, monkeypatch):
        """Without a snapshot a resume starts over, its wall_time too. (regression)"""
        # Code review: Budget(time=...) was used up by work that the resume had thrown away.
        now = [100.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path, budget=Budget(time=8))
        se.evaluate_expr(["X_0"])
        now[0] = 107.0
        se.close()
        se = _ckpt_se(path, resume=True, budget=Budget(time=8))
        assert (se.total_evaluations, se.wall_time) == (0, 0.0)
        se.close()

    def test_session_without_time_adds_no_wall_time(self, tmp_path, monkeypatch):
        """A session closed at once adds 0 s to a resumed run. (boundary)"""
        now = [100.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
        path = tmp_path / "run.sqlite"
        _ckpt_se(path).close()
        se = _ckpt_se(path, resume=True)
        now[0] = 105.0
        assert se.wall_time == 5.0
        se.close()

    def test_close_leaves_a_complete_checkpoint(self, tmp_path, monkeypatch):
        """close leaves one complete file; closing again does nothing. (clause)"""
        now = [0.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])  # the evaluator's clock too
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        _evaluate(se, _CALLS[:3])
        now[0] = 5.0
        expected = se.get_results()[0].to_dict()
        now[0] = 6.0
        se.close()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["run.sqlite"]
        # as get_results gave, but the run never stopped, so it reads as unfinished
        loaded = Results.from_checkpoint(path)[0].to_dict()
        assert loaded.pop("checkpoint")["path"] == str(path)
        assert expected.pop("checkpoint") is None
        # close saves the wall time until then: the run never stopped, so it is still running
        assert (loaded.pop("wall_time"), expected.pop("wall_time")) == (6.0, 5.0)
        assert loaded == {**expected, "stop_reason": "interrupted"}
        assert se.close() is None

    @pytest.mark.parametrize(
        "use",
        [
            lambda se: len(se.models),
            lambda se: se.trace(),
            lambda se: se.evaluate_expr(["X_0"]),
            lambda se: se.get_model(["X_0"]),
            lambda se: se.get_metric(["X_0"]),
            lambda se: se.get_results(),
        ],
        ids=["models", "trace", "evaluate_expr", "get_model", "get_metric", "get_results"],
    )
    def test_use_after_close_raises(self, tmp_path, use):
        """Using a closed evaluator raises sqlite3.ProgrammingError. (implied)"""
        se = _ckpt_se(tmp_path / "run.sqlite")
        se.evaluate_expr(["X_0"])
        se.close()
        with pytest.raises(sqlite3.ProgrammingError):
            use(se)


# ── Storage: commits, threads, lifetime ────────────────────────────────────────


class TestStorage:
    @pytest.mark.parametrize(
        "budget, callback, last_call, reason",
        [
            (3, None, lambda se: se.evaluate_expr(["X_0", "*", "X_0"]), "budget:proposed"),
            (None, None, lambda se: se.evaluate_expr(["X_0"]), "success_threshold"),
            (None, None, lambda se: se.stop("done"), "done"),
            (None, _StopOnNextCall, lambda se: se.evaluate_expr(["X_0", "*", "X_0"]), "callback"),
        ],
        ids=["budget", "threshold", "stop", "callback"],
    )
    def test_evaluator_commits_when_it_stops(self, tmp_path, budget, callback, last_call, reason):
        """The run is committed at every stop. (clause)"""
        path = tmp_path / "run.sqlite"
        se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]), budget=budget, checkpoint=path)
        se.evaluate_expr(["X_0", "+", "X_0"])
        se.evaluate_expr(["X_0", "*", "X_0"])
        assert _committed(path) == (0, 0)
        se.register_callbacks(None if callback is None else callback())
        last_call(se)
        assert se.stop_reason == reason
        assert _committed(path) == (len(se.models), len(se.trace()))

    @pytest.mark.parametrize(
        "commit, trace",
        [
            (lambda se: se.evaluate_expr(["C", "*", "X_0"]), [0, 1]),
            (lambda se: se.get_results(), [0]),
            (lambda se: se.close(), [0]),
            (lambda se: se.save_snapshot(b"s"), [0]),
        ],
        ids=["commit-due", "get-results", "close", "save-snapshot"],
    )
    def test_commit_saves_skips_and_wall_time(self, tmp_path, monkeypatch, commit, trace):
        """Each commit writes the trace, skips and wall time so far. (clause)"""
        now = [0.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        se.evaluate_expr(["X_0"])
        se.count_skip("rejected")
        now[0] = 30.0  # a commit is due at the next new model
        commit(se)
        saved = Results.from_checkpoint(path)[0]  # what a crash right after the commit would keep
        assert (saved.trace(), saved.skips, saved.wall_time) == (trace, {"rejected": 1}, 30.0)
        se.close()

    def test_skips_alone_are_committed(self, tmp_path, monkeypatch):
        """A long row of skips, without a new model, is committed when a commit is due. (implied)"""
        now = [0.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        se.count_skip("rejected")
        now[0] = 30.0
        se.count_skip("rejected")
        assert Results.from_checkpoint(path)[0].skips == {"rejected": 2}
        se.close()

    # Reason: implied (the store does not tie the evaluator to the thread that created it, as the
    # old lists did not; e.g. an approach evaluating from a worker thread).
    @pytest.mark.parametrize("resume", [False, True], ids=["created", "resumed"])
    def test_evaluator_works_from_another_thread(self, tmp_path, resume):
        """An evaluator, with stop_on_signals, works from another thread. (implied)"""
        path = tmp_path / "run.sqlite"
        if resume:
            Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]), checkpoint=path).close()
        se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]), checkpoint=path, resume=resume)
        before = signal.getsignal(signal.SIGINT)

        def work():
            with se.stop_on_signals():  # outside the main thread the block runs without handlers
                se.evaluate_expr(["X_0"])

        worker = threading.Thread(target=work)
        worker.start()
        worker.join()
        assert (len(se.models), se.trace(), se.models[0].expr) == (1, [0], ["X_0"])
        assert signal.getsignal(signal.SIGINT) is before

    # Reason: implied (a dropped evaluator frees its database at once, without waiting for the garbage
    # collector; grids create many evaluators).
    def test_dropped_evaluator_frees_its_store(self):
        """A dropped evaluator frees its store without the garbage collector. (implied)"""
        se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]))
        se.evaluate_expr(["X_0"])
        store = weakref.ref(se._store)
        gc.disable()
        try:
            del se
            assert store() is None
        finally:
            gc.enable()


# ── Steps and signals ──────────────────────────────────────────────────────────


class TestSteps:
    @pytest.mark.parametrize(
        "pre, mid, end, raises",
        [
            (lambda: None, lambda: send_signal(signal.SIGINT), lambda: None, nullcontext()),
            (
                lambda: None,
                lambda: send_signal(signal.SIGINT),
                _raise_boom,
                pytest.raises(RuntimeError, match="boom"),
            ),
            (lambda: send_signal(signal.SIGINT), lambda: None, lambda: None, nullcontext()),
        ],
        ids=["normal-end", "exception", "signal-before-step"],
    )
    def test_step_defers_first_signal_to_block_end(self, tmp_path, pre, mid, end, raises):
        """A first signal stops evaluation only when the step ends. (clause)"""
        se = _ckpt_se(tmp_path / "run.sqlite")
        with raises, se.stop_on_signals():
            pre()
            with se.step():
                se.evaluate_expr(["X_0"])
                mid()
                assert se.should_stop is False
                se.evaluate_expr(["X_0", "+", "C"])  # still counted
                end()
        assert (se.stop_reason, se.total_evaluations) == ("interrupted", 2)

    @pytest.mark.parametrize(
        "kwargs, stop",
        [({"budget": 1}, lambda se: None), ({}, lambda se: se.stop("done"))],
        ids=["budget", "stop"],
    )
    def test_step_does_not_defer_other_stops(self, kwargs, stop):
        """Stops other than a signal take effect inside a step. (clause)"""
        se = _ckpt_se(**kwargs)
        with se.step():
            se.evaluate_expr(["X_0"])
            stop(se)
            assert se.should_stop is True
            with pytest.warns(UserWarning):
                assert se.evaluate_expr(["X_0", "+", "C"]) is None
        assert se.total_evaluations == 1

    def test_steps_are_recorded(self, monkeypatch):
        """Calls and skips get their step, each step the time it ended. (clause)"""
        now = [10.0]
        monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
        se = _ckpt_se()
        se.evaluate_expr(["X_0"])  # outside a step
        for end in (12.0, 15.0):
            with se.step(2):
                se.evaluate_expr(["X_0"])
                se.count_skip("x")
                now[0] = end
        assert se.history.step.tolist() == [-1, 1, 1, 2, 2]
        assert se.history.step_times.tolist() == [2.0, 5.0]

    @pytest.mark.parametrize(
        "size, budget, complete",
        [(3, 3, True), (3, 2, False), (None, 2, False), (None, 9, True), (3, 9, True)],
        ids=["stop-at-the-last", "stop-before-the-last", "stop-without-size", "no-stop-without-size", "no-stop"],
    )
    def test_cut_short_step_has_no_time(self, size, budget, complete):
        """A step that a stop cuts short has the time nan. (clause)"""
        se = _ckpt_se(budget=budget)
        with se.step(size):
            for _ in range(3):
                if not se.should_stop:
                    se.evaluate_expr(["X_0"])
        assert np.isfinite(se.history.step_times).tolist() == [complete]

    def test_step_left_by_an_exception_is_cut_short(self):
        """An exception ends the step without a time; the next step can start. (clause)"""
        se = _ckpt_se(budget=Budget(steps=1))
        with pytest.raises(RuntimeError, match="boom"), se.step():
            _raise_boom()
        assert (np.isnan(se.history.step_times).tolist(), se.stop_reason) == ([True], None)
        with se.step():
            se.evaluate_expr(["X_0"])
        assert se.history.step.tolist() == [2]

    def test_nested_step_raises(self):
        """A step inside a step raises RuntimeError. (clause)"""
        se = _ckpt_se()
        with pytest.raises(RuntimeError, match="nested"), se.step(), se.step():
            pass

    def test_no_step_after_a_stop(self):
        """Once evaluation has stopped, no step is recorded. (detail)"""
        se = _ckpt_se()
        se.stop("done")
        with se.step(2):
            pass
        assert se.counts["steps"] == 0

    @pytest.mark.parametrize("interrupt", [False, True], ids=["plain", "interrupted"])
    def test_step_budget_stops_at_the_end_of_a_step(self, interrupt):
        """Budget(steps=2) lets step 2 finish, and wins over an interrupt in it. (clause)"""
        se = _ckpt_se(budget=Budget(steps=2))
        with se.stop_on_signals():
            for step in range(2):
                assert not se.should_stop
                with se.step(2):
                    se.evaluate_expr(["X_0"])
                    if interrupt and step == 1:
                        send_signal(signal.SIGINT)
                    assert not se.should_stop
                    se.evaluate_expr(["X_0"])
        assert (se.stop_reason, se.total_evaluations) == ("budget:steps", 4)
        assert np.isfinite(se.history.step_times).all()

    def test_failed_commit_in_a_step_is_reported(self, tmp_path, monkeypatch):
        """A commit that fails inside a step raises its own error. (implied)"""
        se = _ckpt_se(tmp_path / "run.sqlite")

        def fail():
            se._store.close()
            raise sqlite3.OperationalError("database or disk is full")

        monkeypatch.setattr(se._store, "commit", fail)
        with pytest.raises(sqlite3.OperationalError, match="disk is full"), se.step():
            se.stop("done")


class TestStopOnSignals:
    @pytest.mark.parametrize(
        "sig, safe_point",
        [
            (signal.SIGINT, lambda se: se.should_stop),
            (signal.SIGINT, lambda se: se.evaluate_expr(["C", "*", "X_0"])),  # None, not counted
            (signal.SIGINT, lambda se: None),  # the end of the block
            (signal.SIGTERM, lambda se: se.should_stop),
        ],
        ids=["should_stop", "evaluate_expr", "end-of-block", "sigterm"],
    )
    def test_first_signal_stops_at_next_safe_point(self, tmp_path, sig, safe_point):
        """A first signal stops with 'interrupted' at the next safe point. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a call after the stop
            with se.stop_on_signals():
                se.evaluate_expr(["X_0"])
                send_signal(sig)
                assert se.stop_reason is None  # the handler only sets a flag
                safe_point(se)
        assert (se.stop_reason, se.total_evaluations) == ("interrupted", 1)
        saved = Results.from_checkpoint(path)[0]  # the writer is still open: the stop committed
        assert (saved.trace(), saved.stop_reason) == ([0], "interrupted")

    @pytest.mark.parametrize(
        "wrap, body, reason",
        [
            (
                lambda se: nullcontext(),
                lambda se: (se.evaluate_expr(["X_0"]), send_signal(signal.SIGINT), send_signal(signal.SIGINT)),
                "interrupted",
            ),
            (
                lambda se: nullcontext(),
                lambda se: (
                    se.evaluate_expr(["X_0"]),
                    send_signal(signal.SIGINT),
                    se.should_stop,
                    send_signal(signal.SIGINT),
                ),
                "interrupted",
            ),
            (
                lambda se: se.step(),
                lambda se: (send_signal(signal.SIGINT), send_signal(signal.SIGINT)),
                "interrupted",
            ),
            (
                lambda se: nullcontext(),
                lambda se: (se.stop("done"), send_signal(signal.SIGINT), send_signal(signal.SIGINT)),
                "done",
            ),
        ],
        ids=["back-to-back", "after-a-safe-point", "inside-step", "after-a-stop"],
    )
    def test_second_signal_raises_keyboard_interrupt(self, tmp_path, wrap, body, reason):
        """A second signal raises KeyboardInterrupt; a pending stop applies. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _ckpt_se(path)
        with pytest.raises(KeyboardInterrupt):
            with se.stop_on_signals(), wrap(se):
                body(se)
        assert se.stop_reason == reason  # an earlier stop keeps its reason
        assert Results.from_checkpoint(path)[0].stop_reason == reason

    @pytest.mark.parametrize(
        "body, raises",
        [
            (lambda: None, nullcontext()),
            (_raise_boom, pytest.raises(RuntimeError, match="boom")),
            (lambda: (send_signal(signal.SIGINT), send_signal(signal.SIGINT)), pytest.raises(KeyboardInterrupt)),
        ],
        ids=["normal-exit", "exception", "second-signal"],
    )
    def test_handlers_restored_after_block(self, tmp_path, body, raises):
        """Signal handlers return after the block, however it ends. (clause)"""
        se = _ckpt_se(tmp_path / "run.sqlite")
        old = {sig: signal.signal(sig, _sentinel_handler) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            with raises:
                with se.stop_on_signals():
                    installed = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
                    body()
            assert _sentinel_handler not in installed
            assert (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)) == (
                _sentinel_handler,
                _sentinel_handler,
            )
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)


_ON_DEVICE = {"deterministic": True}


class _DeviceMinimize(ScipyMinimize):
    """ScipyMinimize whose flag depends on the device of the session (set in prepare)."""

    def prepare(self):
        super().prepare()
        self.deterministic = _ON_DEVICE["deterministic"]


class _NonDeterministicRanking(_FixedRanking):
    @property
    def deterministic(self):
        return False


class _ReadOnlyRecordingRMSE(RMSERanking):
    """Records whether the data its setup receives is writable."""

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        self.writeable = (X.flags.writeable, y.flags.writeable)
        super().setup(X, y, ground_truth, background_knowledge, seed, settings)


def _estimator_settings(cls):
    return Settings(estimation={"estimator_class": f"{__name__}.{cls.__qualname__}"})


class TestDeterministic:
    """EvalResult.deterministic follows the run's ranking."""

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, True),
            ({"ranking_function": _NonDeterministicRanking(RankingResult(score=0.5))}, False),
        ],
        ids=["default", "nondet-ranking"],
    )
    def test_result_deterministic_follows_ranking(self, kwargs, expected):
        """get_results marks the run not deterministic iff its ranking is not. (clause)"""
        se = Evaluator(_CX, _CY, seed=0, **kwargs)
        se.evaluate_expr(["C", "*", "X_0"])
        assert se.get_results()[0].deterministic is expected

    def test_resumed_run_stays_not_deterministic(self, tmp_path, monkeypatch):
        """A run with one non-deterministic session stays not deterministic. (clause)"""
        path, settings = tmp_path / "run.db", _estimator_settings(_DeviceMinimize)
        monkeypatch.setitem(_ON_DEVICE, "deterministic", False)  # first session on a "GPU"
        first = Evaluator(_CX, _CY, seed=0, success_threshold=-1, settings=settings, checkpoint=path)
        first.evaluate_expr(["C", "*", "X_0"])
        first.close()
        monkeypatch.setitem(_ON_DEVICE, "deterministic", True)  # resumed on a "CPU"
        resumed = Evaluator(_CX, _CY, seed=0, success_threshold=-1, settings=settings, checkpoint=path, resume=True)
        resumed.evaluate_expr(["X_0"])
        results = resumed.get_results()
        resumed.close()
        assert (results[0].deterministic, Results.from_checkpoint(path)[0].deterministic) == (False, False)


class TestTargetsAccessed:
    """EvalResult.targets_accessed tells whether y was read during the run."""

    def test_only_outside_reads_are_recorded(self, tmp_path):
        """The evaluator's own use of y does not count, a read does. (clause)"""
        path = tmp_path / "run.db"
        se = Evaluator(_CX, _CY, seed=0, success_threshold=-1, checkpoint=path)
        se.evaluate_expr(["C", "*", "X_0"])
        se.get_metric(["C", "*", "X_0"], "r2")
        assert se.get_results()[0].targets_accessed is False
        np.testing.assert_array_equal(se.y, _CY)
        assert se.get_results()[0].targets_accessed is True
        se.close()
        assert Results.from_checkpoint(path)[0].targets_accessed is True

    def test_read_after_stop_is_not_recorded(self):
        """A read once evaluation has stopped cannot affect the search. (clause)"""
        se = Evaluator(_CX, _CY, seed=0)
        se.stop("done")
        assert se.y is not None
        assert se.get_results()[0].targets_accessed is False

    def test_missing_targets_are_not_recorded(self):
        """Reading y when none was given reveals nothing. (boundary)"""
        se = Evaluator(_CX, ground_truth=["X_0"], seed=0)
        assert se.y is None
        assert se.get_results()[0].targets_accessed is False

    def test_read_is_kept_by_checkpoint_and_resume(self, tmp_path):
        """A read in a resumed session marks the run from then on. (clause)"""
        path = tmp_path / "run.db"
        run = {"seed": 0, "success_threshold": -1, "checkpoint": path}
        Evaluator(_CX, _CY, **run).close()
        assert Results.from_checkpoint(path)[0].targets_accessed is False
        second = Evaluator(_CX, _CY, **run, resume=True)
        assert second.y is not None
        second.close()
        assert Results.from_checkpoint(path)[0].targets_accessed is True
        third = Evaluator(_CX, _CY, **run, resume=True)  # does not read y
        results = third.get_results()
        third.close()
        assert (results[0].targets_accessed, Results.from_checkpoint(path)[0].targets_accessed) == (True, True)

    def test_y_can_be_read_after_close(self, tmp_path):
        """Reading y of a closed evaluator that never stopped does not raise. (boundary)"""
        se = Evaluator(_CX, _CY, seed=0, checkpoint=tmp_path / "run.db")
        se.close()
        np.testing.assert_array_equal(se.y, _CY)


class TestReadOnlyData:
    """The evaluator's data cannot be changed by the code it calls."""

    @pytest.mark.parametrize("name", ["X", "y"])
    def test_data_is_read_only_and_callers_arrays_stay_writable(self, name):
        """evaluator.X and evaluator.y are read-only views of the caller's arrays. (clause)"""
        data = {"X": _CX.copy(), "y": _CY.copy()}
        se = Evaluator(data["X"], data["y"], seed=0)
        with pytest.raises(ValueError, match="read-only"):
            getattr(se, name)[0] = 99.0
        data[name][0] = 99.0  # the caller's array stays writable
        # Decided: views, not copies (no copy cost); a caller must not change their array during a run.
        assert getattr(se, name).flat[0] == 99.0

    def test_ranking_setup_gets_read_only_data(self):
        """The ranking's setup receives read-only X and y. (clause)"""
        ranking = _ReadOnlyRecordingRMSE()
        Evaluator(_CX.copy(), _CY.copy(), seed=0, ranking_function=ranking)
        assert ranking.writeable == (False, False)
