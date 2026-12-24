import os
import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pytest

from SRToolkit.dataset.sampling import Sampler, UniformSampling
from SRToolkit.evaluation.parameter_estimator import (
    BestPoint,
    FitProblem,
    LevenbergMarquardt,
    ParameterEstimator,
    ScipyLeastSquares,
    ScipyMinimize,
    StartResult,
    ThoroughLevenbergMarquardt,
    estimator_class,
)
from SRToolkit.utils import expression_compiler
from SRToolkit.utils.differentiation import differentiate
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import FN_PREFIX, OP_ADDITIVE

_X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
_y_linear = 2.0 * _X[:, 0]  # y = 2*X_0

# y = sin(3x) fitted by sin(C*X_0): local minima at many C, so the starts end at different RMSEs.
_X_SIN = np.linspace(0.0, 3.0, 30)[:, None]
_y_SIN = np.sin(3.0 * _X_SIN[:, 0])
_SIN_EXPR = ["sin", "(", "C", "*", "X_0", ")"]

# One start per fit, for tests that look at a single run of an optimizer.
_ONE_START = Settings(estimation={"num_starts": 1})

_ALLOWED_METHODS = [
    "Nelder-Mead",
    "Powell",
    "L-BFGS-B",
    "TNC",
    "COBYLA",
    "COBYQA",
    "SLSQP",
    "trust-constr",
]


# y = sqrt(2 - x) on x in [0.5, 1.5], fitted by sqrt(C_0 - X_0): undefined for C_0 < 1.5.
_X_SQRT = np.linspace(0.5, 1.5, 50).reshape(-1, 1)
_y_SQRT = np.sqrt(2 - _X_SQRT[:, 0])
_SQRT_EXPR = ["sqrt", "(", "C_0", "-", "X_0", ")"]


@pytest.fixture
def minimize_calls():
    """Record every scipy ``minimize`` call of the test: its ``x0``, kwargs, objective values and result."""
    from scipy.optimize import minimize as real_minimize

    calls = []

    def recording_minimize(fn, x0, **kwargs):
        call = {"x0": np.array(x0, copy=True), "kwargs": kwargs, "values": []}

        def recorded_fn(c):
            value = fn(c)
            call["values"].append(value)
            return value

        calls.append(call)
        call["result"] = real_minimize(recorded_fn, x0, **kwargs)
        return call["result"]

    with patch("SRToolkit.evaluation.parameter_estimator.minimize", side_effect=recording_minimize):
        yield calls


# mean(X_0^2) = (1 + 9 + 25 + 49) / 4 = 21, so a residual of k*X_0 has RMSE k*sqrt(21).
_SQRT21 = np.sqrt(21.0)
# X_0 - X_1 = -1 on every row of _X, so log(X_0 - X_1) is undefined for every parameter value.
_LOG_UNDEFINED = ["C", "*", "log", "(", "X_0", "-", "X_1", ")"]
# The estimate_parameters_with_info docstring example.
_DOC_X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
_DOC_Y = np.array([3, 0, 3, 11])
_DOC_EXPR = ["C", "*", "X_1", "-", "X_0"]


class _Const(Sampler):
    """A prior without ppf whose every draw is ``v``."""

    def __init__(self, v):
        self.v = v

    def __call__(self, sample_size, rng=None):
        return np.full(sample_size, self.v)

    def to_dict(self):
        return {"sampler_class": "tests.evaluation.test_parameter_estimator._Const", "v": self.v}


class _PpfConst(_Const):
    """A prior whose ``ppf`` always gives ``p`` and whose direct draws give ``v``."""

    def __init__(self, p, v):
        super().__init__(v)
        self.p = p

    def ppf(self, u):
        return np.full(np.shape(u), self.p)

    def to_dict(self):
        return {"sampler_class": "tests.evaluation.test_parameter_estimator._PpfConst", "p": self.p, "v": self.v}


class _Draw(Sampler):
    """A uniform prior on [0, 1) without ppf that draws with the given rng."""

    def __call__(self, sample_size, rng=None):
        return (rng if rng is not None else np.random.default_rng()).random(sample_size)

    def to_dict(self):
        return {"sampler_class": "tests.evaluation.test_parameter_estimator._Draw"}


class _WideDraw(_Draw):
    """A uniform prior on [0, 5) without ppf."""

    def __call__(self, sample_size, rng=None):
        return 5.0 * super().__call__(sample_size, rng)


def _spec(tokens, **fields):
    """``tokens`` as an Expression with one spec for ``C_0``."""
    return Expression(tokens, free_constants=[Constant(label="C_0", **fields)])


class _Capture(ParameterEstimator):
    """Records the problem it is given and returns each start unchanged."""

    def fit_one(self, problem, x0, rng):
        self.problem = problem
        return StartResult(x0, 0.0)


def _capture(expr, metric="rmse"):
    """The FitProblem an estimator receives for ``expr`` on (_X, _y_linear)."""
    pe = _Capture(_X, _y_linear, seed=0, metric=metric)
    pe.estimate_parameters(expr)
    return pe.problem


class _Returns(ParameterEstimator):
    """Returns the parameters, losses and (optional) infos given per start, ignoring the problem."""

    outputs: list = []

    def fit(self, problem, x0s, rngs):
        return [StartResult(np.asarray(o[0], dtype=float), *o[1:]) for o in self.outputs]


def _returning(outputs, num_starts):
    cls = type("_R", (_Returns,), {"outputs": outputs})
    return cls(_X, _y_linear, seed=0, settings=Settings(estimation={"num_starts": num_starts}))


class _KeptMinimize(ScipyMinimize):
    """ScipyMinimize that keeps the starting points and results of its last fit."""

    def fit(self, problem, x0s, rngs):
        self.x0s = x0s.copy()
        self.results = super().fit(problem, x0s, rngs)
        return self.results


class _KeptLeastSquares(ScipyLeastSquares):
    """ScipyLeastSquares that keeps the starting points and results of its last fit."""

    def fit(self, problem, x0s, rngs):
        self.x0s = x0s.copy()
        self.results = super().fit(problem, x0s, rngs)
        return self.results


class _KeptLM(LevenbergMarquardt):
    """LevenbergMarquardt that keeps its last fit's drawn starts, results and points it computed residuals at."""

    def fit(self, problem, x0s, rngs):
        self.x0s = x0s.copy()
        self.points = []
        residuals = problem.residuals

        def recorded(c):
            self.points.append(np.array(c, copy=True))
            return residuals(c)

        problem.residuals = recorded
        self.results = super().fit(problem, x0s, rngs)
        return self.results


class _KeptThorough(_KeptLM, ThoroughLevenbergMarquardt):
    """ThoroughLevenbergMarquardt that keeps what _KeptLM does."""

    def points_per_start(self):
        """The recorded values of the first parameter, one array per start."""
        ends = np.cumsum([r.info["evaluations"] for r in self.results])
        assert ends[-1] == len(self.points)
        return np.split(np.array(self.points)[:, 0], ends[:-1])


@pytest.fixture
def least_squares_calls():
    """Record every scipy ``least_squares`` call: kwargs, residual calls (point, residuals) and result."""
    from scipy.optimize import least_squares as real_least_squares

    calls = []

    def recording_least_squares(fn, x0, *args, **kwargs):
        call = {"x0": np.array(x0, copy=True), "kwargs": kwargs, "points": []}

        def recorded_fn(c):
            residuals = fn(c)
            call["points"].append((np.array(c, copy=True), np.array(residuals, copy=True)))
            return residuals

        calls.append(call)
        call["result"] = real_least_squares(recorded_fn, x0, *args, **kwargs)
        return call["result"]

    with patch("SRToolkit.evaluation.parameter_estimator.least_squares", side_effect=recording_least_squares):
        yield calls


class TestConstructor:
    def test_attributes_hold_passed_arguments(self):
        """Attributes hold the arguments as passed, the data as read-only views of it. (clause)"""
        lib, s, dc = SymbolLibrary.default_symbols(2), Settings(), uniform_default((0, 1))
        pe = ScipyMinimize(_X, _y_linear, symbol_library=lib, seed=7, settings=s, default_constant=dc)
        assert pe.X.base is _X and pe.y.base is _y_linear and pe.seed == 7
        assert pe.settings is s and pe.default_constant is dc and pe.symbol_library is lib

    def test_none_arguments_use_defaults(self):
        """None gives the active library, default settings and spec. (clause)"""
        lib = SymbolLibrary.default_symbols(2)
        with lib:
            pe = ScipyMinimize(_X, _y_linear)
        assert pe.symbol_library is lib
        assert pe.settings == Settings()
        assert pe.default_constant == uniform_default((-5, 5))

    def test_prepare_runs_once_and_may_set_deterministic(self):
        """prepare runs once, attributes set; may set deterministic per instance. (clause)"""
        calls = []

        class OnDevice(ScipyMinimize):
            def prepare(self):
                super().prepare()
                calls.append((self.X, self.settings, self.metric, self.default_constant))
                self.deterministic = False

        s = Settings()
        pe = OnDevice(_X, _y_linear, settings=s, metric="mae")
        assert len(calls) == 1
        X, settings, metric, default = calls[0]
        assert X is pe.X and settings is s and metric == "mae" and default == uniform_default((-5, 5))
        assert pe.deterministic is False and OnDevice.deterministic is True
        assert ScipyMinimize(_X, _y_linear).deterministic is True
        assert ScipyLeastSquares(_X, _y_linear).deterministic is True

    @pytest.mark.parametrize(
        "cls, sections, ignored",
        [
            (LevenbergMarquardt, {"minimize": {"max_iter": 7}}, {"minimize"}),
            (ScipyMinimize, {"levenberg_marquardt": {"max_steps": 7}}, {"levenberg_marquardt"}),
            (
                ScipyLeastSquares,
                {
                    "minimize": {"max_iter": 7},
                    "levenberg_marquardt": {"max_steps": 7},
                    "least_squares": {"max_nfev": 7},
                },
                {"minimize", "levenberg_marquardt"},
            ),
            (
                ThoroughLevenbergMarquardt,
                {
                    "minimize": {"max_iter": 7},
                    "levenberg_marquardt": {"max_steps": 7},
                    "least_squares": {"max_nfev": 7},
                },
                {"minimize", "least_squares"},
            ),
        ],
        ids=["lm-minimize", "minimize-lm", "least_squares-both", "thorough-both"],
    )
    def test_ignored_section_warns(self, cls, sections, ignored):
        """Changing another built-in estimator's section warns, naming it. (clause)"""
        with pytest.warns(UserWarning) as caught:
            cls(_X, _y_linear, settings=Settings(**sections))
        # Only UserWarnings: garbage collection can add a ResourceWarning of another test here.
        messages = [str(w.message) for w in caught if w.category is UserWarning]
        # One warning per ignored section. A message may also name the section that is read.
        assert len(messages) == len(ignored)
        assert all(any(name in m for m in messages) for name in ignored)
        assert all("estimation.estimator_class" in m for m in messages)

    @pytest.mark.parametrize(
        "cls, sections",
        [
            (LevenbergMarquardt, {"levenberg_marquardt": {"max_steps": 7}}),
            (ThoroughLevenbergMarquardt, {"levenberg_marquardt": {"max_steps": 7}}),
            (LevenbergMarquardt, {"minimize": {"method": "L-BFGS-B"}, "least_squares": {}}),
            (LevenbergMarquardt, {"bed": {"num_points_sampled": 7}, "evaluator": {"max_constants": 3}}),
            # Custom estimators, subclasses of built-in ones included, may read any section. (detail)
            (_Capture, {"minimize": {"max_iter": 7}}),
            (_KeptMinimize, {"levenberg_marquardt": {"max_steps": 7}}),
        ],
        ids=["own-section", "thorough-reads-lm", "foreign-at-default", "other-section", "custom", "builtin-subclass"],
    )
    def test_no_warning_for(self, cls, sections):
        """Settings that are read, unchanged or for a custom estimator are silent. (clause)"""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cls(_X, _y_linear, settings=Settings(**sections))

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"settings": {"minimize": {}}}, TypeError, "settings"),
            ({"default_constant": {"bounds": (0, 1)}}, TypeError, "default_constant"),
            ({"seed": 3.7}, TypeError, "seed"),
            ({"seed": True}, TypeError, "seed"),
            ({"y": _y_linear.reshape(-1, 1)}, ValueError, r"\by\b"),
            ({"y": _y_linear[:3]}, ValueError, r"\by\b"),
        ],
        ids=["settings-dict", "default-constant-dict", "seed-float", "seed-bool", "y-2-D", "y-wrong-length"],
    )
    def test_invalid_argument_raises(self, kwargs, exc, match):
        """A wrong-typed argument or a y of the wrong shape raises, named. (clause)"""
        with pytest.raises(exc, match=match):
            ScipyMinimize(_X, **{"y": _y_linear, **kwargs})

    @pytest.mark.parametrize(
        "default",
        [
            Constant(bounds=(0, 1)),
            Constant(prior=UniformSampling(0, 1)),
            Constant(label="C_0", prior=UniformSampling(0, 1), bounds=(0, 1)),
            Constant(prior=UniformSampling(0, 1), bounds=(0, 1), value=0.5),
            Constant(prior=UniformSampling(0, 1), bounds=(0, 1), value=0.5, fixed=True),
        ],
        ids=["no-prior", "no-bounds", "label", "value", "fixed"],
    )
    def test_incomplete_default_constant_raises(self, default):
        """A template needs prior and bounds, no label/value/fixed. (detail)"""
        with pytest.raises(ValueError, match="default_constant"):
            ScipyMinimize(_X, _y_linear, default_constant=default)

    @pytest.mark.parametrize(
        "make_cls, name",
        [(lambda: ParameterEstimator, "ParameterEstimator"), (lambda: type("Bare", (ParameterEstimator,), {}), "Bare")],
        ids=["base", "bare-subclass"],
    )
    def test_without_fit_or_fit_one_raises(self, make_cls, name):
        """A class implementing neither fit_one nor fit raises, named. (clause)"""
        with pytest.raises(TypeError, match=name):
            make_cls()(_X, _y_linear)


# C_0 bounded below by 0, C_1 fixed at 1.
_FIXED_C1 = Expression(
    ["C_0", "*", "X_0", "+", "C_1"],
    free_constants=[Constant(label="C_0", bounds=(0.0, np.inf)), Constant(label="C_1", value=1.0, fixed=True)],
)
_BOUNDED_01 = _spec(["C_0", "*", "X_0"], bounds=(0.0, 1.0))


class TestFitProblem:
    def test_free_parameters_and_bounds(self):
        """n_free, free, lower/upper, bounds(), metric and backend. (clause)"""
        problem = _capture(_FIXED_C1, metric="mae")
        assert problem.metric == "mae" and problem.backend == Settings().evaluator.backend
        assert problem.n_free == 1
        np.testing.assert_array_equal(problem.free, [0])
        np.testing.assert_array_equal(problem.lower, [0.0])
        np.testing.assert_array_equal(problem.upper, [np.inf])
        assert problem.bounds() == [(0.0, np.inf)]

    @pytest.mark.parametrize(
        "expr, c, full, predict, residuals",
        [
            (_FIXED_C1, [2.0], [2.0, 1.0], [3.0, 7.0, 11.0, 15.0], [1.0, 1.0, 1.0, 1.0]),
            (["C"], [3.0], [3.0], [3.0, 3.0, 3.0, 3.0], [1.0, -3.0, -7.0, -11.0]),
        ],
        ids=["fixed-and-free", "constant-expr"],
    )
    def test_full_predict_and_residuals(self, expr, c, full, predict, residuals):
        """full puts fixed values back; predict uses it; residuals = predict - y. (clause)"""
        problem = _capture(expr)
        np.testing.assert_array_equal(problem.full(np.array(c)), full)
        np.testing.assert_allclose(problem.predict(np.array(c)), predict)
        np.testing.assert_allclose(problem.residuals(np.array(c)), residuals)

    @pytest.mark.parametrize(
        "c, inside",
        [
            ([0.5, 1e300], True),
            ([0.0, 0.0], True),
            ([1.0, 0.0], True),
            ([1.0001, 0.0], False),
            ([-0.1, 0.0], False),
            ([np.nan, 0.0], False),
        ],
        ids=["inside", "on-lower", "on-upper", "above", "below", "nan"],
    )
    def test_in_bounds(self, c, inside):
        """in_bounds: every free value within its bounds, ends included. (clause)"""
        expr = Expression(
            ["C_0", "*", "X_0", "+", "C_1"],
            free_constants=[Constant(label="C_0", bounds=(0.0, 1.0)), Constant(label="C_1", bounds=(-np.inf, np.inf))],
        )
        assert _capture(expr).in_bounds(np.array(c)) is inside

    @pytest.mark.parametrize(
        "metric, value",
        [("rmse", np.sqrt(21.0)), ("mse", 21.0), ("mae", 4.0)],
        ids=["rmse", "mse", "mae"],
    )
    def test_objective_is_named_metric(self, metric, value):
        """objective is the metric on (X, y); C*X_0 at 1 has residual -X_0. (clause)"""
        assert _capture(["C", "*", "X_0"], metric=metric).objective(np.array([1.0])) == pytest.approx(value)

    def test_callable_metric_may_predict_on_other_data(self):
        """predict of a callable metric takes any X. (clause)"""
        # Also one of the same shape as the data.

        def metric(predict, X, y):
            return float(np.sum(predict(2 * X)) - np.sum(predict(X)) + len(predict(X[:1])))

        problem = _capture(["C", "*", "X_0", "^2"], metric=metric)
        expected = 3 * np.sum(problem.X[:, 0] ** 2) + 1
        assert problem.objective(np.array([1.0])) == pytest.approx(expected)


_JAC_X = np.random.default_rng(0).uniform(0.2, 0.9, (20, 2))


def _problem(tokens, library=None, X=_JAC_X, fixed=(), backend="stack"):
    """A FitProblem of tokens with constants C_0, C_1, ..., those in fixed fixed at 0.7."""
    library = library or SymbolLibrary.default_symbols(2)
    expr = Expression(tokens.split(), library)
    expr = Expression(expr.tokens, library, [Constant(label=label, value=0.7, fixed=True) for label in fixed])
    specs = expr.resolve(uniform_default((-5.0, 5.0)))
    return FitProblem(expr, specs, X, np.zeros(len(X)), backend, "rmse")


def _symbolic(problem, c):
    """The Jacobian by differentiate, one row per free parameter.

    It reads the same derivative rules as the tape, so only the finite-difference tests catch a wrong rule.
    """
    values = dict(zip(problem.expr.parameter_labels, problem.full(np.array(c))))
    derivatives = differentiate(problem.expr, [problem.expr.parameter_labels[i] for i in problem.free])
    return np.array(
        [expression_compiler.compile_expr(d)(problem.X, [values[k] for k in d.parameter_labels]) for d in derivatives]
    )


def _library_with_f(derivative):
    """The default library of one variable with ``f``, the sine, and its derivative rule (None: it has none)."""
    library = SymbolLibrary.default_symbols(1)
    extras = derivative and {"derivative": derivative.split()}
    library.add_symbol("f", "fn", FN_PREFIX, "np.sin({})", extras=extras)
    return library


@pytest.mark.parametrize("backend", ["stack", "stack_py"])
class TestJacobian:
    """FitProblem.jacobian: the derivatives of predict by the free parameters, in one pass."""

    @pytest.mark.parametrize(
        "token", [t for t, s in SymbolLibrary.default_symbols(0).symbols.items() if "derivative" in s.extras]
    )
    def test_equals_symbolic_derivative(self, backend, token):
        """Equals differentiate for every predefined symbol. (clause)"""
        # With constants in either operand or both.
        a, b, x = "( C_0 * X_0 + 0.1 )", "( C_1 * X_1 + C_0 )", "( X_0 + 0.3 )"
        symbol = SymbolLibrary.default_symbols(0)[token]
        if symbol.type == "op":
            expressions = [f"{a} {token} {b}", f"{a} {token} {x}", f"{x} {token} {a}"]
        else:
            expressions = [f"{token} {a}" if symbol.precedence > 0 else f"{a} {token}"]
        for tokens in expressions:
            problem = _problem(f"C_2 * ( {tokens} )", backend=backend)
            # The labels are in the order C_2, C_0, C_1. Every symbol is defined on all rows at the first point; the
            # second gives negative arguments, where some are undefined and the derivatives mean nothing.
            for point, defined_everywhere in (([2.0, 0.5, 0.4], True), ([0.2, -1.0, 0.3], False)):
                c = np.array(point[: problem.n_free])
                J = problem.jacobian(c)
                finite = np.isfinite(problem.predict(c))
                assert finite.all() or not defined_everywhere
                np.testing.assert_allclose(J[:, finite], _symbolic(problem, c)[:, finite], rtol=1e-12)

    def test_follows_c_not_the_last_evaluation(self, backend):
        """A new array for the values in c_free, whatever was evaluated before. (clause)"""
        problem = _problem("C_0 * exp ( C_1 * X_0 )", backend=backend)
        c = np.array([2.0, 0.5])
        before = problem.predict(c)
        first = problem.jacobian(c)
        kept = first.copy()
        np.testing.assert_array_equal(problem.predict(c), before)
        problem.predict(np.array([1.0, 3.0]))
        np.testing.assert_array_equal(problem.jacobian(c), kept)
        c[:] = [1.5, -0.5]  # the same array with other values
        np.testing.assert_allclose(problem.jacobian(c), _symbolic(problem, [1.5, -0.5]), rtol=1e-12)
        np.testing.assert_array_equal(first, kept)

    def test_free_parameters_only(self, backend):
        """One row per free parameter, also if it is used twice or there is none. (clause)"""
        problem = _problem("C_0 * X_0 + C_1 * C_2 * X_1 + sin ( C_2 )", fixed=("C_0", "C_1"), backend=backend)
        J = problem.jacobian(np.array([0.5]))
        np.testing.assert_allclose(J, [0.7 * _JAC_X[:, 1] + np.cos(0.5)])
        none_free = _problem("C_0 * X_0", fixed=("C_0",), backend=backend)
        assert none_free.jacobian(np.empty(0)).shape == (0, 20)

    def test_custom_symbols_use_their_rules(self, backend):
        """Own rules are used; the library is not changed. (clause)"""
        # The rules need symbols that the library lacks.
        library = SymbolLibrary(["*"], num_variables=2)
        library.add_symbol(
            "logcosh", "fn", FN_PREFIX, "np.log(np.cosh({}))", extras={"derivative": "tanh ( {0} ) * d{0}".split()}
        )
        rule = "( {0} * d{0} + {1} * d{1} ) / ( {0} hypot {1} )".split()
        library.add_symbol("hypot", "op", OP_ADDITIVE, "np.hypot({}, {})", extras={"derivative": rule})
        tokens, c = "logcosh ( C_0 * X_0 ) hypot ( C_1 * X_1 )", np.array([0.5, 2.0])
        before = library.to_dict()
        for text in (tokens, "( C_0 * X_0 ) hypot X_1", "X_1 hypot ( C_0 * X_0 )"):
            problem = _problem(f"3 * ( {text} )", library, backend=backend)
            J = problem.jacobian(c[: problem.n_free])
            np.testing.assert_allclose(J, _symbolic(problem, c[: problem.n_free]), rtol=1e-12)
        assert library.to_dict() == before

    def test_given_rule_replaces_the_predefined_one(self, backend):
        """A rule given for a predefined symbol is used instead of its own. (clause)"""
        library = SymbolLibrary.default_symbols(2)
        library.add_symbol(
            "sin", "fn", FN_PREFIX, "np.sin({})", cython_id=10, extras={"derivative": ["7", "*", "d{0}"]}
        )
        J = _problem("sin ( C_0 )", library, backend=backend).jacobian(np.array([0.5]))
        np.testing.assert_array_equal(J, np.full((1, 20), 7.0))

    def test_needs_rules_only_around_free_parameters(self, backend):
        """Rules are needed only around free parameters. (clause)"""
        # None if a symbol applied to a free parameter has no rule.
        assert _problem("floor ( C_0 * X_0 )", backend=backend).jacobian(np.array([1.0])) is None
        problem = _problem("C_0 * floor ( 3 * X_0 ) + ceil ( C_1 )", fixed=("C_1",), backend=backend)
        np.testing.assert_array_equal(problem.jacobian(np.array([1.0])), [np.floor(3 * _JAC_X[:, 0])])

    def test_none_over_the_memory_limit(self, backend, monkeypatch):
        """None if the kept values would exceed the limit. (clause)"""
        # C_0 * sin(X_0) keeps three columns of 8 bytes per row: C_0, sin(X_0) and the product.
        monkeypatch.setattr(expression_compiler, "_MAX_TAPE_BYTES", 3 * 8 * 20)
        assert _problem("C_0 * sin ( X_0 )", backend=backend).jacobian(np.array([1.0])) is not None
        monkeypatch.setattr(expression_compiler, "_MAX_TAPE_BYTES", 3 * 8 * 20 - 1)
        assert _problem("C_0 * sin ( X_0 )", backend=backend).jacobian(np.array([1.0])) is None

    @pytest.mark.parametrize(("exponent", "by_base"), [(1.0, 1.0), (2.0, 0.0)])  # b * 0^(b-1)
    def test_power_of_a_zero_constant(self, exponent, by_base, backend):
        """C_0 ^ C_1 has no nan derivative at C_0 = 0. (boundary)"""
        # Dividing the value by the base would give nan there.
        jacobian = _problem("C_0 ^ C_1", backend=backend).jacobian(np.array([0.0, exponent]))
        np.testing.assert_array_equal(jacobian, np.repeat([[by_base], [0.0]], 20, axis=1))

    def test_unusable_rule_raises(self, backend):
        """A rule that cannot be used raises, naming its symbol. (clause)"""
        library = SymbolLibrary.default_symbols(2)
        library.add_symbol("f", "fn", FN_PREFIX, "np.sin({})", extras={"derivative": ["{0}", "+"]})
        with pytest.raises(ValueError, match="'f'"):
            _problem("f ( C_0 )", library, backend=backend).jacobian(np.array([1.0]))

    def test_power_at_zero(self, backend):
        """At 0 ^ C the derivative is 0 for C > 0, without a warning. (detail)"""
        # Although the rule of ^ has ln(0). At C = 0, 0^0 = 1 drops at once.
        problem = _problem("X_0 ^ C_0", X=np.array([[0.0, 0.0], [2.0, 0.0]]), backend=backend)
        with np.errstate(all="raise"):  # ln(0) must not warn
            positive, zero = problem.jacobian(np.array([3.0])), problem.jacobian(np.array([0.0]))
        np.testing.assert_allclose(positive, [[0.0, 8.0 * np.log(2.0)]])
        np.testing.assert_allclose(zero, [[-np.inf, np.log(2.0)]])


def test_jacobian_is_none_with_codegen():
    """The codegen backend gives no derivatives. (clause)"""
    assert _problem("C_0 * X_0", backend="codegen").jacobian(np.array([1.0])) is None


class TestBestPoint:
    @pytest.mark.parametrize(
        "offers, x, value",
        [
            ([(0.5, 3.0), (0.2, 1.0)], [0.2], 1.0),
            ([(0.5, 1.0), (0.4, 2.0)], [0.5], 1.0),
            ([(0.5, 1.0), (0.4, 1.0)], [0.5], 1.0),
            ([(0.5, np.nan)], None, np.inf),
            ([(0.5, np.inf)], None, np.inf),
            ([(0.5, -np.inf)], None, np.inf),
            ([(2.0, 0.0)], None, np.inf),
            ([(0.5, 1.0), (2.0, 0.0)], [0.5], 1.0),
        ],
        ids=[
            "lower-replaces",
            "higher-ignored",
            "tie-keeps-earlier",
            "nan",
            "inf",
            "minus-inf",
            "out-of-bounds",
            "out-of-bounds-after-good",
        ],
    )
    def test_offer_keeps_best_finite_in_bounds(self, offers, x, value):
        """Keeps a point iff finite, strictly lowest and in bounds (0, 1). (clause)"""
        best = BestPoint(_capture(_BOUNDED_01))
        for c, v in offers:
            best.offer(np.array([c]), v)
        assert (None if best.x is None else best.x.tolist()) == x
        assert best.value == value

    def test_offer_stores_a_copy(self):
        """x is a copy: changing the offered array later does not change it. (clause)"""
        best = BestPoint(_capture(_BOUNDED_01))
        c = np.array([0.5])
        best.offer(c, 1.0)
        c[0] = 0.9
        assert best.x.tolist() == [0.5]


class TestEstimateParameters:
    @pytest.mark.parametrize("backend", ["stack", "codegen", "stack_py"])
    def test_recovers_coefficient(self, backend):
        """C*X_0 fitted to 2*X_0 gives C = 2 on every backend. (clause)"""
        pe = ScipyMinimize(_X, _y_linear, seed=0, settings=Settings(evaluator={"backend": backend}))
        rmse, params = pe.estimate_parameters(["C", "*", "X_0"])
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [2.0], atol=1e-5)

    def test_parameters_follow_parameter_labels(self):
        """Parameters come in the order of parameter_labels. (clause)"""
        expr = Expression(["C_1", "*", "X_0", "+", "C_0"], SymbolLibrary.default_symbols(2))
        pe = ScipyMinimize(_X, 2.0 * _X[:, 0] + 3.0, SymbolLibrary.default_symbols(2), seed=0)
        _, params = pe.estimate_parameters(expr)
        assert dict(zip(expr.parameter_labels, params)) == pytest.approx({"C_1": 2.0, "C_0": 3.0}, abs=1e-4)

    def test_repeated_label_is_one_parameter(self):
        """A label used twice is fitted as one parameter. (clause)"""
        pe = ScipyMinimize(_X, 3.0 * (_X[:, 0] + _X[:, 1]), seed=0)
        _, params = pe.estimate_parameters(["C_0", "*", "X_0", "+", "C_0", "*", "X_1"])
        np.testing.assert_allclose(params, [3.0], atol=1e-4)

    @pytest.mark.parametrize(
        "expr, y, rmse, params",
        [
            (["X_0", "+", "X_1"], _X[:, 0] + _X[:, 1] + 1.0, 1.0, []),
            (_spec(["C_0", "*", "X_0"], value=10.0, fixed=True), _y_linear, 8.0 * _SQRT21, [10.0]),
        ],
        ids=["no-constants", "all-fixed-outside-bounds"],
    )
    def test_no_free_parameters_evaluated_directly(self, minimize_calls, expr, y, rmse, params):
        """Without free parameters the expression is just evaluated. (clause; boundary: fixed value outside bounds)"""
        result = ScipyMinimize(_X, y, seed=0).estimate_parameters(expr)
        assert result[0] == pytest.approx(rmse)
        np.testing.assert_array_equal(result[1], params)
        assert minimize_calls == []

    @pytest.mark.parametrize(
        "bounds, coefficient, c, rmse, method",
        [
            ((0.0, 1.0), 2.0, 1.0, _SQRT21, "L-BFGS-B"),
            ((0.0, np.inf), 10.0, 10.0, 0.0, "L-BFGS-B"),
            ((0.0, 1.0), 2.0, 1.0, _SQRT21, "COBYLA"),
        ],
        ids=["upper-1", "upper-inf", "upper-1-cobyla"],
    )
    def test_spec_bounds_limit_fit(self, bounds, coefficient, c, rmse, method):
        """The fit stays in the spec's bounds; inf is unbounded. (clause)"""
        settings = Settings(minimize={"method": method})
        pe = ScipyMinimize(_X, coefficient * _X[:, 0], seed=0, settings=settings)
        result = pe.estimate_parameters(_spec(["C_0", "*", "X_0"], bounds=bounds))
        assert result[0] == pytest.approx(rmse, abs=1e-6)
        np.testing.assert_allclose(result[1], [c], atol=1e-5)

    @pytest.mark.parametrize(
        "default, c, rmse",
        [(None, 5.0, 5.0 * _SQRT21), (uniform_default((0, 1)), 1.0, 9.0 * _SQRT21)],
        ids=["default", "custom-0-1"],
    )
    def test_default_constant_bounds_apply(self, default, c, rmse):
        """Parameters without a spec are fitted in default_constant's bounds. (clause)"""
        pe = ScipyMinimize(_X, 10.0 * _X[:, 0], seed=0, default_constant=default)
        result = pe.estimate_parameters(["C", "*", "X_0"])
        assert result[0] == pytest.approx(rmse, rel=1e-6)
        np.testing.assert_allclose(result[1], [c], rtol=1e-6)

    @pytest.mark.parametrize("draw, start", [(10.0, 1.0), (-3.0, 0.0)], ids=["above", "below"])
    def test_draw_outside_bounds_clipped(self, fit_starts, draw, start):
        """A draw outside the bounds is clipped to the nearest bound. (clause)"""
        expr = _spec(["C_0", "*", "X_0"], prior=_Const(draw), bounds=(0.0, 1.0))
        ScipyMinimize(_X, _y_linear, seed=0).estimate_parameters(expr)
        np.testing.assert_array_equal(fit_starts[0], [start])

    def test_limits_not_applied(self):
        """max_constants is not applied by the estimator. (clause)"""
        pe = ScipyMinimize(_X, 2.0 * _X[:, 0] + 3.0, seed=0, settings=Settings(evaluator={"max_constants": 1}))
        rmse, params = pe.estimate_parameters(["C", "*", "X_0", "+", "C"])
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [2.0, 3.0], atol=1e-4)

    @pytest.mark.parametrize(
        "make_expr",
        [lambda: ["C_1", "*", "X_0", "+", "C_0"], lambda: Expression(["C_1", "*", "X_0", "+", "C_0"])],
        ids=["token-list", "expression"],
    )
    def test_parameters_follow_estimator_library(self, make_expr):
        """A token that is a literal in the library is not a parameter. (clause)"""
        lib = SymbolLibrary.default_symbols(2)
        lib.add_symbol("C_1", "lit", 5, "2.0")
        rmse, params = ScipyMinimize(_X, 2.0 * _X[:, 0] + 3.0, lib, seed=0).estimate_parameters(make_expr())
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [3.0], atol=1e-5)

    def test_inputs_not_mutated(self):
        """A fit leaves X, y, the token list and the specs unchanged. (implied)"""
        X, y = _X.copy(), _y_linear.copy()
        tokens = ["C", "*", "X_0", "+", "C_0"]
        spec = Constant(label="C_0", bounds=(0.0, 1.0))
        expr = Expression(list(tokens), free_constants=[spec])
        pe = ScipyMinimize(X, y, seed=0)
        pe.estimate_parameters(tokens)
        pe.estimate_parameters(expr)
        np.testing.assert_array_equal(X, _X)
        np.testing.assert_array_equal(y, _y_linear)
        assert tokens == ["C", "*", "X_0", "+", "C_0"]
        assert list(expr.free_constants) == [Constant(label="C_0", bounds=(0.0, 1.0))]

    @pytest.mark.parametrize("method", ["estimate_parameters", "estimate_parameters_with_info"])
    @pytest.mark.parametrize(
        "make_expr, exc, match",
        [
            (lambda: "C*X_0", TypeError, "expr"),
            (lambda: 42, TypeError, "expr"),
            (lambda: ["C", "+"], ExpressionParseError, None),
            (lambda: _spec(["C_0", "*", "X_0"], value=10.0), ValueError, "C_0"),
            (lambda: Expression(["C_0", "*", "X_0"], free_constants=[Constant(label="C_9")]), ValueError, "C_9"),
        ],
        ids=["str-expr", "int-expr", "malformed", "value-out-of-bounds", "unknown-label"],
    )
    def test_invalid_expr_raises(self, method, make_expr, exc, match):
        """Invalid expressions or specs raise the documented errors. (clause)"""
        pe = ScipyMinimize(_X, _y_linear, seed=0)
        with pytest.raises(exc, match=match):
            getattr(pe, method)(make_expr())

    @pytest.mark.parametrize(
        "expr, default, start",
        [
            (_spec(["C_0", "*", "X_0"], prior=_PpfConst(1.5, 4.2)), None, 1.5),
            (_spec(["C_0", "*", "X_0"], prior=_Const(4.2)), None, 4.2),
            (["C", "*", "X_0"], Constant(prior=_Const(4.2), bounds=(0, np.inf)), 4.2),
        ],
        ids=["ppf", "no-ppf", "default-no-ppf"],
    )
    def test_prior_draw_uses_ppf_when_available(self, fit_starts, expr, default, start):
        """A start is the prior's ppf, or a direct draw; defaults too. (detail)"""
        ScipyMinimize(_X, _y_linear, seed=0, default_constant=default).estimate_parameters(expr)
        np.testing.assert_array_equal(fit_starts[0], [start])

    @pytest.mark.parametrize(
        "cls, X, expr",
        [
            # log(X_0 - X_1) = log(0) = -inf on every row
            (ScipyMinimize, np.column_stack([_X[:, 0], _X[:, 0]]), _LOG_UNDEFINED),
            # residuals of about 1e156 overflow when squared
            (ScipyLeastSquares, _X, _spec(["C_0", "*", "X_0"], value=1e155, bounds=(-1e300, 1e300))),
            (LevenbergMarquardt, _X, _LOG_UNDEFINED),
            (LevenbergMarquardt, _X, _spec(["C_0", "*", "X_0"], value=1e155, bounds=(-1e300, 1e300))),
            # finite residuals at C_0 = 0, but a derivative (1e308 times the prior's width) that overflows
            (LevenbergMarquardt, np.full((4, 1), 1e308), _spec(["C_0", "*", "X_0"], value=0.0)),
            (ThoroughLevenbergMarquardt, _X, _LOG_UNDEFINED),
            # no value: the outlier-proof starts overflow too
            (ThoroughLevenbergMarquardt, _X, _spec(["C_0", "*", "X_0"], prior=_Const(1e155), bounds=(-1e300, 1e300))),
        ],
        ids=[
            "minimize-infinite-rmse",
            "least-squares-overflow",
            "lm-undefined",
            "lm-overflow",
            "lm-derivative-overflow",
            "thorough-undefined",
            "thorough-overflow",
        ],
    )
    def test_fit_emits_no_runtime_warning(self, cls, X, expr):
        """A fit with infinite or overflowing values emits no RuntimeWarning. (implied)"""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cls(X, _y_linear, seed=0).estimate_parameters(expr)
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


_SEED_BASE = ["C_0", "*", "X_0", "+", "C_1"]


class TestSeeding:
    @pytest.mark.parametrize(
        "expr",
        [["C", "*", "X_0", "+", "C"], _spec(["C_0", "*", "X_0", "+", "C"], prior=_Draw())],
        ids=["default-prior", "prior-without-ppf"],
    )
    def test_same_seed_same_fit(self, fit_starts, expr):
        """Two estimators with the same seed give the same fit. (implied)"""
        a = ScipyMinimize(_X, _y_linear, seed=3, settings=_ONE_START).estimate_parameters(expr)
        b = ScipyMinimize(_X, _y_linear, seed=3, settings=_ONE_START).estimate_parameters(expr)
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])

    def test_fit_independent_of_earlier_fits(self, fit_starts):
        """A fit's start does not depend on earlier fits. (clause)"""
        ScipyMinimize(_X, _y_linear, seed=4, settings=_ONE_START).estimate_parameters(["C", "*", "X_0"])
        pe = ScipyMinimize(_X, _y_linear, seed=4, settings=_ONE_START)
        pe.estimate_parameters(["C", "+", "X_1"])
        pe.estimate_parameters(["C", "*", "X_0"])
        np.testing.assert_array_equal(fit_starts[0], fit_starts[2])

    @pytest.mark.parametrize(
        "seed, tokens, value",
        [(2, _SEED_BASE, 1.0), (1, ["C_0", "*", "X_1", "+", "C_1"], 1.0), (1, _SEED_BASE, 2.0)],
        ids=["seed", "tokens", "specs"],
    )
    def test_start_changes_with(self, fit_starts, seed, tokens, value):
        """The drawn start depends on seed, tokens and specs. (clause)"""
        ScipyMinimize(_X, _y_linear, seed=1, settings=_ONE_START).estimate_parameters(
            Expression(_SEED_BASE, free_constants=[Constant(label="C_1", value=1.0)])
        )
        ScipyMinimize(_X, _y_linear, seed=seed, settings=_ONE_START).estimate_parameters(
            Expression(tokens, free_constants=[Constant(label="C_1", value=value)])
        )
        assert fit_starts[0][0] != fit_starts[1][0]

    @pytest.mark.parametrize(
        "first, second",
        [
            (
                Expression(_SEED_BASE, free_constants=[Constant(label="C_0", bounds=(0, 1)), Constant(label="C_1")]),
                Expression(_SEED_BASE, free_constants=[Constant(label="C_1"), Constant(label="C_0", bounds=(0, 1))]),
            ),
            (_SEED_BASE, Expression(_SEED_BASE)),
        ],
        ids=["specs-reordered", "list-vs-expression"],
    )
    def test_start_unchanged_by(self, fit_starts, first, second):
        """Spec order and list-vs-Expression don't change the start. (clause)"""
        ScipyMinimize(_X, _y_linear, seed=1, settings=_ONE_START).estimate_parameters(first)
        ScipyMinimize(_X, _y_linear, seed=1, settings=_ONE_START).estimate_parameters(second)
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])

    def test_no_seed_gives_fresh_starts(self, fit_starts):
        """With seed=None each fit draws a fresh start. (clause)"""
        pe = ScipyMinimize(_X, _y_linear, settings=_ONE_START)
        pe.estimate_parameters(["C", "*", "X_0"])
        pe.estimate_parameters(["C", "*", "X_0"])
        assert fit_starts[0][0] != fit_starts[1][0]

    def test_estimator_draws_do_not_change_starts(self):
        """Each start has its own rng: own draws never move starts. (clause)"""

        class Draws(ParameterEstimator):
            extra = 100

            def prepare(self):
                self.x0s, self.firsts = [], []

            def fit_one(self, problem, x0, rng):
                self.x0s.append(x0.copy())
                self.firsts.append(rng.random())
                rng.normal(size=self.extra)
                return StartResult(x0, problem.objective(x0))

        class Quiet(Draws):
            extra = 0

        three = Settings(estimation={"num_starts": 3})
        expr = ["C", "*", "X_0", "+", "C"]
        draws, quiet, single = (
            Draws(_X, _y_linear, seed=3, settings=three),
            Quiet(_X, _y_linear, seed=3, settings=three),
            Draws(_X, _y_linear, seed=3, settings=_ONE_START),
        )
        draws.estimate_parameters(expr)
        quiet.estimate_parameters(expr)
        single.estimate_parameters(expr)
        np.testing.assert_array_equal(draws.x0s, quiet.x0s)
        assert draws.firsts == quiet.firsts and len(set(draws.firsts)) == 3
        assert single.firsts == draws.firsts[:1]

    @pytest.mark.slow
    def test_starts_reproducible_across_processes(self):
        """Starts are equal across processes with different hashing. (clause)"""
        code = (
            "from unittest.mock import patch\n"
            "import numpy as np\n"
            "from scipy.optimize import minimize\n"
            "from SRToolkit.dataset.sampling import LogUniformSampling\n"
            "from SRToolkit.evaluation.parameter_estimator import ScipyMinimize\n"
            "from SRToolkit.utils import Constant, Expression\n"
            "def show(fn, x0, **kw):\n"
            "    print(repr(x0.tolist()))\n"
            "    return minimize(fn, x0, **kw)\n"
            "X = np.array([[1.0, 2.0], [3.0, 4.0]])\n"
            "spec = Constant(label='C_0', prior=LogUniformSampling(0.1, 10.0))\n"
            "with patch('SRToolkit.evaluation.parameter_estimator.minimize', side_effect=show):\n"
            "    ScipyMinimize(X, X[:, 0], seed=1).estimate_parameters(\n"
            "        Expression(['C_0', '*', 'X_0', '+', 'C'], free_constants=[spec]))\n"
        )
        outputs = [
            subprocess.run(
                [sys.executable, "-c", code],
                env={**os.environ, "PYTHONHASHSEED": hash_seed},
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            for hash_seed in ("1", "2")
        ]
        assert outputs[0] == outputs[1] != ""


class TestMultipleStarts:
    @pytest.mark.parametrize(
        "base, attributes, num_starts, expected",
        [
            (ParameterEstimator, {}, None, 2),
            (ParameterEstimator, {"default_num_starts": 5}, None, 5),
            (ParameterEstimator, {"default_num_starts": 5}, 3, 3),
            (ThoroughLevenbergMarquardt, {}, None, 400),
        ],
        ids=["base-2", "custom-5", "setting-wins-3", "thorough-400"],
    )
    def test_default_num_starts_used_when_none(self, base, attributes, num_starts, expected):
        """num_starts=None runs the estimator's default_num_starts. (clause)"""
        shapes = []

        def fit(self, problem, x0s, rngs):
            shapes.append((x0s.shape, len(rngs)))
            return [StartResult(x0s[0], 0.0)]

        cls = type("_Starts", (base,), {"fit": fit, **attributes})
        settings = Settings(estimation={"num_starts": num_starts})
        cls(_X, _y_linear, seed=0, settings=settings).estimate_parameters(["C", "*", "X_0"])
        assert shapes == [((expected, 1), expected)]

    @pytest.mark.parametrize(
        "expr",
        [["C", "*", "X_0", "+", "C"], _spec(["C_0", "*", "X_0", "+", "C"], prior=_WideDraw())],
        ids=["ppf", "no-ppf"],
    )
    def test_first_start_is_single_start_fit(self, fit_starts, expr):
        """num_starts=k starts where the fits with fewer starts do. (clause)"""
        y = np.sin(_X[:, 0])
        errors = []
        for num_starts in (1, 2, 4):
            settings = Settings(estimation={"num_starts": num_starts})
            errors.append(ScipyMinimize(_X, y, seed=5, settings=settings).estimate_parameters(expr)[0])
        one, two, four = fit_starts[:1], fit_starts[1:3], fit_starts[3:]
        np.testing.assert_array_equal(two[:1], one)
        np.testing.assert_array_equal(four[:2], two)
        assert errors[2] <= errors[1] <= errors[0]

    def test_further_starts_draw_from_prior(self, fit_starts):
        """Further starts ignore the spec value; fixed stays fixed. (clause)"""
        specs = [
            Constant(label="C_0", value=0.5, prior=UniformSampling(3.0, 4.0)),
            Constant(label="C_1", value=1.0, fixed=True),
        ]
        expr = Expression(["C_0", "*", "X_0", "+", "C_1"], free_constants=specs)
        pe = ScipyMinimize(_X, _y_linear, seed=0, settings=Settings(estimation={"num_starts": 3}))
        _, params = pe.estimate_parameters(expr)
        assert len(fit_starts) == 3
        np.testing.assert_array_equal(fit_starts[0], [0.5])
        assert 3.0 <= fit_starts[1][0] <= 4.0 and 3.0 <= fit_starts[2][0] <= 4.0
        assert params[1] == 1.0

    def test_further_starts_recover_undefined_first_start(self):
        """Further starts recover a fit whose first start is undefined. (clause)"""
        X = _X[:, :1]
        y = np.sqrt(10.0 - X[:, 0])
        expr = _spec(
            ["sqrt", "(", "C_0", "-", "X_0", ")"], value=0.0, prior=UniformSampling(8.0, 12.0), bounds=(-20, 20)
        )
        lib = SymbolLibrary.default_symbols(1)
        one = ScipyMinimize(X, y, lib, seed=0, settings=_ONE_START).estimate_parameters(expr)
        settings = Settings(estimation={"num_starts": 3})
        rmse, params = ScipyMinimize(X, y, lib, seed=0, settings=settings).estimate_parameters(expr)
        assert not np.isfinite(one[0])
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [10.0], atol=1e-5)


class TestEstimateParametersInfo:
    def test_matches_estimate_parameters(self):
        """rmse and parameters equal estimate_parameters'. (clause)"""
        settings = Settings(estimation={"num_starts": 2})
        a = ScipyMinimize(_X, _y_linear, seed=3, settings=settings).estimate_parameters_with_info(
            ["C", "*", "X_0", "+", "C"]
        )
        b = ScipyMinimize(_X, _y_linear, seed=3, settings=settings).estimate_parameters(["C", "*", "X_0", "+", "C"])
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])

    @pytest.mark.parametrize(
        "expr",
        [["X_0", "+", "X_1"], _spec(["C_0", "*", "X_0"], value=2.0, fixed=True)],
        ids=["no-constants", "all-fixed"],
    )
    def test_info_empty_without_free_parameters(self, expr):
        """info is empty when the optimizer did not run. (clause)"""
        assert ScipyMinimize(_X, _y_linear, seed=0).estimate_parameters_with_info(expr)[2] == {}

    @pytest.mark.parametrize(
        "outputs, num_starts, expected",
        [
            (
                [
                    ([2.0], 2.0, {"evaluations": 2, "iterations": 1, "converged": False, "message": "a", "extra": 1}),
                    ([1.0], 1.0, {"evaluations": 5, "iterations": 3, "converged": True, "extra": 2}),
                ],
                2,
                {"evaluations": 7, "iterations": 4, "converged": True, "extra": 2, "best_start": 1},
            ),
            (
                [([2.0], 2.0, {"converged": False, "message": "a"}), ([1.0], 1.0, {"converged": True})],
                2,
                {"converged": True, "best_start": 1},
            ),
            (
                [([2.0], 2.0, {"evaluations": 2, "iterations": 1, "converged": True})],
                3,
                {"evaluations": 2, "iterations": 1, "converged": True, "best_start": 0},
            ),
        ],
        ids=["reported", "not-reported", "stopped-early"],
    )
    def test_info_combines_starts(self, outputs, num_starts, expected):
        """Best start's info, counts summed where reported, best_start added. (clause)"""
        # The base class's own objective computation of the result is not counted (7, not 8). (detail)
        pe = _returning(outputs, num_starts)
        assert pe.estimate_parameters_with_info(["C", "*", "X_0"])[2] == expected


class TestFitContract:
    """The base class chooses the start by the estimator's loss and checks what fit returns."""

    @pytest.mark.parametrize(
        "outputs, chosen, best_start, finite",
        [
            ([([1.0], 3.0), ([2.0], 1.0), ([3.0], 2.0)], [2.0], 1, True),
            ([([1.0], 3.0), ([-1.0], 1.0), ([3.0], 2.0)], [-1.0], 1, False),
            ([([1.0], np.nan), ([2.0], np.inf), ([9.0], 0.0)], [1.0], 0, True),
            ([([2.0], np.nan), ([1.0], 1.0)], [1.0], 1, True),
            ([([1.0], 1.0), ([2.0], 1.0)], [1.0], 0, True),
            ([([1.0], 1.0), ([2.0], -np.inf)], [1.0], 0, True),
            ([([9.0], 0.0), ([2.0], 1.0)], [2.0], 1, True),
        ],
        ids=[
            "lowest-loss",
            "undefined-objective-reported",
            "all-fail-first-start",
            "nan-loss-skipped",
            "tie-earliest",
            "minus-inf-fails",
            "out-of-bounds-lowest-skipped",
        ],
    )
    def test_chosen_start_is_lowest_valid_loss(self, outputs, chosen, best_start, finite):
        """Lowest finite in-bounds loss, earliest on ties, else start 0. (clause)"""
        pe = _returning(outputs, len(outputs))
        # ln(C*X_0) is undefined for C = -1 (X_0 > 0); C = 9 is outside the default bounds (-5, 5).
        with patch.object(FitProblem, "objective", autospec=True, side_effect=FitProblem.objective) as objective:
            error, parameters, info = pe.estimate_parameters_with_info(["ln", "(", "C", "*", "X_0", ")"])
        assert objective.call_count == 1
        np.testing.assert_array_equal(parameters, chosen)
        assert info["best_start"] == best_start
        assert bool(np.isfinite(error)) is finite

    def test_best_start_is_chosen_by_loss_and_scored_by_objective(self):
        """The start with the lowest loss wins, even with a worse objective, which is reported. (clause)"""
        error, parameters, info = _returning([([2.0], 3.0), ([1.0], 1.0)], 2).estimate_parameters_with_info(
            ["C", "*", "X_0"]
        )
        assert parameters.tolist() == [1.0] and info["best_start"] == 1
        assert error == pytest.approx(np.sqrt(np.mean((_X[:, 0] - _y_linear) ** 2)))

    @pytest.mark.parametrize(
        "access",
        [
            lambda est, problem: est.X,
            lambda est, problem: est.y,
            lambda est, problem: problem.X,
            lambda est, problem: problem.y,
        ],
        ids=["self.X", "self.y", "problem.X", "problem.y"],
    )
    def test_data_is_read_only(self, access):
        """An estimator cannot change its data, directly or through the problem. (clause)"""

        class Writes(ParameterEstimator):
            def fit_one(self, problem, x0, rng):
                data = access(self, problem)
                data[0] = 99.0
                return StartResult(x0, 0.0)

        X, y = _X.copy(), _y_linear.copy()
        with pytest.raises(ValueError, match="read-only"):
            Writes(X, y).estimate_parameters(["C", "*", "X_0"])
        X[0, 0] = y[0] = 99.0  # the caller's arrays stay writable

    @pytest.mark.parametrize(
        "outputs, num_starts, tokens",
        [
            ([], 2, ["C", "*", "X_0"]),
            ([([2.0], 0.0), ([2.0], 0.0)], 1, ["C", "*", "X_0"]),
            ([([2.0], 0.0)], 1, ["C", "*", "X_0", "+", "C"]),
            ([([2.0, 0.0, 1.0], 0.0)], 1, ["C", "*", "X_0", "+", "C"]),
            ([([[2.0, 0.0]], 0.0)], 1, ["C", "*", "X_0", "+", "C"]),
            ([([2.0], None)], 1, ["C", "*", "X_0"]),
            ([([2.0], "low")], 1, ["C", "*", "X_0"]),
        ],
        ids=["no-results", "too-many-results", "short", "long", "2-D", "loss-None", "loss-str"],
    )
    def test_broken_contract_raises(self, outputs, num_starts, tokens):
        """Wrong result count, parameter shape or loss raises, naming it. (clause)"""
        with pytest.raises(ValueError, match=r"_R"):
            _returning(outputs, num_starts).estimate_parameters(tokens)

    def test_default_fit_calls_fit_one_per_start(self):
        """Default fit calls fit_one per row of x0s, in order, with its rng. (clause)"""

        class Records(ParameterEstimator):
            def prepare(self):
                self.one_calls = []

            def fit(self, problem, x0s, rngs):
                self.x0s, self.rngs = x0s.copy(), list(rngs)
                return super().fit(problem, x0s, rngs)

            def fit_one(self, problem, x0, rng):
                self.one_calls.append((x0.copy(), rng))
                return StartResult(x0, problem.objective(x0))

        expr = Expression(
            ["C_0", "*", "X_0", "+", "C_1"],
            free_constants=[Constant(label="C_0", bounds=(0.0, 1.0)), Constant(label="C_1", bounds=(0.0, 1.0))],
        )
        pe = Records(_X, _y_linear, seed=0, settings=Settings(estimation={"num_starts": 3}))
        pe.estimate_parameters(expr)
        assert pe.x0s.shape == (3, 2) and np.all((pe.x0s >= 0.0) & (pe.x0s <= 1.0))
        np.testing.assert_array_equal([x0 for x0, _ in pe.one_calls], pe.x0s)
        assert [rng for _, rng in pe.one_calls] == pe.rngs and len(pe.rngs) == 3


def _max_abs_error(predict, X, y):
    return float(np.max(np.abs(y - predict(X))))


# A constant fitted to [0, 0, 0, 10]: the max absolute error is lowest at 5 (value 5), the RMSE at 2.5.
_X_STEP, _y_STEP = np.zeros((4, 1)), np.array([0.0, 0.0, 0.0, 10.0])


class TestMetric:
    """The objective is a named metric or a lower-is-better callable."""

    def test_callable_metric_is_minimised_and_reported(self):
        """A callable metric(predict, X, y) is the objective that is fitted and reported. (clause)"""
        pe = ScipyMinimize(_X_STEP, _y_STEP, SymbolLibrary.default_symbols(1), seed=0, metric=_max_abs_error)
        error, parameters = pe.estimate_parameters(["C"])
        assert parameters[0] == pytest.approx(5.0, abs=0.05) and error == pytest.approx(5.0, abs=0.05)

    @pytest.mark.parametrize(
        "metric, exc", [(5, TypeError), ("r2", ValueError), ("nrmse", ValueError)], ids=["int", "r2", "nrmse"]
    )
    def test_invalid_metric_raises(self, metric, exc):
        """A metric that is neither callable nor a fit metric name raises. (clause)"""
        with pytest.raises(exc, match="metric"):
            ScipyMinimize(_X, _y_linear, metric=metric)


class TestScipyMinimize:
    def test_rmse_kept_when_optimizer_ends_undefined(self, minimize_calls):
        """rmse is the lowest finite value even if the run ends undefined. (clause)"""
        pe = ScipyMinimize(
            _X_SQRT,
            _y_SQRT,
            symbol_library=SymbolLibrary.default_symbols(1),
            settings=_ONE_START,
            default_constant=uniform_default((-2, 10)),
        )
        rmse, params = pe.estimate_parameters(_spec(_SQRT_EXPR, value=4.0))
        values = np.array(minimize_calls[0]["values"])
        assert not np.isfinite(minimize_calls[0]["result"].fun)
        assert rmse == values[np.isfinite(values)].min()
        assert rmse == pytest.approx(np.sqrt(np.mean((np.sqrt(params[0] - _X_SQRT[:, 0]) - _y_SQRT) ** 2)))

    @pytest.mark.parametrize(
        "settings, converged, keys",
        [
            ({}, True, {"converged", "evaluations", "iterations"}),
            ({"minimize": {"max_iter": 1}}, False, {"converged", "evaluations", "iterations", "message"}),
            ({"estimation": {"num_starts": 2}}, True, {"converged", "evaluations", "iterations", "best_start"}),
        ],
        ids=["converged", "not-converged", "two-starts"],
    )
    def test_info_keys(self, settings, converged, keys):
        """converged flag; message if not converged; best_start if k > 1. (clause)"""
        pe = ScipyMinimize(_DOC_X, _DOC_Y, seed=1, settings=_ONE_START.replace(**settings))
        info = pe.estimate_parameters_with_info(_DOC_EXPR)[2]
        assert set(info) == keys
        assert info["converged"] is converged

    def test_info_matches_optimizer_runs(self, minimize_calls):
        """info sums over starts and reports the best start's run. (clause)"""
        settings = Settings(estimation={"num_starts": 3}, minimize={"max_iter": 1})
        pe = ScipyMinimize(_X_SIN, _y_SIN, SymbolLibrary.default_symbols(1), seed=2, settings=settings)
        rmse, _, info = pe.estimate_parameters_with_info(_SIN_EXPR)
        best_per_start = [np.nanmin(np.where(np.isfinite(c["values"]), c["values"], np.nan)) for c in minimize_calls]
        best = minimize_calls[info["best_start"]]["result"]
        assert info["best_start"] == int(np.argmin(best_per_start)) == 1
        assert info["evaluations"] == sum(c["result"].nfev for c in minimize_calls)
        assert info["iterations"] == sum(c["result"].nit for c in minimize_calls)
        assert (info["converged"], info["message"]) == (False, best.message)
        assert best.success is False

    @pytest.mark.parametrize(
        "method, options",
        [
            ("L-BFGS-B", {"maxiter": 7, "gtol": 1e-2}),
            ("TNC", {"maxfun": 7, "gtol": 1e-2}),
            ("Nelder-Mead", {"maxiter": 7}),
        ],
        ids=["L-BFGS-B", "TNC", "Nelder-Mead"],
    )
    def test_minimize_settings_reach_optimizer(self, minimize_calls, method, options):
        """method, tol, max_iter and gtol reach minimize as documented. (clause)"""
        settings = Settings(minimize={"method": method, "tol": 1e-3, "gtol": 1e-2, "max_iter": 7})
        ScipyMinimize(_X, _y_linear, seed=0, settings=settings).estimate_parameters(["C", "*", "X_0"])
        kwargs = minimize_calls[0]["kwargs"]
        assert (kwargs["method"], kwargs["tol"], kwargs["options"]) == (method, 1e-3, options)

    @pytest.mark.filterwarnings("error::scipy.optimize.OptimizeWarning", "error:Method .* cannot handle bounds")
    @pytest.mark.parametrize("method", _ALLOWED_METHODS)
    def test_every_method_fits(self, method):
        """Every allowed method fits C*X_0 without an optimizer warning. (implied)"""
        pe = ScipyMinimize(_X, _y_linear, seed=0, settings=Settings(minimize={"method": method}))
        rmse, _ = pe.estimate_parameters(["C", "*", "X_0"])
        assert rmse < 1e-3

    def test_undefined_everywhere_returns_first_start(self, minimize_calls):
        """No finite point: first start's final point, loss inf. (detail)"""
        settings = Settings(estimation={"num_starts": 3})
        pe = _KeptMinimize(_X, _y_linear, seed=0, settings=settings)
        rmse, params = pe.estimate_parameters(_LOG_UNDEFINED)
        assert not np.isfinite(rmse)
        np.testing.assert_array_equal(params, minimize_calls[0]["result"].x)
        assert pe.results[0].loss == np.inf

    @pytest.mark.parametrize("method, caught", [("Powell", True), ("L-BFGS-B", False)], ids=["powell", "other"])
    def test_powell_raising_keeps_best_point(self, method, caught):
        """Where SciPy's Powell raises, the best point is returned, not converged. (regression)"""

        # Regression: the ValueError (zero search direction at the optimum) ended the run. Whether
        # SciPy raises depends on rounding, so it is stubbed.
        def raises_after_optimum(fn, x0, **kwargs):
            for c in (1.0, 2.0, 3.0):
                fn(np.array([c]))
            raise ValueError("zero-size array")

        pe = ScipyMinimize(_X, _y_linear, seed=0, settings=_ONE_START.replace(minimize={"method": method}))
        with patch("SRToolkit.evaluation.parameter_estimator.minimize", side_effect=raises_after_optimum):
            if not caught:
                with pytest.raises(ValueError, match="zero-size"):
                    pe.estimate_parameters(["C", "*", "X_0"])
                return
            rmse, params, info = pe.estimate_parameters_with_info(["C", "*", "X_0"])
        assert (rmse, params.tolist()) == (0.0, [2.0])
        assert info == {"converged": False, "evaluations": 3, "iterations": 0, "message": "zero-size array"}

    def test_powell_passes_on_errors_of_the_metric(self):
        """A ValueError of the metric is raised, also with Powell. (regression)"""
        # Regression: it was taken for SciPy's own, and a barely started fit was returned.
        calls = []

        def fails_once(predict, X, y):
            calls.append(1)
            if len(calls) == 2:
                raise ValueError("metric failed")
            return float(np.mean(np.abs(predict(X) - y)))

        settings = _ONE_START.replace(minimize={"method": "Powell"})
        with pytest.raises(ValueError, match="metric failed"):
            ScipyMinimize(_X, _y_linear, seed=0, settings=settings, metric=fails_once).estimate_parameters(
                ["C", "*", "X_0"]
            )

    def test_cobyla_reports_zero_iterations(self):
        """iterations is 0 for COBYLA, which reports no nit. (detail)"""
        pe = ScipyMinimize(_X, _y_linear, seed=0, settings=Settings(minimize={"method": "COBYLA"}))
        assert pe.estimate_parameters_with_info(["C", "*", "X_0"])[2]["iterations"] == 0


class TestScipyLeastSquares:
    """ScipyLeastSquares fits on the problem's residuals."""

    @pytest.mark.parametrize(
        "bounds, value, c, error",
        [
            ((-np.inf, np.inf), None, 2.0, 0.0),
            ((0.0, 1.0), 0.5, 1.0, _SQRT21),
        ],
        ids=["unbounded", "upper-1"],
    )
    def test_fits_within_bounds(self, bounds, value, c, error):
        """C*X_0 fitted to 2*X_0 gives C = 2, or the bound 1. (clause)"""
        pe = ScipyLeastSquares(_X, _y_linear, seed=0)
        result = pe.estimate_parameters(_spec(["C_0", "*", "X_0"], bounds=bounds, value=value))
        assert result[0] == pytest.approx(error, abs=1e-8)
        np.testing.assert_allclose(result[1], [c], atol=1e-6)

    @pytest.mark.parametrize(
        "bounds, value, x0",
        [
            ((1.0, 3.0), 1.0, 1.002),
            ((1.0, 3.0), 3.0, 2.998),
            ((5.0, np.inf), 5.0, 5.005),
            ((-np.inf, 0.5), 0.5, 0.499),
            ((0.0, 1.0), 0.5, 0.5),
        ],
        ids=["lower", "upper", "lower-other-side-unbounded", "upper-small-bound", "inside-unchanged"],
    )
    def test_start_on_bound_moved_inside(self, least_squares_calls, bounds, value, x0):
        """A start on a bound moves inward by 1e-3 of the width, or of max(1, |bound|). (detail)"""
        ScipyLeastSquares(_X, _y_linear, seed=0).estimate_parameters(
            _spec(["C_0", "*", "X_0"], bounds=bounds, value=value)
        )
        np.testing.assert_allclose(least_squares_calls[0]["x0"], [x0], rtol=1e-12)

    def test_least_squares_settings_reach_optimizer(self, least_squares_calls):
        """The least_squares section reaches scipy as given. (clause)"""
        section = {
            "method": "dogbox",
            "ftol": 1e-3,
            "xtol": 1e-4,
            "gtol": 1e-5,
            "max_nfev": 7,
            "loss": "huber",
            "f_scale": 2.0,
        }
        pe = ScipyLeastSquares(_X, _y_linear, seed=0, settings=Settings(least_squares=section))
        pe.estimate_parameters(["C", "*", "X_0"])
        kwargs = least_squares_calls[0]["kwargs"]
        assert {key: kwargs.get(key) for key in section} == section

    def test_minimises_squares_whatever_the_metric(self):
        """Squares are minimised (C = mean), the metric (MAE) reported. (clause)"""
        # The MAE's own optimum on [0, 0, 0, 10] is the median, C = 0 (MAE 2.5).
        pe = ScipyLeastSquares(_X_STEP, _y_STEP, SymbolLibrary.default_symbols(1), seed=0, metric="mae")
        error, parameters = pe.estimate_parameters(["C"])
        np.testing.assert_allclose(parameters, [2.5], atol=1e-6)
        assert error == pytest.approx((3 * 2.5 + 7.5) / 4)

    def test_linear_loss_returns_best_evaluated_point(self):
        """With the linear loss, the best point evaluated is returned, not the last. (clause)"""
        from scipy.optimize import OptimizeResult

        def ends_at_worse_point(fn, x0, *args, **kwargs):
            end = np.array([3.0])
            fun = np.asarray(fn(end), dtype=float)
            return OptimizeResult(
                x=end,
                cost=0.0,
                fun=fun,
                status=1,
                success=True,
                nfev=1,
                njev=1,
                message="stub",
                optimality=0.0,
                active_mask=np.zeros(1),
                jac=np.zeros((fun.size, 1)),
                grad=np.zeros(1),
            )

        # C_0*X_0 on y = 2*X_0 is exact at the start 2.0; the stubbed optimizer ends at 3.0.
        pe = _KeptLeastSquares(_X, _y_linear, seed=0)
        with patch("SRToolkit.evaluation.parameter_estimator.least_squares", side_effect=ends_at_worse_point):
            objective, parameters = pe.estimate_parameters(_spec(["C_0", "*", "X_0"], value=2.0))
        np.testing.assert_array_equal(parameters, [2.0])
        assert objective == 0.0 and pe.results[0].loss == 0.0

    @pytest.mark.parametrize(
        "section, converged",
        [({}, True), ({"max_nfev": 1}, False), ({"loss": "soft_l1"}, True)],
        ids=["converged", "max_nfev-1", "robust-loss"],
    )
    def test_info_reports_optimizer_run(self, least_squares_calls, section, converged):
        """converged = status > 0, evaluations, iterations = njev, message. (clause)"""
        pe = ScipyLeastSquares(_X, _y_linear, seed=0, settings=_ONE_START.replace(least_squares=section))
        info = pe.estimate_parameters_with_info(["C", "*", "X_0"])[2]
        call = least_squares_calls[0]
        result = call["result"]
        assert info["converged"] is converged is bool(result.status > 0)
        # Every residual computation counts: the check at x0 and each optimizer call (FD included).
        assert info["evaluations"] == len(call["points"]) + 1
        assert info["iterations"] == result.njev
        assert info.get("message") == (None if converged else result.message)

    def test_not_finite_at_x0_fails_without_optimizer(self, least_squares_calls):
        """Not finite at x0: start fails at x0, optimizer not run. (detail)"""
        # Decided: the failed start returns x0 itself.
        pe = _KeptLeastSquares(_X, _y_linear, seed=0, settings=Settings(estimation={"num_starts": 2}))
        error, parameters, info = pe.estimate_parameters_with_info(_LOG_UNDEFINED)
        assert not np.isfinite(error)
        assert least_squares_calls == []
        np.testing.assert_array_equal(parameters, pe.x0s[0])
        assert info == {
            "converged": False,
            "message": "Not finite at x0.",
            "evaluations": 2,
            "iterations": 0,
            "best_start": 0,
        }

    @pytest.mark.parametrize("x", [20.0, 0.0], ids=["out-of-bounds", "undefined"])
    def test_robust_loss_bad_final_point_fails_start(self, x):
        """Robust loss: an undefined or out-of-bounds end fails the start. (detail)"""
        from scipy.optimize import OptimizeResult
        from scipy.optimize import least_squares as real_least_squares

        calls = []

        def first_ends_at_x(fn, x0, *args, **kwargs):
            calls.append(x0)
            if len(calls) > 1:
                return real_least_squares(fn, x0, *args, **kwargs)
            end = np.array([x])
            fun = np.asarray(fn(end), dtype=float)
            return OptimizeResult(
                x=end,
                cost=0.0,
                fun=fun,
                status=1,
                success=True,
                nfev=1,
                njev=1,
                message="stub",
                optimality=0.0,
                active_mask=np.zeros(1),
                jac=np.zeros((fun.size, 1)),
                grad=np.zeros(1),
            )

        # sqrt(C_0 - X_0) on X_0 in [0.5, 1.5] is undefined for C_0 = 0; 20 is above the bound 10.
        expr = _spec(_SQRT_EXPR, prior=UniformSampling(3.0, 10.0), bounds=(-2.0, 10.0))
        settings = Settings(estimation={"num_starts": 2}, least_squares={"loss": "soft_l1"})
        pe = ScipyLeastSquares(_X_SQRT, _y_SQRT, SymbolLibrary.default_symbols(1), seed=0, settings=settings)
        with patch("SRToolkit.evaluation.parameter_estimator.least_squares", side_effect=first_ends_at_x):
            error, parameters, info = pe.estimate_parameters_with_info(expr)
        assert len(calls) == 2
        # y = sqrt(2 - X_0), so start 1 is a real soft_l1 fit to the optimum C_0 = 2.
        assert info["best_start"] == 1
        np.testing.assert_allclose(parameters, [2.0], atol=1e-5)
        assert error == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("loss, start_loss", [("linear", np.inf), ("soft_l1", np.nan)], ids=["linear", "robust"])
    def test_optimizer_error_fails_start(self, loss, start_loss):
        """SciPy failing on non-finite residuals mid-fit ends the start without raising. (detail)"""
        # x0's RMSE overflows, so the linear loss keeps x0 with loss inf; a robust loss fails (nan).
        expr = _spec(["exp", "(", "C_0", "*", "X_0", ")"], value=101.0, bounds=(-200.0, 200.0))
        pe = _KeptLeastSquares(_X, _y_linear, seed=0, settings=_ONE_START.replace(least_squares={"loss": loss}))
        objective, parameters, info = pe.estimate_parameters_with_info(expr)
        assert not np.isfinite(objective)
        np.testing.assert_array_equal(parameters, [101.0])
        np.testing.assert_equal(pe.results[0].loss, start_loss)
        assert info["converged"] is False and info["message"]
        assert {"converged", "evaluations", "iterations", "message"} <= set(info)


class TestLevenbergMarquardt:
    """LevenbergMarquardt screens starting points and fits the squared residuals within the bounds."""

    SIN = ["sin", "(", "C_0", "*", "X_0", ")"]  # _SIN_EXPR with a label, to take specs

    @pytest.mark.parametrize("unit", [1.0, 1e-4], ids=["unit-1", "small-data"])
    @pytest.mark.parametrize(
        "bounds, start, c, error",
        [
            ((-np.inf, np.inf), {"value": 0.5}, 2.0, 0.0),
            ((0.0, 1.0), {}, 1.0, _SQRT21),
            ((3.0, 4.0), {"value": 4.0}, 3.0, _SQRT21),
            ((1.0, 3.0), {"value": 3.0}, 2.0, 0.0),
            ((-np.inf, np.inf), {"value": 2.0}, 2.0, 0.0),
            ((-np.inf, np.inf), {"value": 1e9}, 2.0, 0.0),
            ((-np.inf, np.inf), {"prior": _PpfConst(0.5, 0.5)}, 2.0, 0.0),
        ],
        ids=["unbounded", "upper-1", "lower-3", "start-on-bound", "exact-start", "far-start", "zero-width-prior"],
    )
    def test_lm_fits_within_bounds(self, bounds, start, c, error, unit):
        """C*X_0 fitted to 2*X_0 gives C = 2, or the nearest bound. (clause)"""
        # The unit of the data scales the error, not C.
        pe = LevenbergMarquardt(unit * _X, unit * _y_linear, seed=0, settings=_ONE_START)
        result = pe.estimate_parameters_with_info(_spec(["C_0", "*", "X_0"], bounds=bounds, **start))
        assert result[0] == pytest.approx(unit * error, abs=1e-7 * unit)
        np.testing.assert_allclose(result[1], [c], atol=1e-7)
        assert bounds[0] <= result[1][0] <= bounds[1]
        assert result[2]["converged"] is True

    @pytest.mark.parametrize("value", [None, 2.5], ids=["drawn", "at-optimum"])
    def test_lm_minimises_squares_whatever_the_metric(self, value):
        """Squares are minimised (C = mean), the metric (MAE) reported. (clause)"""
        # The MAE's own optimum on [0, 0, 0, 10] is the median, C = 0 (MAE 2.5). A start at the optimum
        # has no step that lowers the error, which is convergence. Otherwise ftol = 1e-3 ends the fit at a
        # step d with 4 d^2 <= 1e-3 * SSE (75 at best), d <= 0.14, of which the damping leaves 0.1 %.
        pe = LevenbergMarquardt(_X_STEP, _y_STEP, SymbolLibrary.default_symbols(1), seed=0, metric="mae")
        error, parameters, info = pe.estimate_parameters_with_info(_spec(["C_0"], value=value))
        np.testing.assert_allclose(parameters, [2.5], atol=2e-4)
        assert error == pytest.approx((3 * 2.5 + 7.5) / 4, abs=1e-4)
        assert info["converged"] is True

    @pytest.mark.parametrize("prior", [None, _WideDraw()], ids=["ppf", "no-ppf"])
    def test_screening_picks_better_start(self, prior):
        """A start is the best of 50 points; 1 point is the drawn start itself. (clause)"""
        # The error of sin(C*x) is lowest around C = 3; 50 draws from a range of 5 or 10 leave no gap of 1 there.
        begins, drawn = {}, {}
        for points in (1, 50):
            settings = _ONE_START.replace(levenberg_marquardt={"screening_points": points})
            fits = [
                _KeptLM(_X_SIN, _y_SIN, SymbolLibrary.default_symbols(1), seed=seed, settings=settings)
                for seed in range(5)
            ]
            errors = [pe.estimate_parameters(_spec(self.SIN, prior=prior))[0] for pe in fits]
            begins[points] = [pe.points[0][0] for pe in fits]
            drawn[points] = [pe.x0s[0, 0] for pe in fits]
        assert begins[1] == drawn[1] == drawn[50]
        assert max(np.abs(np.array(drawn[1]) - 3.0)) > 1.0
        np.testing.assert_allclose(begins[50], 3.0, atol=0.5)
        assert max(errors) < 1e-6  # with 50 points

    @pytest.mark.parametrize("bounds, prior_range", [((3, 9), (0, 12)), ((0, 3), (0, 4))], ids=["lower", "upper"])
    def test_screened_draws_clipped_to_bounds(self, bounds, prior_range):
        """A further draw outside the bounds is moved to the nearest one. (clause)"""
        # The bound 3 is the exact fit, so it is the best point as soon as one of the 50 draws is beyond it
        # (a quarter are).
        begins = []
        for seed in range(5):
            pe = _KeptLM(_X_SIN, _y_SIN, SymbolLibrary.default_symbols(1), seed=seed, settings=_ONE_START)
            pe.estimate_parameters(_spec(self.SIN, prior=UniformSampling(*prior_range), bounds=bounds))
            begins.append(pe.points[0][0])
        assert begins == [3.0] * 5

    @pytest.mark.parametrize("rows, c", [(1, 1.5), (3, 1.5), (-1, -1.0376)], ids=["1-row", "3-rows", "all-rows"])
    def test_screening_compares_on_screening_rows(self, rows, c):
        """Points are compared on evenly spaced rows; a negative count means all. (clause)"""
        # C^2 + x*C = 2 holds at C = 1 for x = 1 (rows 0, 10 and 20, the ends included: decided) and at
        # C = -1 for x = -1 (the others). The fit itself uses all rows: from near 1 it rises to the bound 1.5,
        # from near -1 it ends at the root -1.0376 of the SSE's derivative, 14 C^3 - 15 C^2 - 21 C + 10.
        x = np.full((21, 1), -1.0)
        x[[0, 10, 20]] = 1.0
        settings = _ONE_START.replace(levenberg_marquardt={"screening_rows": rows})
        expr = _spec(["C_0", "^2", "+", "X_0", "*", "C_0"], prior=UniformSampling(-1.5, 1.5), bounds=(-1.5, 1.5))
        pe = LevenbergMarquardt(x, np.full(21, 2.0), SymbolLibrary.default_symbols(1), seed=0, settings=settings)
        np.testing.assert_allclose(pe.estimate_parameters(expr)[1], [c], atol=1e-3)

    def test_value_start_not_screened(self):
        """The first start begins at the spec's value, further starts are screened. (clause)"""
        # From C = 9 the fit ends in a local minimum; screening finds C = 3.
        lib = SymbolLibrary.default_symbols(1)
        expr = _spec(self.SIN, value=9.0, bounds=(0.0, 10.0), prior=UniformSampling(0.0, 10.0))
        pe = _KeptLM(_X_SIN, _y_SIN, lib, seed=0, settings=_ONE_START)
        one = pe.estimate_parameters(expr)
        # Several seeds: an unscreened second start can be near 3 by luck.
        twos = [LevenbergMarquardt(_X_SIN, _y_SIN, lib, seed=s).estimate_parameters_with_info(expr) for s in range(5)]
        assert pe.points[0][0] == 9.0
        assert one[0] > 0.1 and abs(one[1][0] - 9.0) < 2.0
        assert max(two[0] for two in twos) < 1e-6
        assert [two[2]["best_start"] for two in twos] == [1] * 5

    @pytest.mark.parametrize("value", [None, 9.0], ids=["drawn", "value"])
    def test_lm_first_start_is_single_start_fit(self, value):
        """The first of 3 starts gives exactly the single-start fit. (clause)"""
        # One step only, so that the result still depends on where the start began.
        kept = []
        for num_starts in (1, 3):
            settings = Settings(estimation={"num_starts": num_starts}, levenberg_marquardt={"max_steps": 1})
            pe = _KeptLM(_X_SIN, _y_SIN, SymbolLibrary.default_symbols(1), seed=0, settings=settings)
            pe.estimate_parameters(_spec(self.SIN, value=value, bounds=(0.0, 10.0)))
            kept.append(pe.results)
        (one,), three = kept
        assert len(three) == 3
        np.testing.assert_array_equal(three[0].parameters, one.parameters)
        assert three[0].loss == one.loss

    @pytest.mark.parametrize(
        "section, value, converged",
        [({}, 2.5, True), ({"max_steps": 1}, 2.5, False), ({"screening_points": 50}, None, True)],
        ids=["converged", "max_steps-1", "screened"],
    )
    def test_lm_info_reports_run(self, section, value, converged):
        """converged, evaluations, iterations, and message when not converged. (clause)"""
        settings = _ONE_START.replace(levenberg_marquardt=section)
        pe = _KeptLM(_X_SIN, _y_SIN, SymbolLibrary.default_symbols(1), seed=0, settings=settings)
        info = pe.estimate_parameters_with_info(_spec(self.SIN, value=value))[2]
        assert info["converged"] is converged
        assert info["evaluations"] == len(pe.points) < 50  # the 50 screened points are not counted
        assert (info["iterations"] == 1) is not converged
        assert bool(info.get("message")) is not converged

    @pytest.mark.parametrize(
        "tolerances, value, half_width, stops",
        [
            ({"ftol": 0.5, "xtol": 1e-14}, 1.0, 15.0, True),
            ({"ftol": 0.1, "xtol": 1e-14}, 1.0, 15.0, False),
            ({"ftol": 1e-14, "xtol": 0.2}, 10.0, 1.0, True),
            ({"ftol": 1e-14, "xtol": 0.05}, 10.0, 1.0, False),
        ],
        ids=["ftol-above", "ftol-below", "xtol-above", "xtol-below"],
    )
    def test_tolerances_stop_fit(self, tolerances, value, half_width, stops):
        """A first step within ftol or xtol ends the fit, a larger one does not. (clause)"""
        # A constant fitted to [11 - d, 11 + d]: the first step goes to the optimum, 11. ftol: from 1 with
        # d = 15 the SSE drops from 2 (10^2 + 15^2) = 650 to 450, by 31 %. xtol: from 10 to 11 is 9-10 %.
        y = np.array([11.0 - half_width, 11.0 + half_width])
        settings = _ONE_START.replace(levenberg_marquardt=tolerances)
        pe = LevenbergMarquardt(np.zeros((2, 1)), y, SymbolLibrary.default_symbols(1), seed=0, settings=settings)
        _, params, info = pe.estimate_parameters_with_info(_spec(["C_0"], value=value, bounds=(-100.0, 100.0)))
        assert (info["iterations"] == 1) is stops
        # Regression: a last step within xtol was not taken. The damping of 1e-3 shortens the first step.
        np.testing.assert_allclose(params, [11.0], atol=0.011)

    @pytest.mark.parametrize("cls", [LevenbergMarquardt, ThoroughLevenbergMarquardt])
    @pytest.mark.parametrize(
        "derivative",
        [None, "d{0} / 0"],
        ids=["no-rule", "non-finite-rule"],
    )
    def test_fits_with_and_without_one_pass(self, cls, derivative):
        """Fits without a warning if derivatives are missing or nan. (clause)"""
        library = _library_with_f(derivative)
        settings = Settings(estimation={"num_starts": 2})
        expr = Expression("C_0 * f ( C_1 * X_0 )".split(), library, [Constant(label="C_1", value=2.5)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pe = cls(_X_SIN, 2.0 * _y_SIN, library, seed=0, settings=settings)
            _, params = pe.estimate_parameters(expr)
        np.testing.assert_allclose(params, [2.0, 3.0], rtol=1e-6)

    @pytest.mark.parametrize(
        "first_x, backend, evaluations",
        [(0.5, "stack", 2), (0.0, "stack", 3), (0.5, "codegen", 4)],
        ids=["one-pass", "one-constant-non-finite", "codegen"],
    )
    def test_evaluations_count_finite_differences(self, first_x, backend, evaluations):
        """A finite difference counts one evaluation per constant that needs it. (clause)"""
        # Decided: one extra evaluation per constant and Jacobian.
        # The start and one step are 2 evaluations. At X_0 = 0 the derivative by C_1, X_0 / (2 sqrt(C_1 * X_0)), is
        # 0 / 0, that by C_0 is finite: one more. codegen gives no derivatives: one more for each of the two.
        X = np.array([[first_x], [1.0], [2.0], [3.0]])
        y = 2.0 * X[:, 0] + np.sqrt(3.0 * X[:, 0])
        constants = [Constant("C_0", value=1.0), Constant("C_1", value=1.0)]
        expr = Expression("C_0 * X_0 + sqrt ( C_1 * X_0 )".split(), free_constants=constants)
        settings = Settings(
            estimation={"num_starts": 1}, levenberg_marquardt={"max_steps": 1}, evaluator={"backend": backend}
        )
        pe = _KeptLM(X, y, SymbolLibrary.default_symbols(1), seed=0, settings=settings)
        info = pe.estimate_parameters_with_info(expr)[2]
        assert info["iterations"] == 1
        assert info["evaluations"] == len(pe.points) == evaluations

    @pytest.mark.parametrize("max_steps", [1, 3])
    def test_rejected_step_counts_towards_max_steps(self, max_steps):
        """max_steps counts the steps tried, also rejected ones. (clause)"""
        # A step to an undefined point is not taken.
        # sqrt(C) fitted to 0 from C = 4: the first step is r / r' = 2 / (1/4) = 8, to C = -4 (undefined). Each
        # rejection raises the damping d (1e-3, 1e-2, 0.1) and gives 8 / (1 + d): still below 0 three times.
        settings = _ONE_START.replace(levenberg_marquardt={"max_steps": max_steps})
        pe = LevenbergMarquardt(np.zeros((4, 1)), np.zeros(4), SymbolLibrary.default_symbols(1), settings=settings)
        expr = _spec(["sqrt", "(", "C_0", ")"], value=4.0, bounds=(-10.0, 10.0))
        error, params, info = pe.estimate_parameters_with_info(expr)
        assert (error, params.tolist()) == (2.0, [4.0])
        assert info["converged"] is False and info["iterations"] == 1
        assert info["evaluations"] == 1 + max_steps  # the start and the steps; the derivatives need none

    @pytest.mark.parametrize(
        "cls, num_starts, prior",
        [(_KeptLM, 2, None), (_KeptLM, 2, _WideDraw()), (_KeptThorough, 3, None)],
        ids=["ppf", "no-ppf", "thorough"],
    )
    def test_lm_fit_depends_only_on_seed(self, cls, num_starts, prior):
        """The same seed gives the same fit, whatever was fitted before. (implied)"""
        expr = _spec(self.SIN, prior=prior)

        def estimator(seed):
            # One step, so that the result still depends on the best of the drawn points.
            section = {"screening_points": 10, "max_steps": 1}
            settings = Settings(estimation={"num_starts": num_starts}, levenberg_marquardt=section)
            return cls(_X_SIN, _y_SIN, SymbolLibrary.default_symbols(1), seed=seed, settings=settings)

        def fitted(pe):
            error, params = pe.estimate_parameters(expr)
            return error, params.tolist(), [point.tolist() for point in pe.points]

        # Several seeds: with one, unseeded screening could go unnoticed because the drawn start is the best point.
        fresh = [fitted(estimator(seed)) for seed in range(5)]
        used = [estimator(seed) for seed in range(5)]
        for pe in used:
            pe.estimate_parameters(["C", "+", "X_0"])
        assert [fitted(pe) for pe in used] == fresh
        assert [fitted(pe) for pe in used] == fresh
        assert len({points[0][0] for _, _, points in fresh}) == 5

    def test_same_steps_with_and_without_one_pass(self):
        """Exact and numeric derivatives lead to the same constants. (implied)"""
        # Two steps per fit, so that the ends still depend on every Jacobian. The outlier makes the loss that drawn
        # starts of "thorough" are fitted with first differ from the squares. Forward differences err by about 1e-8.
        y = 2.0 * _y_SIN
        y[10] = 20.0
        ends = []
        for derivative, backend in (
            ("d{0} * cos ( {0} )", "stack"),
            (None, "stack"),
            ("d{0} * cos ( {0} )", "codegen"),
        ):
            library = _library_with_f(derivative)
            settings = Settings(
                estimation={"num_starts": 4}, levenberg_marquardt={"max_steps": 2}, evaluator={"backend": backend}
            )
            pe = _KeptThorough(_X_SIN, y, library, seed=0, settings=settings)
            pe.estimate_parameters(Expression("C_0 * f ( C_1 * X_0 )".split(), library))
            ends.append([r.parameters for r in pe.results])
        one_pass, no_rule, codegen = ends
        assert len(one_pass) == 4
        np.testing.assert_allclose(no_rule, one_pass, rtol=1e-6)
        np.testing.assert_allclose(codegen, one_pass, rtol=1e-6)

    @pytest.mark.parametrize("unit", [1.0, 1e-3], ids=["unit-1", "small-data"])
    @pytest.mark.parametrize(
        "bounds, slope, intercept", [((0, 1), 1.0, 7.0), ((3, 4), 3.0, -1.0)], ids=["upper", "lower"]
    )
    def test_other_constants_fitted_with_one_at_its_bound(self, bounds, slope, intercept, unit):
        """A constant held at its bound does not stop the others. (implied)"""
        # y = 2*X_0 + 3: with the slope held at a bound, the best intercept is mean(y - slope*X_0), mean(X_0) = 4.
        # The unit of the data scales the intercept, not the slope.
        expr = Expression(["C_0", "*", "X_0", "+", "C_1"], free_constants=[Constant("C_0", bounds=bounds)])
        default = uniform_default((-10, 10))
        pe = LevenbergMarquardt(unit * _X, unit * (_y_linear + 3.0), seed=0, default_constant=default)
        np.testing.assert_allclose(pe.estimate_parameters(expr)[1], [slope, unit * intercept], atol=1e-6 * unit)

    @pytest.mark.parametrize(
        "X, y, expr",
        [
            (
                _X[:, :1],
                _y_linear,
                Expression(
                    ["C_0", "*", "C_1", "*", "X_0"],
                    free_constants=[Constant("C_0", value=1.0), Constant("C_1", value=-1.5)],
                ),
            ),
            # sqrt(X_0 - C_0) at C_0 = 0.5 = min(X_0) is undefined for any larger C_0; the fit is at C_0 = -1.
            (_X_SQRT, np.sqrt(_X_SQRT[:, 0] + 1.0), _spec(["sqrt", "(", "X_0", "-", "C_0", ")"], value=0.5)),
            # sqrt(-C_1^2) is only defined at C_1 = 0: C_1 stays there and C_0 is fitted.
            (
                _X[:, :1],
                3.0 * _X[:, 0],
                Expression(
                    "C_0 * X_0 + sqrt ( u- ( C_1 ^2 ) )".split(),
                    free_constants=[Constant("C_0", value=1.0), Constant("C_1", value=0.0)],
                ),
            ),
        ],
        ids=["wrong-sign", "undefined-side", "undefined-sides"],
    )
    def test_fits_from_a_hard_start(self, X, y, expr):
        """Fits from a wrong-sign product or an undefined start. (detail)"""
        # Decided: both are intended. A product must not end at its saddle point at zero.
        pe = LevenbergMarquardt(X, y, SymbolLibrary.default_symbols(1), seed=0, settings=_ONE_START)
        assert pe.estimate_parameters(expr)[0] == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("backend", ["stack", "codegen"], ids=["one-pass", "finite-differences"])
    @pytest.mark.parametrize(
        "unit, dtype, c, tolerance, spec",
        [
            (1.0, float, 6.67e-11, 1e-16, {"bounds": (0.0, 1e-10), "prior": UniformSampling(0.0, 1e-10)}),
            # The first step, 4e-9, is within xtol, so it is the last; its damping leaves 0.1 % of it.
            (1.0, float, 1.0 + 4e-9, 5e-12, {"bounds": (1.0, 1.0 + 1e-8), "prior": _Const(1.0)}),
            (1e20, float, 3.7e-20, 1e-25, {"bounds": (-np.inf, np.inf), "prior": UniformSampling(0.0, 1e-19)}),
            (1e20, np.float32, 3.0, 1e-6, {"bounds": (0.0, 5.0), "prior": UniformSampling(0.0, 5.0)}),
        ],
        ids=["narrow-bounds", "narrow-bounds-no-ppf", "tiny-constant", "float32-targets"],
    )
    def test_lm_fits_whatever_the_scale(self, unit, dtype, c, tolerance, spec, backend):
        """Tiny constants, narrow bounds and large float32 targets are fitted. (regression)"""
        # They were returned as drawn, with converged=True: no usable finite difference, a step below xtol**2,
        # and an "exact fit" threshold that overflowed.
        X = unit * _X[:, :1]
        y = (c * X[:, 0]).astype(dtype)
        settings = Settings(evaluator={"backend": backend})
        pe = LevenbergMarquardt(X, y, SymbolLibrary.default_symbols(1), seed=0, settings=settings)
        _, params = pe.estimate_parameters(_spec(["C_0", "*", "X_0"], **spec))
        assert abs(params[0] - c) < tolerance

    def test_screened_point_undefined_on_other_rows_skipped(self):
        """A start does not begin where the expression is undefined on an unscreened row. (regression)"""
        # sqrt(C - X_0): row 0 alone prefers C = 0.09, which is undefined on row 1 (C < 1).
        settings = _ONE_START.replace(levenberg_marquardt={"screening_rows": 1})
        lib = SymbolLibrary.default_symbols(1)
        pe = LevenbergMarquardt(np.array([[0.0], [1.0]]), np.array([0.3, 1.0]), lib, seed=0, settings=settings)
        expr = _spec(_SQRT_EXPR, prior=UniformSampling(0.0, 4.0), bounds=(0.0, 4.0))
        error, params = pe.estimate_parameters(expr)
        assert np.isfinite(error) and params[0] >= 1.0

    def test_no_rows_fails(self):
        """Data without rows: the fit fails without raising. (regression)"""
        pe = LevenbergMarquardt(np.empty((0, 1)), np.empty(0), SymbolLibrary.default_symbols(1), seed=0)
        error, _, info = pe.estimate_parameters_with_info(["C", "*", "X_0"])
        assert np.isnan(error) and info["converged"] is False

    @pytest.mark.parametrize(
        "cls, num_starts, expected",
        [
            (LevenbergMarquardt, 2, {"evaluations": 2, "iterations": 0}),  # each start is evaluated once
            (ThoroughLevenbergMarquardt, 4, {"starts": 4, "exact": False}),  # there is no best result to start near
        ],
        ids=["lm", "thorough"],
    )
    def test_undefined_everywhere_fails(self, cls, num_starts, expected):
        """No finite point: the fit fails without raising. (detail)"""
        pe = cls(_X, _y_linear, seed=0, settings=Settings(estimation={"num_starts": num_starts}))
        error, params, info = pe.estimate_parameters_with_info(_LOG_UNDEFINED)
        assert not np.isfinite(error) and params.shape == (1,)
        assert info["converged"] is False and info["message"]
        assert {key: info[key] for key in expected} == expected

    def test_lm_unusable_rule_raises(self):
        """A fit with an unusable rule raises: no silent fallback. (detail)"""
        # Decided: finite differences replace a missing rule, not a wrong one.
        library = _library_with_f("{0} +")
        pe = LevenbergMarquardt(_X_SIN, _y_SIN, library, seed=0, settings=_ONE_START)
        with pytest.raises(ValueError, match="'f'"):
            pe.estimate_parameters(Expression("f ( C_0 * X_0 )".split(), library))


# C*X_0 on 2*X_0 + r with r orthogonal to X_0 = (1, 3, 5, 7): the lowest RMSE is that of r. In units of 1e6, so
# that an absolute threshold fails.
_X_EXACT = 1e6 * _X[:, :1]


def _exact_targets(factor):
    """Targets whose lowest RMSE is ``factor`` times 1e-9 standard deviations of them."""
    r = np.array([3.0, -1.0, 0.0, 0.0])
    # std(y) = 2 std(X_0) = 2 sqrt(5) and RMS(r) = sqrt(10 / 4). Twice 1e-9 std(y) is below 1e-9 RMS(y), 2 sqrt(21).
    return 1e6 * (_y_linear + factor * 1e-9 * 2.0 * np.sqrt(5.0) / np.sqrt(2.5) * r)


class TestThoroughLevenbergMarquardt:
    """ThoroughLevenbergMarquardt adds outlier-proof starts and starts near the best result."""

    SIN = ["sin", "(", "C_0", "*", "X_0", ")"]  # _SIN_EXPR with a label, to take specs

    @pytest.mark.parametrize(
        "X, y, expr, num_starts, expected",
        [
            (_X_EXACT, _exact_targets(0.5), ["C", "*", "X_0"], 4, {"starts": 1, "exact": True, "best_start": 0}),
            (_X_EXACT, _exact_targets(2.0), ["C", "*", "X_0"], 4, {"starts": 4, "exact": False}),
            (
                _X_SIN,
                _y_SIN,
                _spec(SIN, value=9.0, bounds=(0.0, 10.0), prior=UniformSampling(2.0, 4.0)),
                9,
                {"starts": 2, "exact": True, "best_start": 1},
            ),
        ],
        ids=["below", "above", "second-start"],
    )
    def test_thorough_stops_at_exact_fit(self, X, y, expr, num_starts, expected):
        """Stops once the RMSE is at most 1e-9 std of y, else runs all starts. (clause)"""
        # second-start: from C = 9 the fit ends in a local minimum. The best of 50 draws from [2, 4] is next to C = 3.
        settings = Settings(estimation={"num_starts": num_starts})
        pe = ThoroughLevenbergMarquardt(X, y, SymbolLibrary.default_symbols(1), seed=0, settings=settings)
        info = pe.estimate_parameters_with_info(expr)[2]
        assert {key: info[key] for key in expected} == expected

    @pytest.mark.parametrize("value", [None, 9.0], ids=["drawn", "value"])
    def test_thorough_first_start_is_that_of_lm(self, value):
        """The first start computes the points of LevenbergMarquardt's. (clause)"""
        # The begin depends on screening_points: several seeds, as the best of 50 points can be among the first 3.
        section = {"max_steps": 2, "screening_points": 3}
        expr = _spec(self.SIN, value=value, bounds=(0.0, 10.0), prior=UniformSampling(0.0, 10.0))
        for seed in range(5):
            lm, thorough = (
                cls(
                    _X_SIN,
                    _y_SIN,
                    SymbolLibrary.default_symbols(1),
                    seed=seed,
                    settings=Settings(estimation={"num_starts": num_starts}, levenberg_marquardt=section),
                )
                for cls, num_starts in ((_KeptLM, 1), (_KeptThorough, 3))
            )
            lm.estimate_parameters(expr)
            thorough.estimate_parameters(expr)
            assert len(lm.points) >= 2  # the begin and a step
            np.testing.assert_array_equal(thorough.points[: len(lm.points)], lm.points)

    @pytest.mark.parametrize("unit", [1.0, 1e-6])
    def test_drawn_start_resists_outliers_then_fits_squares(self, unit):
        """A drawn start first ignores huge errors, then fits the squares. (clause)"""
        # From C = 50 the squared error of [0, 0, 0, 0, 0, 1000] only falls upwards, to the mean 1000 / 6, while a
        # loss that the 1000 cannot dominate is pulled down by the five zeros. SSE at the mean: 833333, so the last
        # step d, with 6 d^2 <= ftol * SSE, is below 12, of which the damping leaves 0.1 %. The same in any unit.
        pe = _KeptThorough(
            np.zeros((6, 1)),
            unit * np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1000.0]),
            SymbolLibrary.default_symbols(1),
            seed=0,
            settings=Settings(estimation={"num_starts": 2}),
        )
        pe.estimate_parameters(_spec(["C_0"], prior=_Const(50.0 * unit), bounds=(-1e4, 1e4)))
        plain, resistant = (points / unit for points in pe.points_per_start())
        assert plain[0] == resistant[0] == pytest.approx(50.0)
        assert plain.min() > 49.9
        # The minimum of sum(log(1 + (r / s)^2)), s = std(y) = 373: found with scipy's minimize_scalar.
        assert np.abs(resistant - 24.97).min() < 0.1
        np.testing.assert_allclose([r.parameters[0] / unit for r in pe.results], 1000.0 / 6.0, atol=0.1)

    def test_further_starts_alternate_between_prior_and_best(self):
        """After the first, starts alternate: from the prior, near the best. (clause)"""
        # The best fit is C = 3, where start 1 begins; fits from the prior's range [8, 9] end in local minima there.
        y = _y_SIN + np.random.default_rng(0).normal(0.0, 0.1, len(_y_SIN))
        settings = Settings(estimation={"num_starts": 5})
        pe = _KeptThorough(_X_SIN, y, SymbolLibrary.default_symbols(1), seed=0, settings=settings)
        expr = _spec(self.SIN, value=3.0, prior=UniformSampling(8.0, 9.0), bounds=(0.0, 10.0))
        info = pe.estimate_parameters_with_info(expr)[2]
        ends = np.array([r.parameters[0] for r in pe.results])
        np.testing.assert_allclose(ends[[0, 2, 4]], 3.0, atol=0.5)
        assert min(ends[[1, 3]]) > 7.0
        assert set(info) == {"converged", "evaluations", "iterations", "starts", "exact", "best_start"}
        assert (info["starts"], info["exact"], info["evaluations"]) == (5, False, len(pe.points))

    def test_best_result_refined_whatever_the_tolerances(self):
        """The best result is refined even if ftol and xtol are loose. (clause)"""
        # The mean is 2.5 (SSE 75). From -1.5 the first step lowers the SSE from 75 + 4 * 4^2 = 139 by 46 %, within
        # ftol, so it is the default estimator's last; its damping leaves 0.1 % of the distance of 4.
        settings = _ONE_START.replace(levenberg_marquardt={"ftol": 0.5, "xtol": 0.5})
        lm, thorough = (
            cls(_X_STEP, _y_STEP, SymbolLibrary.default_symbols(1), seed=0, settings=settings).estimate_parameters(
                _spec(["C_0"], value=-1.5)
            )[1][0]
            for cls in (LevenbergMarquardt, ThoroughLevenbergMarquardt)
        )
        assert abs(lm - 2.5) > 1e-3
        assert abs(thorough - 2.5) < 1e-6

    @pytest.mark.parametrize("backend", ["stack", "codegen"], ids=["one-pass", "finite-differences"])
    @pytest.mark.parametrize(
        "slope, bound, rmse", [(2.0, 1.0, _SQRT21), (-2.0, 0.0, 2.0 * _SQRT21)], ids=["upper", "lower"]
    )
    def test_thorough_starts_stay_within_bounds(self, slope, bound, rmse, backend):
        """Every point is in the bounds, also near the best and for differences. (implied)"""
        # C*X_0 on slope*X_0 with C in [0, 1]: the best fit is on a bound, so half the points around it are outside.
        settings = Settings(estimation={"num_starts": 5}, evaluator={"backend": backend})
        pe = _KeptThorough(_X, slope * _X[:, 0], seed=0, settings=settings)
        error, params = pe.estimate_parameters(_BOUNDED_01)
        assert len(pe.results) == 5
        assert all(0.0 <= c[0] <= 1.0 for c in [*pe.points, *(r.parameters for r in pe.results)])
        assert params[0] == pytest.approx(bound) and error == pytest.approx(rmse)

    def test_start_near_best_is_screened(self):
        """A start near the best begins at the best of screening_points. (detail)"""
        # The error of a constant grows with its distance from the mean, 2.5. The closest of 50 points around it is
        # about 25 times (uniform) or more closer than a single one, on average.
        distances = {}
        for points in (1, 50):
            settings = Settings(estimation={"num_starts": 3}, levenberg_marquardt={"screening_points": points})
            fits = [
                _KeptThorough(_X_STEP, _y_STEP, SymbolLibrary.default_symbols(1), seed=seed, settings=settings)
                for seed in range(10)
            ]
            for pe in fits:
                pe.estimate_parameters(["C"])
            distances[points] = np.mean([abs(pe.points_per_start()[2][0] - 2.5) for pe in fits])
        assert 0.0 < 5.0 * distances[50] < distances[1]


class TestEstimatorClass:
    @pytest.mark.parametrize(
        "spec, cls",
        [
            ("levenberg_marquardt", LevenbergMarquardt),
            ("thorough", ThoroughLevenbergMarquardt),
            ("minimize", ScipyMinimize),
            ("least_squares", ScipyLeastSquares),
            ("SRToolkit.evaluation.parameter_estimator.ScipyLeastSquares", ScipyLeastSquares),
        ],
        ids=["levenberg_marquardt", "thorough", "minimize", "least_squares", "import-path"],
    )
    def test_spec_resolves_to_class(self, spec, cls):
        """An alias or a module.ClassName path gives the class, whose name is the alias. (clause)"""
        assert estimator_class(spec) is cls
        assert estimator_class(cls.name) is cls

    @pytest.mark.parametrize(
        "spec, exc, match",
        [
            ("minimise", ValueError, "minimise"),
            ("", ValueError, "estimator"),
            (5, TypeError, "str"),
            ("numpy.ndarray", TypeError, "ParameterEstimator"),
            ("no_such_module_xyz.Foo", ImportError, "no_such_module_xyz"),
            ("SRToolkit.evaluation.parameter_estimator.Missing", ImportError, "Missing"),
            ("Minimize", ValueError, "Minimize"),
        ],
        ids=["unknown-alias", "empty", "not-str", "not-estimator", "missing-module", "missing-attribute", "alias-case"],
    )
    def test_invalid_spec_raises(self, spec, exc, match):
        """Unknown or wrong-case alias, non-string, non-estimator or bad path raise. (clause)"""
        # A module without the attribute raises ImportError, like ``from m import X``. (detail)
        with pytest.raises(exc, match=match):
            estimator_class(spec)
