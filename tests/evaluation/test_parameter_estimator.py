import os
import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pytest

from SRToolkit.dataset.sampling import Sampler, UniformSampling
from SRToolkit.evaluation.parameter_estimator import ParameterEstimator
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary

_X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
_y_linear = 2.0 * _X[:, 0]  # y = 2*X_0

# y = sin(3x) fitted by sin(C*X_0): local minima at many C, so the starts end at different RMSEs.
_X_SIN = np.linspace(0.0, 3.0, 30)[:, None]
_y_SIN = np.sin(3.0 * _X_SIN[:, 0])
_SIN_EXPR = ["sin", "(", "C", "*", "X_0", ")"]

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


def _spec(tokens, **fields):
    """``tokens`` as an Expression with one spec for ``C_0``."""
    return Expression(tokens, free_constants=[Constant(label="C_0", **fields)])


class TestConstructor:
    def test_attributes_hold_passed_arguments(self):
        """Attributes hold the arguments as passed. (clause)"""
        lib, s, dc = SymbolLibrary.default_symbols(2), Settings(), uniform_default((0, 1))
        pe = ParameterEstimator(_X, _y_linear, symbol_library=lib, seed=7, settings=s, default_constant=dc)
        assert pe.X is _X and pe.y is _y_linear and pe.seed == 7
        assert pe.settings is s and pe.default_constant is dc and pe.symbol_library is lib

    def test_none_arguments_use_defaults(self):
        """None gives the active library, default settings and spec. (clause)"""
        lib = SymbolLibrary.default_symbols(2)
        with lib:
            pe = ParameterEstimator(_X, _y_linear)
        assert pe.symbol_library is lib
        assert pe.settings == Settings()
        assert pe.default_constant == uniform_default((-5, 5))

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"settings": {"minimize": {}}}, "settings must be a Settings, got dict"),
            ({"default_constant": {"bounds": (0, 1)}}, "default_constant must be a Constant, got dict"),
        ],
        ids=["settings-dict", "default-constant-dict"],
    )
    def test_wrong_type_raises(self, kwargs, match):
        """A non-Settings settings or non-Constant default raises. (clause)"""
        with pytest.raises(TypeError, match=match):
            ParameterEstimator(_X, _y_linear, **kwargs)

    @pytest.mark.parametrize(
        "seed",
        [3.7, True],
        ids=["float", "bool"],
    )
    def test_non_int_seed_raises(self, seed):
        """A seed that is not an int or None raises naming seed. (clause)"""
        with pytest.raises(TypeError, match="seed"):
            ParameterEstimator(_X, _y_linear, seed=seed)

    @pytest.mark.parametrize(
        "y",
        [_y_linear.reshape(-1, 1), _y_linear[:3]],
        ids=["2-D", "wrong-length"],
    )
    def test_invalid_y_raises(self, y):
        """y not 1-D or not one value per row of X raises at once. (clause)"""
        with pytest.raises(ValueError, match="y"):
            ParameterEstimator(_X, y)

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
            ParameterEstimator(_X, _y_linear, default_constant=default)


class TestEstimateParameters:
    @pytest.mark.parametrize("backend", ["stack", "codegen", "stack_py"])
    def test_recovers_coefficient(self, backend):
        """C*X_0 fitted to 2*X_0 gives C = 2 on every backend. (clause)"""
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(evaluator={"backend": backend}))
        rmse, params = pe.estimate_parameters(["C", "*", "X_0"])
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [2.0], atol=1e-5)

    def test_parameters_follow_parameter_labels(self):
        """Parameters come in the order of parameter_labels. (clause)"""
        expr = Expression(["C_1", "*", "X_0", "+", "C_0"], SymbolLibrary.default_symbols(2))
        pe = ParameterEstimator(_X, 2.0 * _X[:, 0] + 3.0, SymbolLibrary.default_symbols(2), seed=0)
        _, params = pe.estimate_parameters(expr)
        assert dict(zip(expr.parameter_labels, params)) == pytest.approx({"C_1": 2.0, "C_0": 3.0}, abs=1e-4)

    def test_repeated_label_is_one_parameter(self):
        """A label used twice is fitted as one parameter. (clause)"""
        pe = ParameterEstimator(_X, 3.0 * (_X[:, 0] + _X[:, 1]), seed=0)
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
        result = ParameterEstimator(_X, y, seed=0).estimate_parameters(expr)
        assert result[0] == pytest.approx(rmse)
        np.testing.assert_array_equal(result[1], params)
        assert minimize_calls == []

    def test_fixed_kept_free_fitted(self):
        """A fixed parameter keeps its value; the free one is fitted. (clause)"""
        expr = Expression(
            ["C_0", "*", "X_0", "+", "C_1"], free_constants=[Constant(label="C_1", value=1.0, fixed=True)]
        )
        rmse, params = ParameterEstimator(_X, 2.0 * _X[:, 0] + 1.0, seed=0).estimate_parameters(expr)
        assert rmse < 1e-6
        assert params[1] == 1.0
        assert params[0] == pytest.approx(2.0, abs=1e-5)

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
        pe = ParameterEstimator(_X, coefficient * _X[:, 0], seed=0, settings=settings)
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
        pe = ParameterEstimator(_X, 10.0 * _X[:, 0], seed=0, default_constant=default)
        result = pe.estimate_parameters(["C", "*", "X_0"])
        assert result[0] == pytest.approx(rmse, rel=1e-6)
        np.testing.assert_allclose(result[1], [c], rtol=1e-6)

    def test_first_start_at_spec_value(self, fit_starts):
        """A spec's value is the starting point. (clause)"""
        ParameterEstimator(_X, _y_linear, seed=0).estimate_parameters(_spec(["C_0", "*", "X_0"], value=0.7))
        np.testing.assert_array_equal(fit_starts[0], [0.7])

    @pytest.mark.parametrize("draw, start", [(10.0, 1.0), (-3.0, 0.0)], ids=["above", "below"])
    def test_draw_outside_bounds_clipped(self, fit_starts, draw, start):
        """A draw outside the bounds is clipped to the nearest bound. (clause)"""
        expr = _spec(["C_0", "*", "X_0"], prior=_Const(draw), bounds=(0.0, 1.0))
        ParameterEstimator(_X, _y_linear, seed=0).estimate_parameters(expr)
        np.testing.assert_array_equal(fit_starts[0], [start])

    def test_rmse_is_lowest_finite_evaluation(self, minimize_calls):
        """rmse is the lowest RMSE evaluated, with its parameters. (clause)"""
        settings = Settings(estimation={"num_starts": 3}, minimize={"max_iter": 2})
        rmse, params = ParameterEstimator(_X, _y_linear, seed=1, settings=settings).estimate_parameters(
            ["C", "*", "X_0"]
        )
        values = np.concatenate([c["values"] for c in minimize_calls])
        assert rmse == values[np.isfinite(values)].min()
        assert rmse == pytest.approx(np.sqrt(np.mean((params[0] * _X[:, 0] - _y_linear) ** 2)))

    def test_undefined_everywhere_returns_first_start(self, minimize_calls):
        """Undefined on X: rmse non-finite, first start's final point. (clause)"""
        settings = Settings(estimation={"num_starts": 3})
        rmse, params = ParameterEstimator(_X, _y_linear, seed=0, settings=settings).estimate_parameters(_LOG_UNDEFINED)
        assert not np.isfinite(rmse)
        np.testing.assert_array_equal(params, minimize_calls[0]["result"].x)

    def test_limits_not_applied(self):
        """max_constants is not applied by the estimator. (clause)"""
        pe = ParameterEstimator(_X, 2.0 * _X[:, 0] + 3.0, seed=0, settings=Settings(evaluator={"max_constants": 1}))
        rmse, params = pe.estimate_parameters(["C", "*", "X_0", "+", "C"])
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [2.0, 3.0], atol=1e-4)

    def test_expression_read_in_estimator_library(self):
        """An Expression is evaluated in the estimator's library. (clause)"""
        own, estimators = SymbolLibrary(["*"], num_variables=1), SymbolLibrary(["*"], num_variables=1)
        own.add_symbol("u", "fn", 1000, "np.sin({})")
        estimators.add_symbol("u", "fn", 1000, "np.cos({})")
        expr = Expression(["C", "*", "u", "(", "X_0", ")"], own)
        X = _X[:, :1]
        rmse, params = ParameterEstimator(X, 2.0 * np.cos(X[:, 0]), estimators, seed=0).estimate_parameters(expr)
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [2.0], atol=1e-5)

    @pytest.mark.parametrize(
        "make_expr",
        [lambda: ["C_1", "*", "X_0", "+", "C_0"], lambda: Expression(["C_1", "*", "X_0", "+", "C_0"])],
        ids=["token-list", "expression"],
    )
    def test_parameters_follow_estimator_library(self, make_expr):
        """A token that is a literal in the library is not a parameter. (clause)"""
        lib = SymbolLibrary.default_symbols(2)
        lib.add_symbol("C_1", "lit", 5, "2.0")
        rmse, params = ParameterEstimator(_X, 2.0 * _X[:, 0] + 3.0, lib, seed=0).estimate_parameters(make_expr())
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [3.0], atol=1e-5)

    def test_inputs_not_mutated(self):
        """A fit leaves X, y, the token list and the specs unchanged. (implied)"""
        X, y = _X.copy(), _y_linear.copy()
        tokens = ["C", "*", "X_0", "+", "C_0"]
        spec = Constant(label="C_0", bounds=(0.0, 1.0))
        expr = Expression(list(tokens), free_constants=[spec])
        pe = ParameterEstimator(X, y, seed=0)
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
        pe = ParameterEstimator(_X, _y_linear, seed=0)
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
        ParameterEstimator(_X, _y_linear, seed=0, default_constant=default).estimate_parameters(expr)
        np.testing.assert_array_equal(fit_starts[0], [start])

    def test_rmse_kept_when_optimizer_ends_undefined(self, minimize_calls):
        """rmse is the lowest finite value even if the run ends undefined. (clause)"""
        pe = ParameterEstimator(
            _X_SQRT,
            _y_SQRT,
            symbol_library=SymbolLibrary.default_symbols(1),
            default_constant=uniform_default((-2, 10)),
        )
        rmse, params = pe.estimate_parameters(_spec(_SQRT_EXPR, value=4.0))
        values = np.array(minimize_calls[0]["values"])
        assert not np.isfinite(minimize_calls[0]["result"].fun)
        assert rmse == values[np.isfinite(values)].min()
        assert rmse == pytest.approx(np.sqrt(np.mean((np.sqrt(params[0] - _X_SQRT[:, 0]) - _y_SQRT) ** 2)))

    def test_fit_emits_no_runtime_warning(self):
        """A fit with an infinite RMSE emits no RuntimeWarning. (implied)"""
        X = np.column_stack([_X[:, 0], _X[:, 0]])  # log(X_0 - X_1) = log(0) = -inf on every row
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ParameterEstimator(X, _y_linear, seed=0).estimate_parameters(_LOG_UNDEFINED)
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
        a = ParameterEstimator(_X, _y_linear, seed=3).estimate_parameters(expr)
        b = ParameterEstimator(_X, _y_linear, seed=3).estimate_parameters(expr)
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])

    def test_fit_independent_of_earlier_fits(self, fit_starts):
        """A fit's start does not depend on earlier fits. (clause)"""
        ParameterEstimator(_X, _y_linear, seed=4).estimate_parameters(["C", "*", "X_0"])
        pe = ParameterEstimator(_X, _y_linear, seed=4)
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
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(
            Expression(_SEED_BASE, free_constants=[Constant(label="C_1", value=1.0)])
        )
        ParameterEstimator(_X, _y_linear, seed=seed).estimate_parameters(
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
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(first)
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(second)
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])

    def test_no_seed_gives_fresh_starts(self, fit_starts):
        """With seed=None each fit draws a fresh start. (clause)"""
        pe = ParameterEstimator(_X, _y_linear)
        pe.estimate_parameters(["C", "*", "X_0"])
        pe.estimate_parameters(["C", "*", "X_0"])
        assert fit_starts[0][0] != fit_starts[1][0]

    @pytest.mark.slow
    def test_starts_reproducible_across_processes(self):
        """Starts are equal across processes with different hashing. (clause)"""
        code = (
            "from unittest.mock import patch\n"
            "import numpy as np\n"
            "from scipy.optimize import minimize\n"
            "from SRToolkit.dataset.sampling import LogUniformSampling\n"
            "from SRToolkit.evaluation.parameter_estimator import ParameterEstimator\n"
            "from SRToolkit.utils import Constant, Expression\n"
            "def show(fn, x0, **kw):\n"
            "    print(repr(x0.tolist()))\n"
            "    return minimize(fn, x0, **kw)\n"
            "X = np.array([[1.0, 2.0], [3.0, 4.0]])\n"
            "spec = Constant(label='C_0', prior=LogUniformSampling(0.1, 10.0))\n"
            "with patch('SRToolkit.evaluation.parameter_estimator.minimize', side_effect=show):\n"
            "    ParameterEstimator(X, X[:, 0], seed=1).estimate_parameters(\n"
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
    def test_first_start_is_single_start_fit(self, fit_starts):
        """num_starts=k starts where the single-start fit does. (clause)"""
        expr = ["C", "*", "X_0", "+", "C"]
        y = np.sin(_X[:, 0])
        rmse_1, _ = ParameterEstimator(_X, y, seed=5).estimate_parameters(expr)
        settings = Settings(estimation={"num_starts": 3})
        rmse_3, _ = ParameterEstimator(_X, y, seed=5, settings=settings).estimate_parameters(expr)
        assert len(fit_starts) == 4
        np.testing.assert_array_equal(fit_starts[1], fit_starts[0])
        assert rmse_3 <= rmse_1

    def test_further_starts_draw_from_prior(self, fit_starts):
        """Further starts ignore the spec value; fixed stays fixed. (clause)"""
        specs = [
            Constant(label="C_0", value=0.5, prior=UniformSampling(3.0, 4.0)),
            Constant(label="C_1", value=1.0, fixed=True),
        ]
        expr = Expression(["C_0", "*", "X_0", "+", "C_1"], free_constants=specs)
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(estimation={"num_starts": 3}))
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
        one = ParameterEstimator(X, y, lib, seed=0).estimate_parameters(expr)
        settings = Settings(estimation={"num_starts": 3})
        rmse, params = ParameterEstimator(X, y, lib, seed=0, settings=settings).estimate_parameters(expr)
        assert not np.isfinite(one[0])
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [10.0], atol=1e-5)


class TestEstimateParametersInfo:
    def test_matches_estimate_parameters(self):
        """rmse and parameters equal estimate_parameters'. (clause)"""
        settings = Settings(estimation={"num_starts": 2})
        a = ParameterEstimator(_X, _y_linear, seed=3, settings=settings).estimate_parameters_with_info(
            ["C", "*", "X_0", "+", "C"]
        )
        b = ParameterEstimator(_X, _y_linear, seed=3, settings=settings).estimate_parameters(
            ["C", "*", "X_0", "+", "C"]
        )
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])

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
        pe = ParameterEstimator(_DOC_X, _DOC_Y, seed=1, settings=Settings(**settings))
        info = pe.estimate_parameters_with_info(_DOC_EXPR)[2]
        assert set(info) == keys
        assert info["converged"] is converged

    def test_info_matches_optimizer_runs(self, minimize_calls):
        """info sums over starts and reports the best start's run. (clause)"""
        settings = Settings(estimation={"num_starts": 3}, minimize={"max_iter": 1})
        pe = ParameterEstimator(_X_SIN, _y_SIN, SymbolLibrary.default_symbols(1), seed=2, settings=settings)
        rmse, _, info = pe.estimate_parameters_with_info(_SIN_EXPR)
        best_per_start = [np.nanmin(np.where(np.isfinite(c["values"]), c["values"], np.nan)) for c in minimize_calls]
        best = minimize_calls[info["best_start"]]["result"]
        assert info["best_start"] == int(np.argmin(best_per_start)) == 1
        assert info["evaluations"] == sum(c["result"].nfev for c in minimize_calls)
        assert info["iterations"] == sum(c["result"].nit for c in minimize_calls)
        assert (info["converged"], info["message"]) == (False, best.message)
        assert best.success is False

    @pytest.mark.parametrize(
        "expr",
        [["X_0", "+", "X_1"], _spec(["C_0", "*", "X_0"], value=2.0, fixed=True)],
        ids=["no-constants", "all-fixed"],
    )
    def test_info_empty_without_free_parameters(self, expr):
        """info is empty when the optimizer did not run. (clause)"""
        assert ParameterEstimator(_X, _y_linear, seed=0).estimate_parameters_with_info(expr)[2] == {}

    def test_never_finite_best_start_is_first(self):
        """best_start is 0 when no evaluation was finite. (clause)"""
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(estimation={"num_starts": 3}))
        assert pe.estimate_parameters_with_info(_LOG_UNDEFINED)[2]["best_start"] == 0

    def test_cobyla_reports_zero_iterations(self):
        """iterations is 0 for COBYLA, which reports no nit. (detail)"""
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(minimize={"method": "COBYLA"}))
        assert pe.estimate_parameters_with_info(["C", "*", "X_0"])[2]["iterations"] == 0


class TestMinimizeSettings:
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
        ParameterEstimator(_X, _y_linear, seed=0, settings=settings).estimate_parameters(["C", "*", "X_0"])
        kwargs = minimize_calls[0]["kwargs"]
        assert (kwargs["method"], kwargs["tol"], kwargs["options"]) == (method, 1e-3, options)

    @pytest.mark.filterwarnings("error::scipy.optimize.OptimizeWarning", "error:Method .* cannot handle bounds")
    @pytest.mark.parametrize("method", _ALLOWED_METHODS)
    def test_every_method_fits(self, method):
        """Every allowed method fits C*X_0 without an optimizer warning. (implied)"""
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(minimize={"method": method}))
        rmse, _ = pe.estimate_parameters(["C", "*", "X_0"])
        assert rmse < 1e-3
