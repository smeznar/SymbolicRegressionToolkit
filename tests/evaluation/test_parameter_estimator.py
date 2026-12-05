import os
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from SRToolkit.dataset.sampling import LogUniformSampling, Sampler, UniformSampling
from SRToolkit.evaluation.parameter_estimator import ParameterEstimator
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_tree import ExpressionParseError, tokens_to_tree
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary

# ── Shared data ─────────────────────────────────────────────────────────────────
# Two-feature dataset; analytical solutions exist for the expressions used below.

_X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
_y_exact = _X[:, 0] + _X[:, 1]  # y = X_0 + X_1  (no-constant test)
_y_linear = 2.0 * _X[:, 0]  # y = 2*X_0      (one-constant test, C should → 2)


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


def _start_at(tokens, value, label="C_0"):
    """``tokens`` as an Expression whose constant ``label`` starts at ``value`` (a fixed first start)."""
    return Expression(tokens, free_constants=[Constant(label=label, value=value)])


# ── ParameterEstimator.__init__ ────────────────────────────────────────────────


class TestParameterEstimatorInit:
    def test_stores_X_y_seed(self):
        pe = ParameterEstimator(_X, _y_linear, seed=7)
        assert pe.X is _X
        assert pe.y is _y_linear
        assert pe.seed == 7

    def test_default_symbol_library_when_none(self):
        pe = ParameterEstimator(_X, _y_linear)
        assert pe.symbol_library is not None
        assert isinstance(pe.symbol_library, SymbolLibrary)

    def test_custom_symbol_library_stored(self):
        sl = SymbolLibrary.default_symbols(num_variables=2)
        pe = ParameterEstimator(_X, _y_linear, symbol_library=sl)
        assert pe.symbol_library is sl

    def test_defaults(self):
        pe = ParameterEstimator(_X, _y_linear)
        assert pe.settings == Settings()
        assert pe.default_constant.to_dict() == uniform_default((-5, 5)).to_dict()

    def test_settings_must_be_settings(self):
        with pytest.raises(TypeError, match="settings"):
            ParameterEstimator(_X, _y_linear, settings={"max_iter": 50})

    # Reason: clause (the default_constant setting must be a complete Constant template: TypeError for a
    # non-Constant, ValueError for a missing prior or bounds, a label, a value or fixed).
    @pytest.mark.parametrize(
        "default, exc, match",
        [
            ("x", TypeError, "default_constant.*got str"),
            (UniformSampling(0, 1), TypeError, "default_constant.*got UniformSampling"),
            (Constant(bounds=(0, 1)), ValueError, "default_constant"),
            (Constant(prior=UniformSampling(0, 1)), ValueError, "default_constant"),
            (Constant("C_0", prior=UniformSampling(0, 1), bounds=(0, 1)), ValueError, "default_constant"),
            (Constant(prior=UniformSampling(0, 1), bounds=(0, 1), value=0.5), ValueError, "default_constant"),
            (
                Constant(prior=UniformSampling(0, 1), bounds=(0, 1), value=0.5, fixed=True),
                ValueError,
                "default_constant",
            ),
        ],
        ids=["str", "prior-not-constant", "no-prior", "no-bounds", "label", "value", "fixed"],
    )
    def test_default_constant_setting_errors(self, default, exc, match):
        with pytest.raises(exc, match=match):
            ParameterEstimator(_X, _y_linear, default_constant=default)


# ── ParameterEstimator.estimate_parameters ─────────────────────────────────────


class TestEstimateParametersNoConstants:
    def test_returns_near_zero_rmse(self):
        pe = ParameterEstimator(_X, _y_exact)
        rmse, _ = pe.estimate_parameters(["X_0", "+", "X_1"])
        assert rmse < 1e-10

    def test_returns_empty_parameters_array(self):
        pe = ParameterEstimator(_X, _y_exact)
        _, params = pe.estimate_parameters(["X_0", "+", "X_1"])
        assert isinstance(params, np.ndarray)
        assert params.size == 0


class TestEstimateParametersWithConstants:
    def test_one_constant_recovers_coefficient(self):
        pe = ParameterEstimator(_X, _y_linear, seed=0)
        rmse, params = pe.estimate_parameters(["C", "*", "X_0"])
        assert rmse < 1e-4
        assert len(params) == 1
        assert abs(params[0] - 2.0) < 0.01


class TestLabelledConstants:
    @pytest.mark.parametrize("backend", ["stack", "stack_py", "codegen"])
    def test_label_is_fitted_as_one_parameter(self, backend):
        pe = ParameterEstimator(
            _X,
            2.0 * _y_exact,
            SymbolLibrary.default_symbols(2),
            seed=0,
            settings=Settings(evaluator={"backend": backend}),
        )
        error, params = pe.estimate_parameters(["C_0", "*", "X_0", "+", "C_0", "*", "X_1"])
        assert error < 1e-6
        np.testing.assert_allclose(params, [2.0], atol=1e-5)

    def test_parameters_follow_first_appearance(self):
        # Reason: implied (parameters are in parameter_labels order: [C_1, None]).
        # X_1 = X_0 + 1 on _X, so 5*X_1 + 3*X_0 = 8*X_0 + 5 identifies both constants.
        y = 5.0 * _X[:, 1] + 3.0 * _X[:, 0]
        pe = ParameterEstimator(_X, y, SymbolLibrary.default_symbols(2), seed=0)
        error, params = pe.estimate_parameters(["C_1", "*", "X_1", "+", "C", "*", "X_0"])
        assert error < 1e-6
        np.testing.assert_allclose(params, [5.0, 3.0], atol=1e-4)


# ── ParameterEstimator._optimize_parameters (via estimate_parameters) ──────────


_X_SQRT = np.linspace(0.5, 1.5, 50).reshape(-1, 1)
_y_SQRT = np.sqrt(2 - _X_SQRT[:, 0])  # sqrt(C - X_0) with C = 2; undefined for C < 1.5
_SQRT_EXPR_C0 = ["sqrt", "(", "C_0", "-", "X_0", ")"]


class TestEstimateParametersWithInfo:
    # Reason: clause ("converged: scipy's success flag"; message only when not converged; best_start only with
    # num_starts above 1). Start C_0 = 0: from about 1 in 10 random starts L-BFGS-B reports an abnormal end even at
    # the exact optimum (see test_not_converged_reports_scipy_message).
    def test_converged_fit(self):
        pe = ParameterEstimator(_X, _y_linear)
        rmse, params, info = pe.estimate_parameters_with_info(_start_at(["C_0", "*", "X_0"], 0.0))
        assert rmse < 1e-6
        assert info["converged"] is True and "message" not in info and "best_start" not in info
        assert info["evaluations"] >= info["iterations"] >= 1

    # Reason: clause ("converged: scipy's success flag"; "message: ... only when converged is False").
    # A real L-BFGS-B run reports ABNORMAL at an exact optimum only from some starts, and which ones depends on
    # floating-point rounding, so the fit is real but scipy's verdict is forced.
    def test_not_converged_reports_scipy_message(self):
        from scipy.optimize import minimize as real_minimize

        def failing_minimize(*args, **kwargs):
            res = real_minimize(*args, **kwargs)
            res.success, res.message = False, "ABNORMAL: "
            return res

        pe = ParameterEstimator(_X, _y_linear)
        with patch("SRToolkit.evaluation.parameter_estimator.minimize", side_effect=failing_minimize):
            rmse, params, info = pe.estimate_parameters_with_info(_start_at(["C_0", "*", "X_0"], 0.0))
        assert rmse < 1e-6
        assert params[0] == pytest.approx(2.0)
        assert info["converged"] is False
        assert info["message"] == "ABNORMAL: "

    def test_no_optimizer_run_gives_empty_info(self):
        pe = ParameterEstimator(_X, _y_exact)
        assert pe.estimate_parameters_with_info(["X_0", "+", "X_1"])[2] == {}

    def test_estimate_parameters_matches_with_info(self):
        info_pe = ParameterEstimator(_X, _y_linear, seed=3)
        plain_pe = ParameterEstimator(_X, _y_linear, seed=3)
        rmse, params, _ = info_pe.estimate_parameters_with_info(["C", "*", "X_0", "+", "C"])
        rmse2, params2 = plain_pe.estimate_parameters(["C", "*", "X_0", "+", "C"])
        assert rmse == rmse2 and np.array_equal(params, params2)

    @pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
    def test_aborted_fit_keeps_best_finite_value(self):
        # Starting at C = 4 the fit improves towards C = 2, then a step lands below 1.5, where the
        # expression is undefined, and L-BFGS-B aborts reporting NaN.
        pe = ParameterEstimator(
            _X_SQRT,
            _y_SQRT,
            symbol_library=SymbolLibrary.default_symbols(1),
            default_constant=uniform_default((-2, 10)),
        )
        rmse, params, info = pe.estimate_parameters_with_info(_start_at(_SQRT_EXPR_C0, 4.0))
        assert np.isfinite(rmse) and rmse < 0.5
        assert params[0] > 1.5
        expected = np.sqrt(np.mean((np.sqrt(params[0] - _X_SQRT[:, 0]) - _y_SQRT) ** 2))
        assert rmse == pytest.approx(expected)
        assert info["converged"] is False
        assert "message" in info

    # Reason: clause ("If no evaluation was finite, rmse (nan or inf) and the free entries of parameters are the
    # final value and point of the first start"; "the best start is ... the first if no evaluation was finite";
    # fixed values included). C_1 <= 1 leaves sqrt(C_1 - X_0) undefined at X_0 = 1.5 for every start, so nothing
    # is ever finite; the run with one start is the differential oracle.
    @pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
    def test_never_finite_returns_first_start(self):
        specs = [Constant(label="C_0", value=3.0, fixed=True), Constant(label="C_1", value=0.0, bounds=(-5.0, 1.0))]
        expr = Expression(["sqrt", "(", "C_1", "-", "X_0", ")", "*", "C_0"], free_constants=specs)
        library = SymbolLibrary.default_symbols(1)
        one = ParameterEstimator(_X_SQRT, _y_SQRT, library, seed=0).estimate_parameters_with_info(expr)
        two = ParameterEstimator(  # the smallest multi-start fit
            _X_SQRT, _y_SQRT, library, seed=0, settings=Settings(estimation={"num_starts": 2})
        ).estimate_parameters_with_info(expr)
        rmse, params, info = two
        assert not np.isfinite(rmse)
        assert params[1] == 3.0
        assert np.isfinite(params[0])  # the optimizer's final point, not a placeholder
        assert info["best_start"] == 0
        np.testing.assert_array_equal([rmse, *params], [one[0], *one[1]])
        assert (info["converged"], info["message"]) == (one[2]["converged"], one[2]["message"])

    # Reason: clause (Raises of both methods: TypeError, ExpressionParseError, ValueError for a value outside the
    # bounds taken from default_constant (-5, 5)).
    @pytest.mark.parametrize("method", ["estimate_parameters", "estimate_parameters_with_info"])
    @pytest.mark.parametrize(
        "expr, exc, match",
        [
            (42, TypeError, "int"),
            (["C", "+"], ExpressionParseError, None),
            (_start_at(["C_0", "*", "X_0"], 9.0), ValueError, "C_0"),
        ],
        ids=["not-an-expression", "malformed", "value-outside-bounds"],
    )
    def test_invalid_expr_raises(self, method, expr, exc, match):
        pe = ParameterEstimator(_X, _y_linear)
        with pytest.raises(exc, match=match):
            getattr(pe, method)(expr)


class TestOptimizeParameters:
    def test_max_iter_limits_optimizer_iterations(self):
        # Unlimited, this fit takes 5 iterations. (scipy's L-BFGS-B runs one iteration at maxiter=0.)
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(minimize={"max_iter": 2}))
        assert pe.estimate_parameters_with_info(["C", "*", "X_0"])[2]["iterations"] <= 2

    def test_custom_constant_bounds_respected(self):
        X = np.array([[1.0], [2.0], [3.0], [4.0]])
        y = 10.0 * X[:, 0]
        pe = ParameterEstimator(X, y, default_constant=uniform_default((5, 15)), seed=0)
        rmse, params = pe.estimate_parameters(["C", "*", "X_0"])
        assert rmse < 1e-4
        assert 9.9 < params[0] < 10.1

    # Reason: clause ("the default_constant setting if given, else uniform_default(constant_bounds)").
    # y = 50 x: under the uniform default the best C in [-5, 5] is the bound 5; under bounds (0, inf) it is 50.
    @pytest.mark.parametrize(
        "settings, expected_c",
        [
            ({}, 5.0),
            ({"default_constant": Constant(prior=UniformSampling(1, 100), bounds=(0, float("inf")))}, 50.0),
        ],
        ids=["uniform-default", "default-constant"],
    )
    def test_default_constant_setting_replaces_uniform_default(self, settings, expected_c):
        X = np.array([[1.0], [2.0], [3.0], [4.0]])
        pe = ParameterEstimator(X, 50.0 * X[:, 0], seed=0, **settings)
        _, params = pe.estimate_parameters(["C", "*", "X_0"])
        assert params[0] == pytest.approx(expected_c, rel=1e-3)

    def test_random_start_does_not_depend_on_earlier_fits(self, fit_starts):
        expr = ["C", "*", "X_0"]
        ParameterEstimator(_X, _y_linear, seed=42).estimate_parameters(expr)
        used = ParameterEstimator(_X, _y_linear, seed=42)
        used.estimate_parameters(["C", "+", "X_1"])
        used.estimate_parameters(expr)
        np.testing.assert_array_equal(fit_starts[0], fit_starts[2])

    @pytest.mark.parametrize(
        "seed_b, expr_b",
        [(99, ["C", "*", "X_0"]), (1, ["C", "*", "X_1"])],
        ids=["other-seed", "other-expression"],
    )
    def test_random_start_differs_by_seed_and_expression(self, fit_starts, seed_b, expr_b):
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(["C", "*", "X_0"])
        ParameterEstimator(_X, _y_linear, seed=seed_b).estimate_parameters(expr_b)
        assert not np.allclose(fit_starts[0], fit_starts[1])

    def test_random_start_without_seed_is_random(self, fit_starts):
        # Same estimator, same expression: each fit draws anew (not one draw per estimator).
        pe = ParameterEstimator(_X, _y_linear)
        pe.estimate_parameters(["C", "*", "X_0"])
        pe.estimate_parameters(["C", "*", "X_0"])
        assert not np.allclose(fit_starts[0], fit_starts[1])

    def test_random_start_of_tree_equals_its_tokens(self, fit_starts):
        # Infix order with brackets differs from the tree's prefix order (* + X_0 C C).
        tokens = ["(", "X_0", "+", "C", ")", "*", "C"]
        pe = ParameterEstimator(_X, _y_linear, seed=3)
        pe.estimate_parameters(Expression.from_tree(tokens_to_tree(tokens, pe.symbol_library), pe.symbol_library))
        pe.estimate_parameters(tokens)
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])

    @pytest.mark.parametrize("seed", [None, 1], ids=["no-seed", "seed"])
    def test_random_start_within_constant_bounds(self, fit_starts, seed):
        pe = ParameterEstimator(_X, _y_linear, seed=seed, default_constant=uniform_default((10, 11)))
        pe.estimate_parameters(["C", "*", "X_0", "+", "C", "*", "X_1", "+", "C"])
        assert fit_starts[0].shape == (3,)
        assert np.all((fit_starts[0] >= 10) & (fit_starts[0] <= 11))

    # Reason: clause (a parameter without a spec starts at a draw from default_constant's prior, "a direct draw
    # when the prior does not implement ppf"; the default_constant attribute). Every _FixedDraw draw is 0.7.
    def test_default_constant_prior_gives_start(self, fit_starts):
        default = Constant(prior=_FixedDraw(), bounds=(0, float("inf")))
        pe = ParameterEstimator(
            _X, _y_linear, seed=0, default_constant=default, settings=Settings(minimize={"max_iter": 0})
        )
        pe.estimate_parameters(["C", "*", "X_0"])
        np.testing.assert_array_equal(fit_starts[0], [0.7])
        assert pe.default_constant.to_dict() == default.to_dict()

    @pytest.mark.slow
    def test_random_start_same_across_processes(self):
        # The start, specs included in its seed, must not depend on Python's per-process string hashing.
        code = (
            "import numpy as np\n"
            "from SRToolkit.dataset.sampling import LogUniformSampling\n"
            "from SRToolkit.evaluation.parameter_estimator import ParameterEstimator\n"
            "from SRToolkit.utils import Constant, Expression\n"
            "X = np.array([[1.0, 2.0], [3.0, 4.0]])\n"
            "from SRToolkit.utils.settings import Settings\n"
            "pe = ParameterEstimator(X, X[:, 0], seed=1, settings=Settings(minimize={'max_iter': 1}))\n"
            "spec = Constant(label='C_0', prior=LogUniformSampling(0.1, 10.0))\n"
            "print(repr(pe.estimate_parameters(Expression(['C_0', '*', 'X_0', '+', 'C'], free_constants=[spec]))[1].tolist()))\n"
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
        assert outputs[0] == outputs[1]


# ── free_constants: specs of labelled constants ───────────────────────────────


class _FixedDraw(Sampler):
    """A prior without ppf whose every draw is 0.7."""

    def __call__(self, sample_size, rng=None):
        return np.full(sample_size, 0.7)

    def to_dict(self):
        return {"sampler_class": "tests.evaluation.test_parameter_estimator._FixedDraw"}


class _NoPpfUniform(Sampler):
    """A prior without ppf drawing uniformly on [-1, 1] from ``rng`` (NumPy's global state if None)."""

    def __call__(self, sample_size, rng=None):
        return (np.random if rng is None else rng).uniform(-1.0, 1.0, sample_size)

    def to_dict(self):
        return {"sampler_class": "tests.evaluation.test_parameter_estimator._NoPpfUniform"}


_SIX_LABELS = ["C_0", "+", "C_1", "+", "C_2", "+", "C_3", "+", "C_4", "+", "C_5"]


def _six_specs(**fields):
    return [Constant(label=f"C_{i}", **fields) for i in range(6)]


class TestFreeConstantSpecs:
    @pytest.mark.parametrize("backend", ["stack", "stack_py", "codegen"])
    def test_all_fixed_is_forward_pass(self, fit_starts, backend):
        # Residual C_1 = 0.5 at every sample, so RMSE = 0.5.
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(evaluator={"backend": backend}))
        specs = [Constant(label="C_0", value=2.0, fixed=True), Constant(label="C_1", value=0.5, fixed=True)]
        rmse, params, info = pe.estimate_parameters_with_info(
            Expression(["C_0", "*", "X_0", "+", "C_1"], free_constants=specs)
        )
        assert rmse == pytest.approx(0.5)
        np.testing.assert_array_equal(params, [2.0, 0.5])
        assert info == {}
        assert fit_starts == []

    def test_mixed_keeps_fixed_value_and_fits_free(self):
        # Parameters [C, C_0]; C_0 = 50 lies outside the default bounds (-5, 5) and is used as is.
        pe = ParameterEstimator(_X, 50.0 * _X[:, 0] + 3.0, seed=0)
        rmse, params = pe.estimate_parameters(
            Expression(["C", "+", "C_0", "*", "X_0"], free_constants=[Constant(label="C_0", value=50.0, fixed=True)])
        )
        assert rmse < 1e-6
        assert params[1] == 50.0
        np.testing.assert_allclose(params, [3.0, 50.0], atol=1e-4)

    @pytest.mark.parametrize(
        "bounds, coefficient, expected",
        [((0.0, 1.0), 2.0, 1.0), ((-np.inf, np.inf), 50.0, 50.0), ((0.0, np.inf), 50.0, 50.0)],
        ids=["clipped", "unbounded", "upper-unbounded"],
    )
    def test_bounds_limit_the_fit(self, bounds, coefficient, expected):
        # RMSE of C*X_0 against k*X_0 decreases towards C = k, so a bound below k is the optimum.
        pe = ParameterEstimator(_X, coefficient * _X[:, 0], seed=0)
        _, params = pe.estimate_parameters(
            Expression(["C_0", "*", "X_0"], free_constants=[Constant(label="C_0", bounds=bounds)])
        )
        assert bounds[0] <= params[0] <= bounds[1]
        np.testing.assert_allclose(params, [expected], atol=1e-3)

    # Reason: clause ("a start outside the spec's bounds is clipped to the nearest bound"), for a prior with ppf
    # (every U(20, 30) draw is above (10, 11)) and one drawn directly (every _FixedDraw draw is 0.7, below).
    @pytest.mark.parametrize(
        "prior, expected",
        [(UniformSampling(20.0, 30.0), 11.0), (_FixedDraw(), 10.0)],
        ids=["above-ppf-prior", "below-direct-draw"],
    )
    def test_start_outside_bounds_is_clipped_to_nearest(self, fit_starts, prior, expected):
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(minimize={"max_iter": 0}))
        pe.estimate_parameters(
            Expression(["C_0", "*", "X_0"], free_constants=[Constant(label="C_0", prior=prior, bounds=(10.0, 11.0))])
        )
        np.testing.assert_array_equal(fit_starts[0], [expected])

    # Both priors put half their draws below 1 (sd 0.046 for 120 draws). LogUniform(0.01, 100) takes the ppf path,
    # where a uniform draw on the bounds would be below 1 with p = 1e-4; Uniform(0, 2) takes the uniform formula.
    @pytest.mark.parametrize(
        "prior, bounds",
        [(LogUniformSampling(0.01, 100.0), (0.01, 100.0)), (UniformSampling(0.0, 2.0), (0.0, 2.0))],
        ids=["log-uniform", "uniform"],
    )
    def test_random_start_follows_prior(self, fit_starts, prior, bounds):
        specs = _six_specs(prior=prior, bounds=bounds)
        for seed in range(20):
            ParameterEstimator(
                _X, _y_linear, seed=seed, settings=Settings(minimize={"max_iter": 0})
            ).estimate_parameters(Expression(_SIX_LABELS, free_constants=specs))
        starts = np.concatenate(fit_starts)
        assert starts.size == 120
        assert 0.3 < np.mean(starts < 1.0) < 0.7

    def test_seed_with_specs_reproducible_and_order_independent(self, fit_starts):
        expr = ["C_0", "*", "X_0", "+", "C_1", "+", "C_2"]
        a = Constant(label="C_1", bounds=(0.0, 1.0))
        b = Constant(label="C_2", prior=_NoPpfUniform())  # drawn directly, must use the seeded generator
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(Expression(expr, free_constants=[a, b]))
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(Expression(expr, free_constants=[a, b]))
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(Expression(expr, free_constants=[b, a]))
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])
        np.testing.assert_array_equal(fit_starts[0], fit_starts[2])

    @pytest.mark.parametrize(
        "other",
        [
            None,
            [Constant(label="C_1", value=2.0)],
            [Constant(label="C_1", value=1.0, prior=LogUniformSampling(0.1, 10.0))],
        ],
        ids=["no-specs", "other-value", "other-prior"],
    )
    def test_seed_depends_on_specs(self, fit_starts, other):
        # C_0 has no spec in any run, so only the seed can change its drawn start.
        expr = ["C_0", "*", "X_0", "+", "C_1"]
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(
            Expression(expr, free_constants=[Constant(label="C_1", value=1.0)])
        )
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(Expression(expr, free_constants=other))
        assert fit_starts[0][0] != fit_starts[1][0]

    def test_empty_specs_same_seed_as_none(self, fit_starts):
        expr = ["C_0", "*", "X_0", "+", "C_1"]
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(Expression(expr, free_constants=[]))
        ParameterEstimator(_X, _y_linear, seed=1).estimate_parameters(Expression(expr, free_constants=None))
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])

    def test_registered_symbol_named_like_label_is_not_a_constant(self):
        # With this estimator's library C_1 is a named constant (2), so C_0 is the only parameter.
        sl = SymbolLibrary.default_symbols(2)
        sl.add_symbol("C_1", "lit", 5, "2.0")
        pe = ParameterEstimator(_X, 2.0 * _X[:, 0] + 3.0, symbol_library=sl)
        rmse, params = pe.estimate_parameters(
            Expression(["C_1", "*", "X_0", "+", "C_0"], free_constants=[Constant(label="C_0", value=3.0, fixed=True)])
        )
        assert rmse == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_array_equal(params, [3.0])

    def test_spec_for_unknown_label_raises(self):
        pe = ParameterEstimator(_X, _y_linear)
        with pytest.raises(ValueError, match="C_9"):
            pe.estimate_parameters(Expression(["C_0", "*", "X_0"], free_constants=[Constant(label="C_9", value=1.0)]))


# ── Several starts (estimation.num_starts) ─────────────────────────────────────

# y = sin(3x) fitted by sin(C*X_0): local minima at many C, so the starts end at different RMSEs.
_X_SIN = np.linspace(0.0, 3.0, 30)[:, None]
_y_SIN = np.sin(3.0 * _X_SIN[:, 0])
_SIN_EXPR = ["sin", "(", "C", "*", "X_0", ")"]

# y = sqrt(1 - x^2): sqrt(C_0 - X_0*X_0) is undefined for C_0 < max(x^2) = 0.81.
_X_SQRT_SQ = np.linspace(0.0, 0.9, 20)[:, None]
_y_SQRT_SQ = np.sqrt(1.0 - _X_SQRT_SQ[:, 0] ** 2)
_SQRT_SQ_EXPR = ["sqrt", "(", "C_0", "-", "X_0", "*", "X_0", ")"]


class TestNumStarts:
    # Reason: clause ("the first start is the one above; every further start draws each free parameter from its
    # prior, also one with a value (fixed parameters stay fixed)"); the first start equals the single-start fit.
    def test_further_starts_draw_from_prior_ignoring_value(self, fit_starts):
        specs = [Constant(label="C_0", value=1.5), Constant(label="C_2", value=5.0, fixed=True)]
        expr = Expression(["C_0", "*", "X_0", "+", "C_1", "+", "C_2"], free_constants=specs)
        ParameterEstimator(_X, _y_linear, seed=3).estimate_parameters(expr)
        _, params = ParameterEstimator(
            _X, _y_linear, seed=3, settings=Settings(estimation={"num_starts": 3})
        ).estimate_parameters(expr)
        single, first, second, third = fit_starts
        assert [s.shape for s in fit_starts] == [(2,)] * 4  # only C_0 and C_1 are fitted
        np.testing.assert_array_equal(first, single)
        assert first[0] == 1.5
        assert second[0] != 1.5 and third[0] != 1.5 and second[0] != third[0]
        assert params[2] == 5.0

    # Reason: clause (rmse is "the lowest finite RMSE evaluated over all starts" with the parameters that gave it;
    # info: best_start, evaluations "over all starts", iterations "summed", converged "of the best start").
    # The recorded objective values and scipy results are the oracle. Seed 2: the best start is neither the first
    # nor the last, so "first start" or "last start" implementations fail.
    def test_info_reports_best_start_and_sums(self, minimize_calls):
        pe = ParameterEstimator(
            _X_SIN, _y_SIN, SymbolLibrary.default_symbols(1), seed=2, settings=Settings(estimation={"num_starts": 5})
        )
        rmse, params, info = pe.estimate_parameters_with_info(_SIN_EXPR)
        lowest_per_start = [np.nanmin(np.where(np.isfinite(c["values"]), c["values"], np.nan)) for c in minimize_calls]
        best = int(np.argmin(lowest_per_start))
        assert rmse == min(lowest_per_start)
        assert rmse == pytest.approx(np.sqrt(np.mean((np.sin(params[0] * _X_SIN[:, 0]) - _y_SIN) ** 2)))
        assert info["best_start"] == best
        assert info["evaluations"] == sum(len(c["values"]) for c in minimize_calls)
        assert info["iterations"] == sum(c["result"].nit for c in minimize_calls)
        assert info["converged"] == bool(minimize_calls[best]["result"].success)

    # Reason: clause (EstimationSettings: more starts help where the error is undefined in parts of the range).
    # The first start C_0 = 0 is undefined on all of X; a later start drawn above 0.81 reaches C_0 = 1. Nelder-Mead:
    # L-BFGS-B from such a start often steps below 0.81 and aborts.
    @pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
    def test_further_starts_recover_from_undefined_first_start(self):
        pe = ParameterEstimator(
            _X_SQRT_SQ,
            _y_SQRT_SQ,
            SymbolLibrary.default_symbols(1),
            seed=0,
            settings=Settings(estimation={"num_starts": 4}, minimize={"method": "Nelder-Mead"}),
        )
        rmse, params, info = pe.estimate_parameters_with_info(_start_at(_SQRT_SQ_EXPR, 0.0))
        assert rmse < 1e-6
        np.testing.assert_allclose(params, [1.0], atol=1e-5)
        assert info["best_start"] >= 1

    # Reason: implied (determinism under a seed, every start included).
    @pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
    def test_deterministic_with_seed(self, fit_starts):
        settings = Settings(estimation={"num_starts": 5})
        library = SymbolLibrary.default_symbols(1)
        a = ParameterEstimator(
            _X_SQRT_SQ, _y_SQRT_SQ, library, seed=7, settings=settings
        ).estimate_parameters_with_info(_SQRT_SQ_EXPR)
        b = ParameterEstimator(
            _X_SQRT_SQ, _y_SQRT_SQ, library, seed=7, settings=settings
        ).estimate_parameters_with_info(_SQRT_SQ_EXPR)
        np.testing.assert_array_equal(fit_starts[:5], fit_starts[5:])
        assert a[0] == b[0] and a[2] == b[2]
        np.testing.assert_array_equal(a[1], b[1])


# ── minimize settings reach scipy ──────────────────────────────────────────────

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


class TestMinimizeOptions:
    # Reason: clause (the estimator reads the minimize section: method and tol reach minimize; gtol "passed only to
    # the methods that take it"; for TNC max_iter is options["maxfun"]) and regression (gtol was passed to every
    # method; TNC got the unknown option maxiter).
    @pytest.mark.parametrize(
        "method, options",
        [
            ("L-BFGS-B", {"maxiter": 7, "gtol": 1e-2}),
            ("Nelder-Mead", {"maxiter": 7}),
            ("TNC", {"maxfun": 7, "gtol": 1e-2}),
        ],
        ids=["gradient-method", "no-gtol", "tnc-maxfun"],
    )
    def test_minimize_settings_reach_the_optimizer(self, minimize_calls, method, options):
        settings = Settings(minimize={"method": method, "tol": 1e-3, "gtol": 1e-2, "max_iter": 7})
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=settings)
        pe.estimate_parameters(["C", "*", "X_0"])
        assert pe.settings is settings
        kwargs = minimize_calls[0]["kwargs"]
        assert (kwargs["method"], kwargs["tol"], kwargs["options"]) == (method, 1e-3, options)

    # Reason: regression (scipy warned "Unknown solver options" for gtol / maxiter it does not take, and COBYLA, whose
    # result has no nit, raised). Every documented method needs no Jacobian, takes bounds and fits C*X_0 to 2*X_0
    # from C_0 = 0.
    @pytest.mark.filterwarnings("error:Unknown solver options")
    @pytest.mark.filterwarnings("error:Method .* cannot handle bounds")
    @pytest.mark.parametrize("method", _ALLOWED_METHODS)
    def test_every_allowed_method_fits_without_unknown_option_warning(self, method):
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(minimize={"method": method}))
        _, params = pe.estimate_parameters(_start_at(["C_0", "*", "X_0"], 0.0))
        assert params[0] == pytest.approx(2.0, abs=1e-3)

    # Reason: clause ("iterations ... 0 for COBYLA", whose result reports none).
    def test_cobyla_reports_zero_iterations(self):
        pe = ParameterEstimator(_X, _y_linear, seed=0, settings=Settings(minimize={"method": "COBYLA"}))
        assert pe.estimate_parameters_with_info(["C", "*", "X_0"])[2]["iterations"] == 0
