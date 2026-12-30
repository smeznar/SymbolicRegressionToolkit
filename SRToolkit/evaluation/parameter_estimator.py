"""Fitting an expression's free constants to data.

An estimator fits the parameters of an expression (its free constants, in the order of
[parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels]) to data ``(X, y)``
and returns them with their objective, the metric its caller reports (the RMSE by default). It
may minimise the objective or a loss of its own (e.g. a regularised one), but the objective is
always what is reported, so values from different estimators can be compared.

The built-in estimators, by their alias, are:

- ``"levenberg_marquardt"`` (default),
  [LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt]: least squares;
- ``"thorough"``,
  [ThoroughLevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.ThoroughLevenbergMarquardt]:
  least squares with many more starts, slower and more likely to find the best fit;
- ``"minimize"``, [ScipyMinimize][SRToolkit.evaluation.parameter_estimator.ScipyMinimize]: minimises
  the objective itself, e.g. the MAE;
- ``"least_squares"``,
  [ScipyLeastSquares][SRToolkit.evaluation.parameter_estimator.ScipyLeastSquares]: SciPy's least
  squares, with robust losses.

The ``estimation.estimator_class`` setting chooses the one that
[RMSERanking][SRToolkit.evaluation.ranking.RMSERanking] and
[HoldoutMetric][SRToolkit.evaluation.result_augmentation.HoldoutMetric] use (see
[estimator_class][SRToolkit.evaluation.parameter_estimator.estimator_class]). To fit another way,
subclass [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator] (see
*Writing an estimator* below).

**Specs.** Each parameter is fitted under a spec (see
[free_constants][SRToolkit.utils.free_constants]). Specs given for an expression's labelled
constants, carried by an [Expression][SRToolkit.utils.expression.Expression], are completed by
[Expression.resolve][SRToolkit.utils.expression.Expression.resolve]; every other parameter uses
the default spec ``default_constant`` (a complete template), by default
[uniform_default((-5, 5))][SRToolkit.utils.free_constants.uniform_default]. A fixed parameter
keeps its ``value`` and is not fitted; the returned vector holds it in place.

**Starting points.** A free parameter starts at its spec's ``value`` if given, otherwise at a
draw from its prior. A draw outside the spec's bounds is clipped to the nearest bound. Each
parameter is fitted within its bounds; an infinite end leaves that side unbounded.
``LevenbergMarquardt`` draws more points and starts from the best of them, except in a start that
uses a spec's ``value``.

**Multiple starts.** Each fit runs ``estimation.num_starts`` starts, by default the estimator's
``default_num_starts`` (400 for ``"thorough"``, 2 for the others); an estimator may stop earlier, as
``"thorough"`` does at an exact fit. The first start is the one above, the same starting point as a
single-start fit with the same seed, so a fit with ``num_starts=k`` includes the fit with
``num_starts=1``. Every further start draws every free parameter from its prior, ignoring any spec
``value`` (fixed parameters stay fixed), except that ``"thorough"`` begins about half of them near
its best result so far. A start fails if its loss (what the estimator minimised) is not finite or
its parameters are out of bounds. The result is the start with the lowest loss that did not fail
(the earliest on ties), or the first start if all failed, and its objective is what is reported:
computed once, for that start only, and ``nan`` or ``inf`` if the expression is undefined there. The
cost grows about linearly with the number of starts run.

**Seeding.** The starting points of a fit are drawn from a generator seeded with a hash of
``seed``, the expression's tokens and its specs (in any order). Each start also gets its own
random generator, for an estimator's own random draws, from a separate branch of the same seed, so
those draws never change the starting points; start ``i`` gets the same generator whatever
``num_starts`` is. An expression's fit therefore depends only on
``seed``, its tokens, its specs, ``default_constant``, ``metric``, ``X``, ``y``, the estimator,
the ``estimation`` section, ``evaluator.backend`` and the estimator's own section, not on earlier
fits, and is reproducible for a given seed, across runs and processes, for estimators that are
``deterministic``. With ``seed=None`` every fit draws fresh random points.

**Writing an estimator.** Subclass ``ParameterEstimator`` and implement ``fit_one`` (or ``fit``,
to handle all starts at once, e.g. vectorised on a GPU). It receives a
[FitProblem][SRToolkit.evaluation.parameter_estimator.FitProblem] and returns a
[StartResult][SRToolkit.evaluation.parameter_estimator.StartResult]: the free parameters it found
and the loss it minimised, by which the best start is chosen. That loss is the objective
(``problem.objective(parameters)``) or one of its own (e.g. a regularised one, for sparse
regression); the base class computes the objective of the chosen start, which is what is
reported (``metric``, RMSE by default; an estimator can set ``self.metric`` in ``prepare``). Prefer
the problem's generic members, ``objective``, ``residuals``, ``jacobian``, ``bounds``, ``in_bounds``,
``lower`` and ``upper``: an estimator that uses only these does not depend on the regression problem.
``expr``, ``X``, ``y`` and ``predict`` give full access to it. ``jacobian`` gives the derivatives for a
gradient-based fit, or ``None`` for some expressions (e.g. with a custom symbol without a derivative
rule), so have a fallback. Read your own settings section in ``prepare``. A fit may depend only on
its arguments, the data, the settings and the start's ``rng``: no state may carry over between fits.
Everything an estimator receives and returns is NumPy; one written in another array library (e.g.
JAX) converts the data in ``prepare`` and seeds its own generator from ``rng``.

Examples:
    >>> import numpy as np
    >>> class RandomSearch(ParameterEstimator):
    ...     def fit_one(self, problem, x0, rng):
    ...         steps = rng.normal(0, 3, (200, problem.n_free))
    ...         points = np.clip(x0 + steps, problem.lower, problem.upper)
    ...         best = min([x0, *points], key=problem.objective)
    ...         return StartResult(best, problem.objective(best))
    >>> X = np.array([[1.0], [2.0], [3.0]])
    >>> rmse, params = RandomSearch(X, 2 * X[:, 0], seed=0).estimate_parameters(["C", "*", "X_0"])
    >>> bool(rmse < 0.2)
    True
"""

import hashlib
import warnings
from abc import ABC
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from scipy.optimize import least_squares, minimize

from SRToolkit.bundle._relocate import _import_class
from SRToolkit.utils.expression import Expression, _as_expression
from SRToolkit.utils.expression_compiler import _compile_tape, compile_expr, compile_expr_rmse
from SRToolkit.utils.free_constants import Constant, _check_default_constant, _spec_key, uniform_default
from SRToolkit.utils.measures import REGRESSION_METRICS, PredictFn
from SRToolkit.utils.settings import LeastSquaresSettings, LevenbergMarquardtSettings, MinimizeSettings, Settings
from SRToolkit.utils.symbol_library import SymbolLibrary

# The allowed minimize methods that take the option "gtol"; the others warn about it.
_GTOL_METHODS = frozenset({"L-BFGS-B", "TNC", "trust-constr"})

FIT_METRICS = ("rmse", "mse", "mae")
"""The metric names a fit can take as its objective. Not ``r2`` (higher is better) nor ``nrmse`` (it has the
RMSE's minimiser, and is infinite almost everywhere for constant ``y``)."""

FitMetric = str | Callable[[PredictFn, np.ndarray, np.ndarray], float]
"""An objective: a name in ``FIT_METRICS`` or a callable ``metric(predict, X, y)``, lower is better."""


@dataclass
class StartResult:
    """What an estimator returns for one start.

    Attributes:
        parameters: The free parameters found, shape ``(problem.n_free,)``.
        loss: What the estimator minimised, at ``parameters``: ``problem.objective(parameters)``
            or a loss of its own. The best start is the one with the lowest loss; a loss that is
            not finite (``nan``, ``inf`` or ``-inf``), or parameters out of bounds, fail the start.
        info: How the start went. The standard keys are ``converged`` (bool), ``message`` (str,
            when not converged), ``evaluations`` and ``iterations`` (ints); see
            [estimate_parameters_with_info][SRToolkit.evaluation.parameter_estimator.ParameterEstimator.estimate_parameters_with_info]
            for how they are combined over starts. Other keys are kept from the best start.
    """

    parameters: np.ndarray
    loss: float
    info: dict[str, Any] = field(default_factory=dict)


class FitProblem:
    """Fitting an expression's parameters to data ``(X, y)``: what an estimator gets for one fit.

    Holds the expression, the data, the resolved specs with their bounds, and the objective (the
    metric the caller reports). Estimators work with the free parameters only (``c_free``);
    ``full`` puts the fixed values back. Prefer the generic members listed under *Writing an
    estimator* in the [module docstring][SRToolkit.evaluation.parameter_estimator].

    Args:
        expr: The expression.
        specs: One spec per parameter, completed by
            [Expression.resolve][SRToolkit.utils.expression.Expression.resolve], in the order of
            [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels].
        X: Input data of shape ``(n_samples, n_features)``.
        y: Target values of shape ``(n_samples,)``.
        backend: The ``evaluator.backend`` the expression is compiled with.
        metric: The objective's metric, a
            [FitMetric][SRToolkit.evaluation.parameter_estimator.FitMetric].

    Attributes:
        expr: The expression.
        X: The input data; estimators must not modify it.
        y: The target values; estimators must not modify them.
        backend: The backend.
        metric: The objective's metric.
        specs: One resolved spec per parameter.
        free: The indices of the free (not fixed) parameters.
        lower: The lower bounds of the free parameters (``-inf`` where unbounded).
        upper: The upper bounds of the free parameters (``inf`` where unbounded).

    See Also:
        - [StartResult][SRToolkit.evaluation.parameter_estimator.StartResult]: what an estimator
          returns for each start.
        - [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator]: the base
          class of an estimator.
    """

    def __init__(
        self,
        expr: Expression,
        specs: Sequence[Constant],
        X: np.ndarray,
        y: np.ndarray,
        backend: str,
        metric: FitMetric,
    ) -> None:
        self.expr = expr
        self.X = X
        self.y = y
        self.backend = backend
        self.metric = metric
        self.specs = tuple(specs)
        self.free = [i for i, s in enumerate(self.specs) if not s.fixed]
        self.lower = np.array([self.specs[i].bounds[0] for i in self.free], dtype=np.float64)  # type: ignore[index, arg-type]
        self.upper = np.array([self.specs[i].bounds[1] for i in self.free], dtype=np.float64)  # type: ignore[index, arg-type]
        self._fixed = np.array([s.value if s.fixed else np.nan for s in self.specs], dtype=np.float64)
        # RMSE has a fused compiled form; other metrics evaluate the prediction.
        self._rmse = compile_expr_rmse(expr, backend=backend, X=X if self.specs else None) if metric == "rmse" else None
        self._metric = metric if callable(metric) else REGRESSION_METRICS[metric]
        self._compiled: dict[bool, Any] = {}
        self._tape: Any = None  # set by _prepare_jacobian: False if there is none

    @property
    def n_free(self) -> int:
        """The number of free parameters."""
        return len(self.free)

    def bounds(self) -> list[tuple[float, float]]:
        """Return the ``(lower, upper)`` bounds of the free parameters, ``±inf`` where unbounded."""
        return [self.specs[i].bounds for i in self.free]  # type: ignore[misc]

    def in_bounds(self, c_free: np.ndarray) -> bool:
        """Return whether every free parameter of ``c_free`` lies within its bounds."""
        return bool(np.all((self.lower <= c_free) & (c_free <= self.upper)))

    def full(self, c_free: np.ndarray) -> np.ndarray:
        """Return the full parameter vector: ``c_free`` in the free entries, fixed values in the others."""
        vector = self._fixed.copy()
        vector[self.free] = c_free
        return vector

    def objective(self, c_free: np.ndarray) -> float:
        """Return ``metric`` of the expression on ``(X, y)`` at ``c_free``; ``nan`` or ``inf`` where undefined."""
        if self._rmse is not None:
            return self._rmse(self.X, self.full(c_free), self.y)
        c = self.full(c_free)
        return float(self._metric(lambda X: self._values(X, c), self.X, self.y))

    def residuals(self, c_free: np.ndarray) -> np.ndarray:
        """Return ``predict(c_free) - y``, shape ``(n_samples,)``, whose sum of squares least squares minimises."""
        return self.predict(c_free) - self.y

    def predict(self, c_free: np.ndarray) -> np.ndarray:
        """Return the expression's values on ``X`` with parameters ``full(c_free)``, shape ``(n_samples,)``."""
        return self._values(self.X, self.full(c_free))

    def jacobian(self, c_free: np.ndarray) -> np.ndarray | None:
        """Return the derivatives of ``predict``, and so of ``residuals``, by the free parameters at ``c_free``.

        Cheapest right after ``residuals`` or ``predict`` at the same ``c_free``, whose values it reuses.

        Returns:
            An array of shape ``(n_free, n_samples)``, one row per free parameter in the order of ``c_free`` (SciPy's ``jac`` is
            the transpose). Meaningful only where ``predict`` is finite; even there a derivative can
            be ``nan`` or ``inf``, e.g. that of ``sqrt`` at 0. ``None``, whatever ``c_free`` is, if
            a symbol applied to a free parameter has no derivative rule (see
            [symbol_library][SRToolkit.utils.symbol_library]), the backend is ``"codegen"``, or it
            would need more than 256 MB.

        Raises:
            ValueError: If the derivative rule of a custom symbol cannot be used (see
                [differentiate][SRToolkit.utils.differentiation.differentiate]).
        """
        self._prepare_jacobian()
        if not self._tape:
            return None
        with np.errstate(all="ignore"):
            return self._tape.jacobian(self.full(c_free))

    def _prepare_jacobian(self) -> None:
        """Have ``residuals`` and ``predict`` keep what ``jacobian`` needs, from the next call on."""
        if self._tape is None:
            self._tape = _compile_tape(self.expr, self.X, self.free, self.backend) or False

    def _values(self, X: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Return the expression's values on ``X`` at the full parameter vector ``c``."""
        # On the problem's own X, the parts without constants are computed only once. A custom
        # metric may ask for other data.
        own = X is self.X
        if own and self._tape:
            with np.errstate(all="ignore"):
                return self._tape.values(c)
        if own not in self._compiled:
            self._compiled[own] = compile_expr(self.expr, backend=self.backend, X=X if own else None)
        return self._compiled[own](X, c)


class BestPoint:
    """Remembers the best finite, in-bounds point an optimizer evaluated.

    Offer every point the optimizer evaluates and return ``x`` instead of its final point, which
    may be undefined (e.g. L-BFGS-B after a step to a ``nan``) or out of bounds (e.g. COBYLA).

    Args:
        problem: The problem, for its bounds.

    Attributes:
        x: The best point offered (a copy), or ``None`` if no finite, in-bounds value was offered.
        value: Its value (``inf`` if none).

    See Also:
        - [ScipyMinimize][SRToolkit.evaluation.parameter_estimator.ScipyMinimize]: a worked use.
    """

    def __init__(self, problem: FitProblem) -> None:
        self._problem = problem
        self.x: np.ndarray | None = None
        self.value = np.inf

    def offer(self, c_free: np.ndarray, value: float) -> None:
        """Keep ``c_free`` if its ``value`` (the minimised function's) is finite, the lowest yet and in bounds."""
        if np.isfinite(value) and value < self.value and self._problem.in_bounds(c_free):
            self.value = float(value)
            self.x = np.array(c_free, dtype=np.float64)


class ParameterEstimator(ABC):
    """Base class of the estimators that fit free constants; does all the plumbing of a fit.

    The constructor binds the estimator to the data; ``estimate_parameters`` and
    ``estimate_parameters_with_info`` fit an expression and are not meant to be overridden. See
    the [module docstring][SRToolkit.evaluation.parameter_estimator] for specs, starting points,
    seeding and how to write an estimator.

    Args:
        X: Input data of shape ``(n_samples, n_features)`` used to evaluate expressions.
        y: Target values of shape ``(n_samples,)``.
        symbol_library: Symbol library defining the token vocabulary. ``None``: the active
            library ([get_or_default][SRToolkit.utils.symbol_library.SymbolLibrary.get_or_default]).
        seed: Seed of the random starting points, combined with each expression's tokens and the
            specs passed for it. ``None`` gives fresh random starting points per fit. Default
            ``None``.
        settings: The run's [Settings][SRToolkit.utils.settings.Settings]; the base class reads
            ``estimation.num_starts`` and ``evaluator.backend``, the estimator its own section.
            ``estimation.estimator_class`` is not read: it names the class to build (see
            [estimator_class][SRToolkit.evaluation.parameter_estimator.estimator_class]). A built-in
            estimator emits a ``UserWarning`` if the section of another built-in one, which it does
            not read, is changed, as that has no effect. ``None``: the defaults.
        default_constant: The default spec, a complete
            [Constant][SRToolkit.utils.free_constants.Constant] template. ``None``:
            [uniform_default((-5, 5))][SRToolkit.utils.free_constants.uniform_default].
        metric: The objective's metric, which the caller reports, a
            [FitMetric][SRToolkit.evaluation.parameter_estimator.FitMetric] (default
            ``"rmse"``). Lower must be better (not checked).

    Raises:
        TypeError: If the class implements neither ``fit_one`` nor ``fit`` (e.g.
            ``ParameterEstimator`` itself; the message names the class), or an argument has the
            wrong type (the message names the argument).
        ValueError: If ``y`` is not 1-D with one value per row of ``X``, ``metric`` is not in
            ``FIT_METRICS``, or ``default_constant`` is not a complete template.

    Attributes:
        name: The estimator's alias in ``estimation.estimator_class`` (class attribute; ``""`` for one
            named by import path).
        default_num_starts: The number of starts when ``estimation.num_starts`` is ``None`` (class
            attribute, 2 unless a subclass sets it).
        deterministic: Whether a fit is reproducible for a given seed, across runs and processes.
            ``True`` by default; a subclass sets it on the class, or on the instance in
            ``prepare`` when it depends on the settings (e.g. on the device).
        symbol_library: The symbol library used (the active one if none was passed).
        X: The input data, as a read-only view.
        y: The target values, as a read-only view.
        seed: The ``seed`` argument.
        settings: The settings used (the defaults if none were passed).
        default_constant: The default spec used.
        metric: The objective's metric used.

    See Also:
        - [RMSERanking][SRToolkit.evaluation.ranking.RMSERanking]: ranks expressions by this fit.
        - [EstimationSettings][SRToolkit.utils.settings.EstimationSettings]: the estimator and the
          number of starts.
        - [Constant][SRToolkit.utils.free_constants.Constant]: per-constant specs.
        - [LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt]: the
          default estimator.
        - [estimator_class][SRToolkit.evaluation.parameter_estimator.estimator_class]: the class
          an ``estimation.estimator_class`` setting names.
    """

    name: ClassVar[str] = ""
    default_num_starts: ClassVar[int] = 2
    deterministic: bool = True
    _reads: ClassVar[str] = ""  # the settings section of a built-in estimator

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        symbol_library: SymbolLibrary | None = None,
        seed: int | None = None,
        settings: Settings | None = None,
        default_constant: Constant | None = None,
        metric: FitMetric = "rmse",
    ) -> None:
        cls = type(self).__name__
        if type(self).fit is ParameterEstimator.fit and type(self).fit_one is ParameterEstimator.fit_one:
            raise TypeError(
                f"[{cls}] implements neither fit_one nor fit; ParameterEstimator is a base class, use e.g. "
                "LevenbergMarquardt."
            )
        if symbol_library is None:
            symbol_library = SymbolLibrary.get_or_default()
        if settings is None:
            settings = Settings()
        if not isinstance(settings, Settings):
            raise TypeError(f"[{cls}] settings must be a Settings, got {type(settings).__name__}.")
        if default_constant is None:
            default_constant = uniform_default((-5, 5))
        if not isinstance(default_constant, Constant):
            raise TypeError(f"[{cls}] default_constant must be a Constant, got {type(default_constant).__name__}.")
        try:
            _check_default_constant(default_constant)
        except ValueError as e:
            raise ValueError(f"[{cls}] {e}") from None
        if seed is not None and (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))):
            raise TypeError(f"[{cls}] seed must be an int or None, got {type(seed).__name__}.")
        if np.ndim(y) != 1 or len(y) != len(X):
            raise ValueError(f"[{cls}] y must be 1-D with one value per row of X ({len(X)}), got shape {np.shape(y)}.")
        if not isinstance(metric, str) and not callable(metric):
            raise TypeError(f"[{cls}] metric must be a string or a callable, got {type(metric).__name__}.")
        if isinstance(metric, str) and metric not in FIT_METRICS:
            raise ValueError(f"[{cls}] metric must be one of {list(FIT_METRICS)}, got {metric!r}.")
        # Read-only views, so an estimator cannot change the data of later fits; the caller's
        # arrays stay writable.
        self.X, self.y = np.asarray(X).view(), np.asarray(y).view()
        self.X.flags.writeable = self.y.flags.writeable = False
        self.metric = metric
        self.symbol_library = symbol_library
        self.seed = seed
        self.settings = settings
        self.default_constant = default_constant
        if type(self) in _ESTIMATOR_ALIASES.values():  # a custom estimator may read any section
            for section in dict.fromkeys(c._reads for c in _ESTIMATOR_ALIASES.values()):
                if section != self._reads and getattr(settings, section).changed():
                    warnings.warn(
                        f"[{cls}] The {section!r} settings are ignored: this estimator reads {self._reads!r}. To use "
                        f"them, set estimation.estimator_class to {section!r}.",
                        UserWarning,
                        stacklevel=2,
                    )
        self.prepare()

    def prepare(self) -> None:
        """Hook run once at the end of the constructor: read the estimator's settings, convert data.

        Called after every attribute is set. The only place an estimator may set up state (e.g.
        move the data to a device) or set ``self.deterministic``. Does nothing by default.
        """

    def fit(self, problem: FitProblem, x0s: np.ndarray, rngs: list[np.random.Generator]) -> list[StartResult]:
        """Hook: fit ``problem`` from each starting point; one result per start, in order.

        The default calls ``fit_one`` per start. Override it to handle the starts together.

        Args:
            problem: The problem.
            x0s: The starting points, shape ``(num_starts, problem.n_free)``, within the bounds.
            rngs: One random generator per start, for the estimator's own random draws.

        Returns:
            One [StartResult][SRToolkit.evaluation.parameter_estimator.StartResult] per start run,
            in the order of ``x0s``, as ``fit_one`` returns it. An estimator may stop before the
            last start, but must return at least one result.
        """
        return [self.fit_one(problem, x0, rng) for x0, rng in zip(x0s, rngs)]

    def fit_one(self, problem: FitProblem, x0: np.ndarray, rng: np.random.Generator) -> StartResult:
        """Hook: fit ``problem`` from the starting point ``x0``; implement this or ``fit``.

        Args:
            problem: The problem.
            x0: The starting point, shape ``(problem.n_free,)``, within the bounds.
            rng: A random generator for the estimator's own random draws.

        Returns:
            A [StartResult][SRToolkit.evaluation.parameter_estimator.StartResult] with
            ``parameters`` of shape ``(problem.n_free,)`` and the ``loss`` minimised (``nan`` for a
            failed start).
        """
        raise NotImplementedError(f"{type(self).__name__} must implement fit_one or fit.")

    def estimate_parameters(self, expr: list[str] | Expression) -> tuple[float, np.ndarray]:
        """Fit free constants in ``expr`` and return the objective of the fit (the RMSE by default).

        Expressions without free parameters (no constants, or only fixed ones) are evaluated
        directly, without calling ``fit``. Constant and token limits are not applied;
        [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] enforces them.

        Args:
            expr: The expression, as an infix token list (no specs) or an
                [Expression][SRToolkit.utils.expression.Expression], whose specs of labelled
                constants are used; evaluated in this estimator's symbol library. Parameters
                without a spec use ``default_constant``.

        Returns:
            A 2-tuple ``(objective, parameters)``: the objective of the best start (the one with
            the lowest loss, see [StartResult][SRToolkit.evaluation.parameter_estimator.StartResult])
            and its parameters, one per parameter in the order of
            [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels], fixed
            values included (empty if the expression has no constants). If every start failed,
            the first start's parameters and their objective (usually ``nan`` or ``inf``);
            ``objective`` is also ``nan`` or ``inf`` when the expression is undefined at the
            chosen parameters.

        Raises:
            TypeError: If ``expr`` is neither a token list nor an ``Expression``.
            ExpressionParseError: If ``expr`` is not a well-formed expression.
            ValueError: If a spec of ``expr`` is invalid (see
                [Expression.resolve][SRToolkit.utils.expression.Expression.resolve]), a custom
                symbol has a derivative rule that cannot be used (see
                [FitProblem.jacobian][SRToolkit.evaluation.parameter_estimator.FitProblem.jacobian]),
                or the estimator breaks its contract (see ``estimate_parameters_with_info``).

        See Also:
            - [estimate_parameters_with_info][SRToolkit.evaluation.parameter_estimator.ParameterEstimator.estimate_parameters_with_info]:
              the same fit with diagnostics.

        Examples:
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> y = np.array([3, 0, 3, 11])
            >>> pe = LevenbergMarquardt(X, y)
            >>> rmse, constants = pe.estimate_parameters(["C", "*", "X_1", "-", "X_0"])
            >>> print(rmse < 1e-6, 1.99 < constants[0] < 2.01)
            True True
            >>> from SRToolkit.dataset import UniformSampling
            >>> from SRToolkit.utils import Constant, Expression
            >>> spec = Constant(label="C_0", prior=UniformSampling(0, 10), bounds=(0, float("inf")))
            >>> expr = Expression(["C_0", "*", "X_1", "-", "X_0"], free_constants=[spec])
            >>> rmse, constants = pe.estimate_parameters(expr)
            >>> print(rmse < 1e-6, 1.99 < constants[0] < 2.01)
            True True
        """
        rmse, parameters, _ = self.estimate_parameters_with_info(expr)
        return rmse, parameters

    def estimate_parameters_with_info(self, expr: list[str] | Expression) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Fit free constants in ``expr`` and report how the fit went.

        Args:
            expr: The expression, as in ``estimate_parameters``.

        Returns:
            A 3-tuple ``(objective, parameters, info)``. ``objective`` and ``parameters`` are as in
            ``estimate_parameters``. ``info`` is empty when nothing was fitted (no free
            parameters). Otherwise it is the best start's ``info``, with ``evaluations`` and
            ``iterations`` summed over all starts run (where the estimator reports them), and
            ``best_start`` (the best start's 0-based index; 0 if every start failed) added unless
            the fit was limited to one start.

        Raises:
            TypeError: As for ``estimate_parameters``.
            ExpressionParseError: As for ``estimate_parameters``.
            ValueError: As for ``estimate_parameters``, or if the estimator breaks its contract:
                ``fit`` returns no results or more than one per start, or a result has other than
                ``problem.n_free`` parameters or a ``loss`` that is not a number.

        See Also:
            - [estimate_parameters][SRToolkit.evaluation.parameter_estimator.ParameterEstimator.estimate_parameters]:
              the same fit without diagnostics.

        Examples:
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> y = np.array([3, 0, 3, 11])
            >>> pe = LevenbergMarquardt(X, y, seed=1)
            >>> rmse, constants, info = pe.estimate_parameters_with_info(["C", "*", "X_1", "-", "X_0"])
            >>> sorted(info)
            ['best_start', 'converged', 'evaluations', 'iterations']
            >>> info["converged"], info["evaluations"] >= info["iterations"]
            (True, True)
        """
        expr = _as_expression(expr, self.symbol_library)
        problem = FitProblem(
            expr, expr.resolve(self.default_constant), self.X, self.y, self.settings.evaluator.backend, self.metric
        )
        if problem.n_free == 0:
            empty = np.empty(0)
            return problem.objective(empty), problem.full(empty), {}

        num_starts = self.settings.estimation.num_starts or self.default_num_starts
        # Seed from a stable hash of (seed, tokens, specs); Python's hash() is salted per process.
        # The separator is a control character no real token contains, so different token lists
        # get different seeds.
        fit_seed = None
        if self.seed is not None:
            key = "\x1f".join([str(int(self.seed)), *expr.tokens, _spec_key(expr.free_constants)])
            fit_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
        x0_rng = np.random.default_rng(fit_seed)
        free_specs = [problem.specs[i] for i in problem.free]
        # The first start is the single-start fit's: a spec's value first.
        first = _starting_points(free_specs, x0_rng, 1, use_values=True)
        x0s = np.vstack([first, _starting_points(free_specs, x0_rng, num_starts - 1, use_values=False)])
        # A separate branch of the seed, so an estimator's own draws never shift the starting points.
        rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(fit_seed).spawn(num_starts)]

        results = self.fit(problem, x0s, rngs)
        if not 1 <= len(results) <= num_starts:
            raise ValueError(f"[{type(self).__name__}] fit returned {len(results)} results for {num_starts} starts.")
        parameters, losses = [], []
        for start, result in enumerate(results):
            c = np.asarray(result.parameters, dtype=np.float64)
            if c.shape != (problem.n_free,):
                raise ValueError(
                    f"[{type(self).__name__}] start {start} returned parameters of shape {c.shape}, "
                    f"expected ({problem.n_free},): one per free parameter."
                )
            try:
                losses.append(float(result.loss))
            except (TypeError, ValueError):
                raise ValueError(
                    f"[{type(self).__name__}] start {start} returned loss {result.loss!r}, expected a number "
                    "(nan for a failed start)."
                ) from None
            parameters.append(c)

        # The start with the lowest finite loss within the bounds (the earliest on ties), else the first.
        best, best_loss = 0, np.inf
        for start, (c, loss) in enumerate(zip(parameters, losses)):
            if np.isfinite(loss) and loss < best_loss and problem.in_bounds(c):
                best, best_loss = start, loss
        score = problem.objective(parameters[best])

        info = dict(results[best].info)
        for key in ("evaluations", "iterations"):
            counts = [r.info[key] for r in results if key in r.info]
            if counts:
                info[key] = sum(counts)
        if num_starts > 1:
            info["best_start"] = best
        return score, problem.full(parameters[best]), info


def _starting_points(specs: Sequence[Constant], rng: np.random.Generator, count: int, use_values: bool) -> np.ndarray:
    """Return ``count`` starting points, one row each and one column per spec (all free, prior and bounds set).

    A spec's ``value`` if given and ``use_values`` (the first start), else draws from its prior
    with ``rng``. Clipped to the nearest bound of each spec.
    """
    state = rng.bit_generator.state
    u = rng.random((count, len(specs)))
    x0s = np.empty((count, len(specs)))
    for j, spec in enumerate(specs):
        prior = spec.prior
        assert prior is not None and spec.bounds is not None  # set by resolve
        if spec.value is not None and use_values:
            x0s[:, j] = spec.value
        else:
            try:
                x0s[:, j] = prior.ppf(u[:, j])
            except NotImplementedError:
                if count > 1:  # start by start, so that a start does not depend on how many follow it
                    rng.bit_generator.state = state
                    return np.vstack([_starting_points(specs, rng, 1, use_values) for _ in range(count)])
                x0s[:, j] = prior(count, rng=rng)
        x0s[:, j] = np.clip(x0s[:, j], *spec.bounds)
    return x0s


class LevenbergMarquardt(ParameterEstimator):
    """Fits constants by least squares with the Levenberg–Marquardt method (alias ``"levenberg_marquardt"``, the default).

    Constructed like [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator].
    Minimises the sum of squared residuals within the bounds, whatever the objective: with
    ``metric="mae"`` it reports the MAE of the least-squares fit, not the lowest MAE. Runs on one
    thread. Settings: the ``levenberg_marquardt`` section
    ([LevenbergMarquardtSettings][SRToolkit.utils.settings.LevenbergMarquardtSettings]).

    Each start is screened: it begins at the best of ``screening_points`` points (its starting point
    and further draws from the priors), compared by squared error on ``screening_rows`` rows. If a
    constant has a starting ``value``, the first start begins exactly there, without screening.

    Derivatives come from
    [FitProblem.jacobian][SRToolkit.evaluation.parameter_estimator.FitProblem.jacobian]. Finite
    differences, which are slower, replace all of them if it gives none (e.g. for a custom symbol
    without a derivative rule), and those by a single constant where they are not finite.

    The ``info`` of a start holds ``converged``, ``evaluations`` (residual computations, including
    any for finite differences but not the screening), ``iterations`` (Jacobians computed) and, when
    not converged, ``message``.

    See Also:
        - [ThoroughLevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.ThoroughLevenbergMarquardt]:
          searches longer for the best fit.
        - [ScipyLeastSquares][SRToolkit.evaluation.parameter_estimator.ScipyLeastSquares]: SciPy's
          least squares, with robust losses.
        - [ScipyMinimize][SRToolkit.evaluation.parameter_estimator.ScipyMinimize]: minimises the
          objective itself, e.g. for ``"mae"``.
    """

    name = "levenberg_marquardt"
    _reads = "levenberg_marquardt"

    def prepare(self) -> None:
        """Read the ``levenberg_marquardt`` section."""
        self._section = self.settings.get(LevenbergMarquardtSettings)
        # An error this small is rounding: stop there. In float64, as float32 targets could overflow.
        y = self.y.astype(np.float64)
        self._perfect = 1e-30 * float(np.sum((y - np.mean(y)) ** 2))

    def fit(self, problem: FitProblem, x0s: np.ndarray, rngs: list[np.random.Generator]) -> list[StartResult]:
        """Fit from each starting point, screened unless it uses a spec's ``value``."""
        screen, scale = self._setup(problem)
        has_value = any(problem.specs[i].value is not None for i in problem.free)
        results = []
        with np.errstate(all="ignore"):
            for k, (x0, rng) in enumerate(zip(x0s, rngs)):
                if k > 0 or not has_value:  # only the first start uses the values
                    x0 = self._screened(problem, screen, x0, rng)
                results.append(self._minimise(problem, x0, scale))
        return results

    def _setup(self, problem: FitProblem) -> tuple[FitProblem, np.ndarray]:
        """Return the problem on the screening rows, and the unit in which each constant is measured."""
        rows, X, y = self._section.screening_rows, problem.X, problem.y
        if 0 < rows < len(y):
            chosen = np.linspace(0, len(y) - 1, rows).astype(int)
            X, y = X[chosen], y[chosen]
        screen = FitProblem(problem.expr, problem.specs, X, y, problem.backend, "rmse")
        # Constants are measured in the width of their prior, so that they can be damped equally.
        scale = np.ones(problem.n_free)
        for j, i in enumerate(problem.free):
            try:
                low, high = problem.specs[i].prior.ppf(np.array([0.1, 0.9]))  # type: ignore[union-attr]
                scale[j] = (high - low) or 1.0
            except NotImplementedError:
                pass
        return screen, scale

    def _screened(
        self, problem: FitProblem, screen: FitProblem, x0: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the best of ``x0`` and ``screening_points - 1`` draws from the priors."""
        n_draws = self._section.screening_points - 1
        draws = np.empty((n_draws, screen.n_free))
        for j, i in enumerate(screen.free):
            prior = screen.specs[i].prior
            assert prior is not None  # set by resolve
            try:
                draws[:, j] = prior.ppf(rng.random(n_draws))
            except NotImplementedError:
                draws[:, j] = prior(n_draws, rng=rng)
        return self._best_point(problem, screen, [x0, *np.clip(draws, screen.lower, screen.upper)])

    @staticmethod
    def _best_point(problem: FitProblem, screen: FitProblem, points: list[np.ndarray]) -> np.ndarray:
        """Return the best point on the screening rows that is defined on all rows, else the first."""
        losses = np.array([screen.objective(point) for point in points])
        for i in np.argsort(losses, kind="stable"):
            if np.isfinite(losses[i]) and np.isfinite(problem.objective(points[i])):
                return points[i]
        return points[0]

    def _minimise(
        self,
        problem: FitProblem,
        x: np.ndarray,
        scale: np.ndarray,
        spread: float | None = None,
        tolerance: float | None = None,
    ) -> StartResult:
        """Run the bounded Levenberg–Marquardt fit from ``x``, with steps in units of ``scale``."""
        # ``spread`` softens the residuals much larger than it; ``tolerance`` replaces ``ftol`` and ``xtol``.
        s, lower, upper = self._section, problem.lower, problem.upper
        ftol, xtol = tolerance or s.ftol, tolerance or s.xtol

        def residuals(c: np.ndarray) -> np.ndarray:
            r = problem.residuals(c)
            if spread is None:
                return r
            r = r / spread
            return spread * np.sign(r) * np.sqrt(np.log1p(r * r))

        problem._prepare_jacobian()
        r = residuals(x)
        cost = _dot(r, r)
        evaluations, iterations, steps, damping, converged = 1, 0, 0, 1e-3, False
        if len(r) == 0 or not np.isfinite(cost):
            failed = {"converged": False, "evaluations": 1, "iterations": 0, "message": "Not finite at the start."}
            return StartResult(x, np.nan, failed)
        while not converged and steps < s.max_steps:
            if cost <= self._perfect:
                converged = True
                break
            iterations += 1
            exact = problem.jacobian(x)
            J = np.zeros((len(x), len(r)))  # one row per constant; 0 (no step) where undefined on both sides
            if exact is not None:
                J = exact * scale[:, None]
                if spread is not None:  # the derivative of the softening, from the softened residuals
                    q = (r / spread) ** 2
                    J *= np.where(q > 0, np.sqrt(np.expm1(q) / q) * np.exp(-q), 1.0)
            for j in range(len(x)):
                if exact is not None:
                    if np.isfinite(_dot(J[j], J[j])):
                        continue
                    J[j] = 0.0
                # Small for a constant with a narrow prior, and never past both bounds.
                h = min(1.5e-8 * max(min(1.0, scale[j]), abs(x[j])), (upper[j] - lower[j]) / 2)
                for step in (h, -h):
                    moved = x.copy()
                    moved[j] += step
                    if not lower[j] <= moved[j] <= upper[j]:
                        continue
                    evaluations += 1
                    column = (residuals(moved) - r) * (scale[j] / (moved[j] - x[j]))
                    if np.isfinite(_dot(column, column)):
                        J[j] = column
                        break
            # einsum, not @: BLAS may start a thread per core for these tiny products.
            A, g = np.einsum("ij,kj->ik", J, J), np.einsum("ij,j->i", J, r)
            free = (np.diag(A) > 0) & ~((x <= lower) & (g > 0)) & ~((x >= upper) & (g < 0))
            if not free.any():  # flat, or held at the bounds
                converged = True
                break
            A, g = A[np.ix_(free, free)], g[free]
            # The same damping for all constants: damping each by its own diagonal entry sends a
            # product of constants with the wrong sign to the saddle point at zero.
            unit = np.max(np.diag(A)) * np.eye(len(g))
            while steps < s.max_steps:
                steps += 1
                try:
                    step = np.linalg.solve(A + damping * unit, g)
                except np.linalg.LinAlgError:
                    damping *= 10
                    continue
                new = x.copy()
                new[free] -= scale[free] * step
                new = np.clip(new, lower, upper)
                small = bool(np.all(np.abs(new - x) <= xtol * (xtol * scale + np.abs(x))))
                evaluations += 1
                r_new = residuals(new)
                cost_new = _dot(r_new, r_new)
                if cost_new < cost:  # False for nan
                    converged = small or cost - cost_new <= ftol * cost
                    x, r, cost = new, r_new, cost_new
                    damping = max(damping / 10, 1e-12)
                    break
                if small:
                    converged = True
                    break
                damping *= 10
        info: dict[str, Any] = {"converged": converged, "evaluations": evaluations, "iterations": iterations}
        if not converged:
            info["message"] = f"Stopped after max_steps={s.max_steps} steps."
        return StartResult(x, float(np.sqrt(cost / len(r))), info)


class ThoroughLevenbergMarquardt(LevenbergMarquardt):
    """Fits constants like ``LevenbergMarquardt``, searching much longer for the best fit (alias ``"thorough"``).

    For expressions whose constants matter, e.g. the final ones of a run. At 1000 rows a fit takes
    milliseconds if it soon finds an exact fit, and usually up to a second otherwise (always the
    case with noisy data). The best fit is still not guaranteed.

    Constructed like [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator].
    Settings: the ``levenberg_marquardt`` section
    ([LevenbergMarquardtSettings][SRToolkit.utils.settings.LevenbergMarquardtSettings]).

    A fit runs up to ``estimation.num_starts`` starts (400 by default) and stops at an exact fit: an
    RMSE of at most ``1e-9`` standard deviations of ``y``. The first start is that of
    ``LevenbergMarquardt``. The others alternate between:

    - a start drawn from the priors, fitted first with a loss that a few huge errors (e.g. near a
      division by zero) cannot dominate, then by least squares;
    - a start near the best result so far.

    Each new best result is refined with tight tolerances of its own, in place of ``ftol`` and
    ``xtol``.

    Besides the keys of ``LevenbergMarquardt``, ``info`` holds ``starts`` (how many were run) and
    ``exact`` (whether the fit is exact).

    See Also:
        - [LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt]: the
          faster default.

    Examples:
        >>> X = np.linspace(1, 5, 50)[:, None]
        >>> pe = ThoroughLevenbergMarquardt(X, 2 * np.sin(3 * X[:, 0]), seed=0)
        >>> rmse, constants, info = pe.estimate_parameters_with_info(["C", "*", "sin", "(", "C", "*", "X_0", ")"])
        >>> print(rmse < 1e-6, info["exact"], info["starts"] < 400)
        True True True
    """

    name = "thorough"
    default_num_starts = 400

    def fit(self, problem: FitProblem, x0s: np.ndarray, rngs: list[np.random.Generator]) -> list[StartResult]:
        """Fit from each start until the fit is exact."""
        screen, scale = self._setup(problem)
        y = problem.y.astype(np.float64)
        std = float(np.std(y)) if len(y) else 1.0
        # The typical distance from the median: unlike the standard deviation, outliers do not raise it.
        spread = (float(np.median(np.abs(y - np.median(y)))) if len(y) else 1.0) or std or 1.0
        n_points = self._section.screening_points
        results: list[StartResult] = []
        best: StartResult | None = None

        with np.errstate(all="ignore"):
            for k, (x0, rng) in enumerate(zip(x0s, rngs)):
                parts = []
                if k == 0:
                    parts += super().fit(problem, x0s[:1], rngs[:1])
                elif k % 2 == 1 or best is None:
                    x = self._screened(problem, screen, x0, rng)
                    parts.append(self._minimise(problem, x, scale, spread=spread))
                    parts.append(self._minimise(problem, parts[-1].parameters, scale))
                else:
                    # Move about half of the constants, at least one, by 1% to 100% of their unit.
                    size = 10 ** rng.uniform(-2, 0, (n_points, 1))
                    moved = rng.random((n_points, problem.n_free)) < 0.5
                    moved[np.arange(n_points), rng.integers(problem.n_free, size=n_points)] = True
                    points = best.parameters + moved * size * scale * rng.normal(size=moved.shape)
                    points = np.clip(points, problem.lower, problem.upper)
                    parts.append(self._minimise(problem, self._best_point(problem, screen, list(points)), scale))
                improved = parts[-1].loss < (np.inf if best is None else best.loss)  # False for nan
                if improved:
                    parts.append(self._minimise(problem, parts[-1].parameters, scale, tolerance=1e-12))
                result = parts[-1]
                for key in ("evaluations", "iterations"):
                    result.info[key] = sum(part.info[key] for part in parts)
                results.append(result)
                if improved:
                    best = result
                    if best.loss <= 1e-9 * std:
                        break
        for result in results:
            result.info.update(starts=len(results), exact=best is not None and best.loss <= 1e-9 * std)
        return results


def _dot(a: np.ndarray, b: np.ndarray) -> float:
    """Return the dot product, computed without BLAS (see ``LevenbergMarquardt``)."""
    return float(np.einsum("i,i->", a, b))


class ScipyMinimize(ParameterEstimator):
    """Fits constants with ``scipy.optimize.minimize`` on the objective (alias ``"minimize"``).

    Constructed like [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator].
    Gradients are by finite differences. Each start returns the best finite, in-bounds point the
    optimizer evaluated, not necessarily its final point. Settings: the ``minimize`` section
    ([MinimizeSettings][SRToolkit.utils.settings.MinimizeSettings]).

    The ``info`` of a start holds ``converged`` (``scipy``'s ``success`` flag), ``evaluations``
    (objective computations, ``nfev``), ``iterations`` (``nit``; 0 for COBYLA, which has none) and,
    when not converged, ``message``. ``converged=False`` does not mean a bad fit: the RMSE has no
    gradient at a perfect fit, so L-BFGS-B often ends with ``"ABNORMAL"`` right at the optimum, and
    SciPy's Powell can raise there (``iterations`` is then 0).

    See Also:
        - [ScipyLeastSquares][SRToolkit.evaluation.parameter_estimator.ScipyLeastSquares]: fits the
          residuals by least squares instead.
        - [LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt]: the
          default estimator, also least squares.
    """

    name = "minimize"
    _reads = "minimize"

    def prepare(self) -> None:
        """Read the ``minimize`` section into the options of ``minimize``."""
        section = self.settings.get(MinimizeSettings)
        self._method = section.method
        self._tol = section.tol
        # TNC has no iteration limit; max_iter caps its function evaluations instead.
        self._options: dict[str, Any] = {"maxfun" if section.method == "TNC" else "maxiter": section.max_iter}
        if section.method in _GTOL_METHODS:
            self._options["gtol"] = section.gtol

    def fit_one(self, problem: FitProblem, x0: np.ndarray, rng: np.random.Generator) -> StartResult:
        """Run ``minimize`` from ``x0`` and return the best point it evaluated."""
        best = BestPoint(problem)
        evaluations = 0
        in_objective = False

        def objective(c: np.ndarray) -> float:
            nonlocal evaluations, in_objective
            evaluations += 1
            in_objective = True
            value = problem.objective(c)
            in_objective = False
            best.offer(c, value)
            return value

        # Finite differences at an undefined point compute inf - inf: the warning says nothing.
        with np.errstate(all="ignore"):
            try:
                res = minimize(
                    objective, x0, method=self._method, tol=self._tol, options=self._options, bounds=problem.bounds()
                )
            except ValueError as error:
                if self._method != "Powell" or in_objective:  # in_objective: raised by the metric or a symbol
                    raise
                # Powell with bounds raises when its search direction becomes zero, e.g. at a perfect fit.
                stopped = {"converged": False, "evaluations": evaluations, "iterations": 0, "message": str(error)}
                return StartResult(x0 if best.x is None else best.x, best.value, stopped)
        info: dict[str, Any] = {
            "converged": bool(res.success),
            "evaluations": int(res.nfev),
            "iterations": int(getattr(res, "nit", 0)),  # COBYLA has no nit
        }
        if not res.success:
            info["message"] = str(res.message)
        # The objective at the best point, inf (failed) if none was finite and in bounds.
        return StartResult(res.x if best.x is None else best.x, best.value, info)


class ScipyLeastSquares(ParameterEstimator):
    """Fits constants with ``scipy.optimize.least_squares`` on the problem's residuals (alias ``"least_squares"``).

    Constructed like [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator].
    Minimises the sum of squared residuals (``loss="linear"``) or a robust ``loss`` of them,
    whatever the objective; the best start is chosen by that loss, and the objective of its
    parameters is reported. The Jacobian is by finite differences. Settings: the ``least_squares``
    section ([LeastSquaresSettings][SRToolkit.utils.settings.LeastSquaresSettings]).

    SciPy's linear algebra may use a thread per core without being faster: set the environment
    variable ``OMP_NUM_THREADS=1`` when several runs share a machine.

    The ``info`` of a start holds ``converged`` (``status > 0``), ``evaluations`` (residual
    computations, finite-difference ones included), ``iterations`` (Jacobian evaluations, one per
    iteration) and, when not converged, ``message``.

    A start on a bound is moved slightly inside it (by ``1e-3`` of the bounds' width, or of
    ``max(1, |bound|)`` when the other side is unbounded), where ``least_squares`` would stall. A
    start where ``least_squares`` raises because the residuals become non-finite ends there: the
    best point evaluated (linear loss) or a failed start (robust loss).

    See Also:
        - [ScipyMinimize][SRToolkit.evaluation.parameter_estimator.ScipyMinimize]: minimises the
          objective directly.
        - [LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt]: the
          default estimator; plain least squares, on one thread.
    """

    name = "least_squares"
    _reads = "least_squares"

    def prepare(self) -> None:
        """Read the ``least_squares`` section."""
        self._section = self.settings.get(LeastSquaresSettings)

    def fit_one(self, problem: FitProblem, x0: np.ndarray, rng: np.random.Generator) -> StartResult:
        """Run ``least_squares`` from ``x0``: the best point evaluated (linear loss) or the final one (robust)."""
        best = BestPoint(problem)
        evaluations = 0

        def residuals(c: np.ndarray) -> np.ndarray:
            nonlocal evaluations
            evaluations += 1
            r = problem.residuals(c)
            best.offer(c, float(np.sqrt(np.mean(r * r))))
            return r

        s = self._section
        lower, upper = problem.lower, problem.upper
        step = np.where(np.isfinite(upper - lower), 1e-3 * (upper - lower), 1e-3 * np.maximum(1.0, np.abs(x0)))
        x0 = np.where(x0 <= lower, lower + step, np.where(x0 >= upper, upper - step, x0))
        with np.errstate(all="ignore"):
            if not np.all(np.isfinite(residuals(x0))):
                failed = {"converged": False, "evaluations": 1, "iterations": 0, "message": "Not finite at x0."}
                return StartResult(x0, np.nan, failed)
            try:
                res = least_squares(
                    residuals,
                    x0,
                    bounds=(lower, upper),
                    method=s.method,
                    ftol=s.ftol,
                    xtol=s.xtol,
                    gtol=s.gtol,
                    max_nfev=s.max_nfev,
                    loss=s.loss,
                    f_scale=s.f_scale,
                )
            except ValueError as error:  # the residuals became non-finite during the fit
                stopped = {"converged": False, "evaluations": evaluations, "iterations": 0, "message": str(error)}
                if s.loss == "linear":
                    return StartResult(x0 if best.x is None else best.x, best.value, stopped)
                return StartResult(x0, np.nan, stopped)
        info: dict[str, Any] = {
            "converged": bool(res.status > 0),
            "evaluations": evaluations,
            "iterations": int(res.njev or 0),
        }
        if res.status <= 0:
            info["message"] = str(res.message)
        if s.loss == "linear":
            # The RMSE of the residuals orders points as their sum of squares does; inf if none was finite.
            return StartResult(res.x if best.x is None else best.x, best.value, info)
        # BestPoint ranks by RMSE, which a robust loss does not minimise: keep that loss's optimum;
        # a start that ends where the residuals are undefined fails.
        defined = bool(np.all(np.isfinite(res.fun))) and problem.in_bounds(res.x)
        return StartResult(res.x, float(res.cost) if defined else np.nan, info)


_ESTIMATOR_ALIASES: dict[str, type[ParameterEstimator]] = {
    LevenbergMarquardt.name: LevenbergMarquardt,
    ThoroughLevenbergMarquardt.name: ThoroughLevenbergMarquardt,
    ScipyMinimize.name: ScipyMinimize,
    ScipyLeastSquares.name: ScipyLeastSquares,
}


def estimator_class(spec: str) -> type[ParameterEstimator]:
    """Return the estimator class that ``spec`` (the ``estimation.estimator_class`` setting) names.

    Args:
        spec: A built-in alias (``"levenberg_marquardt"``, ``"thorough"``, ``"minimize"`` or
            ``"least_squares"``), or the ``"module.ClassName"`` import path of a
            [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator]
            subclass.

    Returns:
        The class, to construct with the data.

    Raises:
        ValueError: If ``spec`` is a name without a dot that is not an alias.
        TypeError: If ``spec`` is not a string, or its import path names something that is not a
            ``ParameterEstimator`` subclass.
        ImportError: If the import path's module cannot be imported or has no such attribute.

    See Also:
        - [EstimationSettings][SRToolkit.utils.settings.EstimationSettings]: the
          ``estimator_class`` setting.
        - [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator]: the
          base class to subclass.

    Examples:
        >>> estimator_class("least_squares").__name__
        'ScipyLeastSquares'
    """
    if not isinstance(spec, str):
        raise TypeError(f"[estimator_class] estimator must be a string, got {type(spec).__name__}.")
    if spec in _ESTIMATOR_ALIASES:
        return _ESTIMATOR_ALIASES[spec]
    if "." in spec:
        return _import_class(spec, "parameter estimator", ParameterEstimator)
    raise ValueError(
        f"estimator '{spec}' is not supported: use one of {sorted(_ESTIMATOR_ALIASES)} "
        "or the import path of a ParameterEstimator."
    )
