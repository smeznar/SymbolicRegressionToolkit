"""Settings of an evaluation run: how expressions are evaluated, fitted and ranked.

A [Settings][SRToolkit.utils.settings.Settings] object holds named **sections**, one per
component that reads them. Each section is a frozen dataclass, a subclass of
[SettingsSection][SRToolkit.utils.settings.SettingsSection], with its defaults and validation;
its class attribute ``name`` is its key in ``Settings``. The built-in sections are:

| Section | Class | Read by |
|---|---|---|
| ``evaluator`` | [EvaluatorSettings][SRToolkit.utils.settings.EvaluatorSettings] | the evaluator |
| ``estimation`` | [EstimationSettings][SRToolkit.utils.settings.EstimationSettings] | every parameter estimator |
| ``levenberg_marquardt`` | [LevenbergMarquardtSettings][SRToolkit.utils.settings.LevenbergMarquardtSettings] | ``LevenbergMarquardt`` (default estimator) |
| ``minimize`` | [MinimizeSettings][SRToolkit.utils.settings.MinimizeSettings] | ``ScipyMinimize`` |
| ``least_squares`` | [LeastSquaresSettings][SRToolkit.utils.settings.LeastSquaresSettings] | ``ScipyLeastSquares`` |
| ``rmse`` | [RMSESettings][SRToolkit.utils.settings.RMSESettings] | RMSE ranking |
| ``bed`` | [BEDSettings][SRToolkit.utils.settings.BEDSettings] | BED ranking |
| ``holdout`` | [HoldoutSettings][SRToolkit.utils.settings.HoldoutSettings] | test-split scoring after each run |
| ``refit`` | [RefitSettings][SRToolkit.utils.settings.RefitSettings] | refitting the best expressions after each run |

A section that is not given holds its defaults, so ``Settings()`` is the default run. Each
component reads only its own sections, so one ``Settings`` can configure several rankings at once.
A custom ranking or estimator adds its own section under its own name and reads it itself. Facts
about the task (constant bounds, samplers, ...) are not settings but
[BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge].

Limits follow the library's convention: a count (``max_consecutive_skips``, ``max_constants``,
``max_expr_length``) is unlimited when negative (``num_points_sampled``: every row of ``X``), and
a time limit (``simplify_max_time``) when ``None``. The simplifier's effort limits are always
finite. Where a field must be an int, numpy integers are accepted but bools are not.

Only the fields that differ from their defaults are saved (``to_dict``), and two ``Settings`` are
equal when their saved forms are.

Examples:
    >>> settings = Settings(estimation={"num_starts": 5}, evaluator=EvaluatorSettings(simplify_expr=True))
    >>> settings.estimation.num_starts, settings.estimation.estimator_class
    (5, 'levenberg_marquardt')
    >>> settings.replace(estimation={"estimator_class": "minimize"}).estimation.num_starts
    5
    >>> settings.to_dict()["sections"]["estimation"]
    {'num_starts': 5}

    A custom section:

    >>> from dataclasses import dataclass
    >>> @dataclass(frozen=True, eq=False)
    ... class MyRankingSettings(SettingsSection):
    ...     name = "my_ranking"
    ...     alpha: float = 0.5
    >>> Settings(my_ranking=MyRankingSettings(alpha=0.3)).get(MyRankingSettings).alpha
    0.3
"""

from __future__ import annotations

import dataclasses
import json
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, Self

import numpy as np

from SRToolkit.bundle._relocate import _auto_bind, _import_class
from SRToolkit.utils.expression_simplifier import DefaultRules, SimplificationRules, _check_fold_mode
from SRToolkit.utils.measures import REGRESSION_METRICS
from SRToolkit.utils.serialization import from_json_safe, to_json_safe


def _check_int(value: Any, name: str, minimum: int | None = None) -> int:
    # value as an int if it is an int or numpy integer (bool rejected), else TypeError; ValueError
    # if it is below minimum.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"[Settings] {name} must be an int, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"[Settings] {name} must be at least {minimum}, got {value!r}.")
    return int(value)


def _check_positive_real(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"[Settings] {name} must be a number, got {value!r}.")
    if not 0 < float(value) < math.inf:
        raise ValueError(f"[Settings] {name} must be positive and finite, got {value!r}.")


def _check_choice(value: Any, choices: tuple[str, ...], name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"[Settings] {name} must be a str, got {value!r}.")
    if value not in choices:
        raise ValueError(f"[Settings] {name} must be one of {list(choices)}, got {value!r}.")


def _check_scope(scope: Any, name: str) -> str | tuple[str, ...]:
    # A scope of the result augmenters: one of the names below, or several as a non-empty list or tuple.
    names = tuple(scope) if isinstance(scope, (list, tuple)) else (scope,)
    if not all(isinstance(n, str) for n in names):
        raise TypeError(f"{name} must be a str or a list of them, got {scope!r}.")
    if not names or any(n not in ("best", "top", "pareto", "all") for n in names):
        raise ValueError(f"{name} must be 'best', 'top', 'pareto', 'all' or a list of them, got {scope!r}.")
    return names if isinstance(scope, (list, tuple)) else scope


class SettingsSection:
    """Base class of a settings section.

    A subclass is a ``@dataclass(frozen=True, eq=False)`` with a default for every field and sets
    ``name``.
    It validates its fields in ``__post_init__``, raising ``TypeError`` for a value of the wrong
    type and ``ValueError`` for one out of range or not one of the allowed values, with a message
    naming ``<name>.<field>``. Field values must be saveable (see
    [serialization][SRToolkit.utils.serialization]), which is checked when the section is put in a
    [Settings][SRToolkit.utils.settings.Settings]; a field holding an object with ``to_dict`` /
    ``from_dict`` declares that class as ``field(metadata={"codec": cls})``.

    Two sections are equal when they have the same class and the same ``to_dict()`` (hence
    ``eq=False``).

    Attributes:
        name: The section's key in [Settings][SRToolkit.utils.settings.Settings] (class
            attribute).

    See Also:
        - [Settings.get][SRToolkit.utils.settings.Settings.get]: how a ranking reads its section.
    """

    name: ClassVar[str] = ""

    def __eq__(self, other: object) -> bool:
        return type(other) is type(self) and other.to_dict() == self.to_dict()  # type: ignore[attr-defined]

    __hash__ = None  # type: ignore[assignment]

    def _encode(self, f: dataclasses.Field, value: Any) -> Any:
        codec = f.metadata.get("codec")
        if codec is not None and value is not None:
            return value.to_dict()
        return to_json_safe(value, f"{self.name}.{f.name}")

    def changed(self) -> dict[str, Any]:
        """Return the fields whose saved form differs from their default's, as ``{field: value}``."""
        result = {}
        for f in dataclasses.fields(self):  # type: ignore[arg-type]
            value = getattr(self, f.name)
            if f.default is not dataclasses.MISSING:
                default = f.default
            else:
                assert f.default_factory is not dataclasses.MISSING  # every settings field has a default
                default = f.default_factory()
            encoded = json.dumps(self._encode(f, value), sort_keys=True)
            if encoded != json.dumps(self._encode(f, default), sort_keys=True):
                result[f.name] = value
        return result

    def to_dict(self) -> dict[str, Any]:
        """Return the changed fields (see ``changed``) in their saved, JSON-compatible form.

        A field with a codec is saved through its value's ``to_dict``.
        """
        fields = {f.name: f for f in dataclasses.fields(self)}  # type: ignore[arg-type]
        return {k: self._encode(fields[k], v) for k, v in self.changed().items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Build the section from the output of ``to_dict``.

        Args:
            data: Saved field values by field name; missing fields take their defaults.

        Returns:
            The section.

        Raises:
            TypeError: If ``data`` names a field the section does not have, or a value has the
                wrong type.
            ValueError: If a value is out of range.
        """
        fields = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
        unknown = sorted(set(data) - set(fields))
        if unknown:
            raise TypeError(f"[Settings] Section {cls.name!r} has no field(s) {unknown}.")
        values = {}
        for k, v in data.items():
            codec = fields[k].metadata.get("codec")
            values[k] = codec.from_dict(v) if codec is not None and v is not None else from_json_safe(v)
        return cls(**values)


@dataclass(frozen=True, eq=False)
class EvaluatorSettings(SettingsSection):
    """Settings of the evaluator: the stored form of expressions, limits and seeding.

    The ``simplify_*`` fields are the arguments of
    [simplify][SRToolkit.utils.expression_simplifier.simplify] without the prefix, and take
    effect only with ``simplify_expr``. How the stored form is built is described in the
    [evaluator module][SRToolkit.evaluation.evaluator].

    Attributes:
        simplify_expr: Simplify every expression the evaluator scores or looks up, and score and
            store the simplified form. Slower. Default ``False``.
        canonicalise_constants: Apply [canonicalise][SRToolkit.utils.expression.canonicalise] to
            every expression after simplifying and folding, so ``C_1*X_0 + C_1`` after
            ``C_0*X_0 + C_0`` is a cache hit. Default ``False``.
        fold_constants: ``mode`` of [fold][SRToolkit.utils.expression_simplifier.fold]
            (``"none"``, ``"default"`` or ``"keep"``) for every expression scored or looked up;
            the folded form is a different hypothesis. Default ``"none"``.
        simplify_rules: Rewrite rules. Default: the built-in
            [DefaultRules][SRToolkit.utils.expression_simplifier.DefaultRules].
        simplify_max_iterations: Maximum number of rewrite steps, a non-negative int. Default
            ``30``.
        simplify_max_nodes: E-graph growth limit (see ``simplify``'s ``max_nodes``), a
            non-negative int. Default ``10_000``.
        simplify_max_time: Time limit in seconds, a positive number, or ``None`` for none. With a
            time limit, what is scored can depend on the machine. Default ``None``.
        simplify_fold_aware: ``False`` is faster and folds less; acts only when ``simplify_expr``
            is set and ``fold_constants`` is not ``"none"``. Default ``True``.
        max_consecutive_skips: Evaluation stops with the reason ``"max_consecutive_skips"`` after
            this many expressions in a row that used none of the budget, usually skips (see
            [Stopping][SRToolkit.evaluation.evaluator]); nonzero, negative for no limit. Default
            ``10000``.
        max_constants: Shorthand for the required constraint
            [MaxConstants][SRToolkit.utils.expression_constraints.MaxConstants]; negative for no
            limit. Default ``8``.
        max_expr_length: Shorthand for the required constraint
            [MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize] (symbols in the
            expression, without brackets); negative for no limit. Default ``-1``.
        backend: How expressions are compiled, by every ranking and the parameter estimator:
            ``"stack"`` (Cython stack machine), ``"codegen"`` (generated NumPy source) or
            ``"stack_py"`` (pure-Python stack machine, faster with many custom symbols).
            Default ``"stack"``.
        ranking_seed: Seed of the ranking's randomness (BED's sampling, the fits' starting
            points), a non-negative int; ``None`` uses the evaluator's seed.
            [Dataset.create_evaluator][SRToolkit.dataset.dataset.Dataset.create_evaluator]
            sets it to the dataset's seed unless the dataset resamples its objective each run.
            Default ``None``.

    Raises:
        TypeError: If a field has the wrong type.
        ValueError: If a field is out of range or not one of its values (e.g.
            ``max_consecutive_skips=0``); the message names the field.

    See Also:
        - [simplify][SRToolkit.utils.expression_simplifier.simplify]: what the ``simplify_*``
          fields configure.
    """

    name: ClassVar[str] = "evaluator"

    simplify_expr: bool = False
    canonicalise_constants: bool = False
    fold_constants: Literal["none", "default", "keep"] = "none"
    simplify_rules: SimplificationRules = field(default_factory=DefaultRules, metadata={"codec": SimplificationRules})
    simplify_max_iterations: int = 30
    simplify_max_nodes: int = 10_000
    simplify_max_time: float | None = None
    simplify_fold_aware: bool = True
    max_consecutive_skips: int = 10000
    max_constants: int = 8
    max_expr_length: int = -1
    backend: Literal["stack", "codegen", "stack_py"] = "stack"
    ranking_seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("simplify_expr", "canonicalise_constants", "simplify_fold_aware"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"[Settings] evaluator.{name} must be a bool, got {getattr(self, name)!r}.")
        if not isinstance(self.simplify_rules, SimplificationRules):
            raise TypeError(
                f"[Settings] evaluator.simplify_rules must be a SimplificationRules, got {self.simplify_rules!r}."
            )
        if self.simplify_max_time is not None:
            _check_positive_real(self.simplify_max_time, "evaluator.simplify_max_time")
        _check_fold_mode(self.fold_constants, "[Settings] evaluator.fold_constants")
        _check_choice(self.backend, ("stack", "codegen", "stack_py"), "evaluator.backend")
        skips = _check_int(self.max_consecutive_skips, "evaluator.max_consecutive_skips")
        if skips == 0:
            raise ValueError("[Settings] evaluator.max_consecutive_skips must be positive, or negative for no limit.")
        values = {
            "simplify_max_iterations": _check_int(self.simplify_max_iterations, "evaluator.simplify_max_iterations", 0),
            "simplify_max_nodes": _check_int(self.simplify_max_nodes, "evaluator.simplify_max_nodes", 0),
            "max_consecutive_skips": skips,
            "max_constants": _check_int(self.max_constants, "evaluator.max_constants"),
            "max_expr_length": _check_int(self.max_expr_length, "evaluator.max_expr_length"),
        }
        if self.ranking_seed is not None:
            values["ranking_seed"] = _check_int(self.ranking_seed, "evaluator.ranking_seed", 0)
        for k, v in values.items():
            object.__setattr__(self, k, v)


# The methods of scipy.optimize.minimize that need no Jacobian (the parameter estimator passes
# none) and take bounds, by their lowercase name (scipy ignores letter case).
_MINIMIZE_METHODS = {
    name.lower(): name
    for name in (
        "Nelder-Mead", "Powell", "L-BFGS-B", "TNC", "COBYLA", "COBYQA", "SLSQP", "trust-constr",
    )
}  # fmt: skip

# The aliases of the built-in estimators (the keys of parameter_estimator's alias table).
_ESTIMATOR_ALIASES = ("levenberg_marquardt", "thorough", "minimize", "least_squares")


@dataclass(frozen=True, eq=False)
class EstimationSettings(SettingsSection):
    """Settings of every [parameter estimator][SRToolkit.evaluation.parameter_estimator].

    Attributes:
        estimator_class: The estimator that fits constants: ``"levenberg_marquardt"`` (default),
            ``"thorough"``, ``"minimize"``, ``"least_squares"`` or the ``"module.ClassName"``
            import path of a
            [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator]
            subclass, imported when the estimator is used. Each built-in estimator reads the section
            named like its alias, except ``"thorough"``, which reads ``levenberg_marquardt``.
            Changing a section the estimator does not read has no effect, and creating the estimator
            warns about it.
        num_starts: How many starts each fit runs at most, a positive int, or ``None`` (default) for
            the estimator's own number: 400 for ``"thorough"``, 2 for the other built-in ones. More
            starts help when the error is undefined in parts of the constants' range (e.g.
            ``sqrt(C - X_0)`` for ``C`` below the data); each fit costs up to about ``num_starts``
            times as much. How the best start is chosen and seeded: see the
            [module][SRToolkit.evaluation.parameter_estimator].

    Raises:
        TypeError: If ``estimator_class`` is not a string or ``num_starts`` is neither an int nor
            ``None``.
        ValueError: If ``estimator_class`` is neither a built-in alias nor an import path, or
            ``num_starts`` is below 1.

    See Also:
        - [LevenbergMarquardtSettings][SRToolkit.utils.settings.LevenbergMarquardtSettings]: the
          settings of ``"levenberg_marquardt"`` and ``"thorough"``.
        - [MinimizeSettings][SRToolkit.utils.settings.MinimizeSettings]: the settings of
          ``"minimize"``.
        - [LeastSquaresSettings][SRToolkit.utils.settings.LeastSquaresSettings]: the settings of
          ``"least_squares"``.
    """

    name: ClassVar[str] = "estimation"

    estimator_class: str = "levenberg_marquardt"
    num_starts: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.estimator_class, str):
            raise TypeError(f"[Settings] estimation.estimator_class must be a string, got {self.estimator_class!r}.")
        if self.estimator_class not in _ESTIMATOR_ALIASES and "." not in self.estimator_class:
            raise ValueError(
                f"[Settings] estimation.estimator_class must be one of {list(_ESTIMATOR_ALIASES)} or the import "
                f"path of a ParameterEstimator, got {self.estimator_class!r}."
            )
        if self.num_starts is not None:
            object.__setattr__(self, "num_starts", _check_int(self.num_starts, "estimation.num_starts", 1))


@dataclass(frozen=True, eq=False)
class LevenbergMarquardtSettings(SettingsSection):
    """Settings of [LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt], the default.

    [ThoroughLevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.ThoroughLevenbergMarquardt]
    reads them too.

    Attributes:
        ftol: Stop when a step lowers the sum of squared residuals by at most this fraction, a
            positive finite number. Default ``1e-3``.
        xtol: Stop when a step changes every constant by at most this fraction of its value, a
            positive finite number. Default ``1e-8``.
        max_steps: Maximum steps tried per fit, a positive int; a start is one fit, or up to three
            for ``"thorough"``. Default ``100``.
        screening_points: How many points each start is chosen from (the best one is used), a
            positive int; ``1`` turns this screening off. Default ``50``.
        screening_rows: How many evenly spaced rows of the data the points are compared on, a
            positive int; negative uses every row. Default ``200``.

    Raises:
        TypeError: If ``ftol`` / ``xtol`` is not a number or another field is not an int.
        ValueError: If ``ftol`` / ``xtol`` is not positive and finite, ``max_steps`` or
            ``screening_points`` is below 1, or ``screening_rows`` is ``0``.

    See Also:
        - [EstimationSettings][SRToolkit.utils.settings.EstimationSettings]: the estimator and
          the number of starts per fit.
    """

    name: ClassVar[str] = "levenberg_marquardt"

    ftol: float = 1e-3
    xtol: float = 1e-8
    max_steps: int = 100
    screening_points: int = 50
    screening_rows: int = 200

    def __post_init__(self) -> None:
        for name in ("ftol", "xtol"):
            _check_positive_real(getattr(self, name), f"{self.name}.{name}")
        for name in ("max_steps", "screening_points"):
            object.__setattr__(self, name, _check_int(getattr(self, name), f"{self.name}.{name}", 1))
        rows = _check_int(self.screening_rows, f"{self.name}.screening_rows")
        if rows == 0:
            raise ValueError(
                f"[Settings] {self.name}.screening_rows must be positive, or negative for all rows, got 0."
            )
        object.__setattr__(self, "screening_rows", rows)


@dataclass(frozen=True, eq=False)
class MinimizeSettings(SettingsSection):
    """Settings of [ScipyMinimize][SRToolkit.evaluation.parameter_estimator.ScipyMinimize].

    Used only when ``estimation.estimator_class`` is ``"minimize"``, which is not the default.

    Attributes:
        method: A ``scipy.optimize.minimize`` method that needs no Jacobian and takes bounds:
            Nelder-Mead, Powell, L-BFGS-B, TNC, COBYLA, COBYQA, SLSQP or trust-constr, in any letter
            case; stored in SciPy's spelling (``"l-bfgs-b"`` becomes ``"L-BFGS-B"``). Default
            ``"L-BFGS-B"``.
        tol: Termination tolerance passed to ``scipy.optimize.minimize`` as ``tol``, a positive
            finite number. Default ``1e-6``.
        gtol: Gradient-norm tolerance (``options["gtol"]``), a positive finite number, passed only
            to the methods that take it: L-BFGS-B, TNC and trust-constr. Default
            ``1e-3``.
        max_iter: Maximum optimizer iterations (``options["maxiter"]``), a non-negative int. For
            TNC, which has no iteration limit, it caps function evaluations instead (passed as
            ``options["maxfun"]``, finite-difference evaluations included). Default ``100``.

    Raises:
        TypeError: If ``method`` is not a string, ``tol`` / ``gtol`` is not a number or
            ``max_iter`` is not an int.
        ValueError: If ``method`` is not one of the methods above, ``tol`` / ``gtol`` is not
            positive and finite or ``max_iter`` is negative.

    See Also:
        - [EstimationSettings][SRToolkit.utils.settings.EstimationSettings]: the estimator and
          the number of starts per fit.
    """

    name: ClassVar[str] = "minimize"

    method: str = "L-BFGS-B"
    tol: float = 1e-6
    gtol: float = 1e-3
    max_iter: int = 100

    def __post_init__(self) -> None:
        if not isinstance(self.method, str):
            raise TypeError(f"[Settings] minimize.method must be a string, got {self.method!r}.")
        if self.method.lower() not in _MINIMIZE_METHODS:
            raise ValueError(
                f"[Settings] minimize.method must be one of {sorted(_MINIMIZE_METHODS.values())} "
                f"(methods that need a Jacobian or ignore bounds are not supported), got {self.method!r}."
            )
        object.__setattr__(self, "method", _MINIMIZE_METHODS[self.method.lower()])
        _check_positive_real(self.tol, "minimize.tol")
        _check_positive_real(self.gtol, "minimize.gtol")
        object.__setattr__(self, "max_iter", _check_int(self.max_iter, "minimize.max_iter", 0))


@dataclass(frozen=True, eq=False)
class LeastSquaresSettings(SettingsSection):
    """Settings of [ScipyLeastSquares][SRToolkit.evaluation.parameter_estimator.ScipyLeastSquares].

    The options are passed to ``scipy.optimize.least_squares`` unchanged; the defaults are this library's.

    Used only when ``estimation.estimator_class`` is ``"least_squares"``, which is not the default.

    Attributes:
        method: ``"trf"`` (default) or ``"dogbox"`` (``"lm"`` is not supported: it takes no bounds).
        ftol: Tolerance on the change of the cost, a positive finite number. Default ``1e-8``.
        xtol: Tolerance on the change of the parameters, a positive finite number. Default
            ``1e-8``.
        gtol: Tolerance on the gradient norm, a positive finite number. Default ``1e-8``.
        max_nfev: Maximum residual evaluations, finite-difference ones not counted, a positive int.
            Default ``100``.
        loss: ``"linear"`` (default, least squares), ``"soft_l1"``, ``"huber"``, ``"cauchy"`` or
            ``"arctan"``. A robust loss changes the fit; the reported score is still the objective
            (the RMSE for ``RMSERanking``).
        f_scale: Residual scale of a robust loss (no effect with ``"linear"``), a positive finite
            number. Default ``1.0``.

    Raises:
        TypeError: If ``method`` / ``loss`` is not a string, a tolerance or ``f_scale`` is not a
            number or ``max_nfev`` is not an int.
        ValueError: If ``method`` / ``loss`` is not one of the values above, a tolerance or
            ``f_scale`` is not positive and finite or ``max_nfev`` is below 1.

    See Also:
        - [EstimationSettings][SRToolkit.utils.settings.EstimationSettings]: the estimator and
          the number of starts per fit.
    """

    name: ClassVar[str] = "least_squares"

    method: str = "trf"
    ftol: float = 1e-8
    xtol: float = 1e-8
    gtol: float = 1e-8
    max_nfev: int = 100
    loss: str = "linear"
    f_scale: float = 1.0

    def __post_init__(self) -> None:
        _check_choice(self.method, ("trf", "dogbox"), "least_squares.method")
        for name in ("ftol", "xtol", "gtol", "f_scale"):
            _check_positive_real(getattr(self, name), f"least_squares.{name}")
        object.__setattr__(self, "max_nfev", _check_int(self.max_nfev, "least_squares.max_nfev", 1))
        _check_choice(self.loss, ("linear", "soft_l1", "huber", "cauchy", "arctan"), "least_squares.loss")


@dataclass(frozen=True, eq=False)
class RMSESettings(SettingsSection):
    """Settings of [RMSERanking][SRToolkit.evaluation.ranking.RMSERanking]; none yet.

    Constants are fitted by the estimator of the ``estimation`` section.
    """

    name: ClassVar[str] = "rmse"


@dataclass(frozen=True, eq=False)
class BEDSettings(SettingsSection):
    """Settings of [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking].

    Attributes:
        num_points_sampled: Number of points at which behaviours are compared (drawn from the
            samplers or subsampled from the rows of ``X``, see
            [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking]), a positive int; negative uses
            every row of ``X``. Default ``64``.
        num_consts_sampled: Number of constant vectors sampled per expression, a positive int.
            Default ``32``.
        bed_gt: Precomputed target behaviour, array_like of shape ``(len(X), num_consts_sampled)``
            with one row per row of ``X`` (``num_points_sampled`` then picks rows of it), or
            ``None`` to compute it from the ground truth or ``y``. Default ``None``.

    Raises:
        TypeError: If ``num_points_sampled`` / ``num_consts_sampled`` is not an int, or ``bed_gt``
            is not numeric.
        ValueError: If ``num_points_sampled`` is ``0``, ``num_consts_sampled`` is not positive,
            or ``bed_gt`` is not 2-D with ``num_consts_sampled`` columns.

    See Also:
        - [bed][SRToolkit.utils.measures.bed]: the measure itself.
    """

    name: ClassVar[str] = "bed"

    num_points_sampled: int = 64
    num_consts_sampled: int = 32
    bed_gt: np.ndarray | None = None

    def __post_init__(self) -> None:
        points = _check_int(self.num_points_sampled, "bed.num_points_sampled")
        if points == 0:
            raise ValueError("[Settings] bed.num_points_sampled must be positive, or negative for every row of X.")
        consts = _check_int(self.num_consts_sampled, "bed.num_consts_sampled", 1)
        object.__setattr__(self, "num_points_sampled", points)
        object.__setattr__(self, "num_consts_sampled", consts)
        if self.bed_gt is not None:
            bed_gt = np.array(self.bed_gt)  # a copy, read-only below
            if not np.issubdtype(bed_gt.dtype, np.number):
                raise TypeError(f"[Settings] bed.bed_gt must be numeric, got dtype {bed_gt.dtype}.")
            if bed_gt.ndim != 2 or bed_gt.shape[1] != consts:
                raise ValueError(
                    f"[Settings] bed.bed_gt must be a 2-D array with num_consts_sampled ({consts}) columns, "
                    f"got shape {bed_gt.shape}."
                )
            bed_gt.flags.writeable = False
            object.__setattr__(self, "bed_gt", bed_gt)


@dataclass(frozen=True, eq=False)
class HoldoutSettings(SettingsSection):
    """How a dataset's test split is scored after each finished run.

    [Dataset.evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach],
    [Dataset.extend_run][SRToolkit.dataset.dataset.Dataset.extend_run] and the jobs of an
    [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid] add the score to every
    finished run of a dataset with a ``test`` split, with the
    [HoldoutMetric][SRToolkit.evaluation.result_augmentation.HoldoutMetric] that
    [Dataset.holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric] builds. Scoring comes
    after the refit (see [RefitSettings][SRToolkit.utils.settings.RefitSettings]) and uses its
    constants; it never fits constants on the test split, so with a built-in ``metric`` a model
    whose constants were not fitted (e.g. from BED, not refitted) gets ``nan``. If the score cannot
    be set up (e.g. the metric needs targets and the test split has none), the run warns
    (``UserWarning``) and stays unscored. Changing this section does not block resuming or extending
    a run.

    Attributes:
        enabled: Score the test split after each finished run. Default ``True``.
        metric: A built-in metric name (``"rmse"``, ``"r2"``, ``"nrmse"``, ``"mae"``, ``"mse"``),
            or ``None`` to follow the dataset's ranking (see
            [Dataset.holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]). Default
            ``None``.
        scope: Which models get a value: ``"best"``, ``"top"``, ``"pareto"``, ``"all"`` or a list
            of them (see [result_augmentation][SRToolkit.evaluation.result_augmentation]). Default
            ``("top", "pareto")``.

    Raises:
        TypeError: If ``enabled`` is not a bool, or ``metric`` / ``scope`` has the wrong type.
        ValueError: If ``metric`` or ``scope`` is not one of its values.

    See Also:
        - [Dataset.holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]: score a
          result by hand with other options.
    """

    name: ClassVar[str] = "holdout"

    enabled: bool = True
    metric: str | None = None
    scope: str | Sequence[str] = ("top", "pareto")

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"[Settings] holdout.enabled must be a bool, got {self.enabled!r}.")
        if self.metric is not None:
            _check_choice(self.metric, tuple(REGRESSION_METRICS), "holdout.metric")
        object.__setattr__(self, "scope", _check_scope(self.scope, "[Settings] holdout.scope"))


class _RefitSteps(tuple):
    # The checked steps of RefitSettings, each {"expressions": int | None, "settings": Settings}.

    def __new__(cls, steps: Any) -> "_RefitSteps":
        if not isinstance(steps, (list, tuple)) or not all(isinstance(step, Mapping) for step in steps):
            raise TypeError(f"[Settings] refit.steps must be a list of dicts, got {steps!r}.")
        if not steps:
            raise ValueError("[Settings] refit.steps must not be empty; to turn refitting off, set refit.enabled.")
        checked = []
        for step in steps:
            message = f"[Settings] A step of refit.steps has 'settings' and optionally 'expressions', got {list(step)}."
            if not set(step) <= {"expressions", "settings"}:
                raise TypeError(message)
            if "settings" not in step:
                raise ValueError(message)
            if not isinstance(step["settings"], Settings):
                raise TypeError(f"[Settings] refit.steps: settings must be a Settings, got {step['settings']!r}.")
            expressions = step.get("expressions")
            if expressions is not None:
                expressions = _check_int(expressions, "refit.steps: expressions", 1)
            checked.append({"expressions": expressions, "settings": step["settings"]})
        return super().__new__(cls, checked)

    def to_dict(self) -> list[dict[str, Any]]:
        return [{**step, "settings": step["settings"].to_dict()} for step in self]

    @classmethod
    def from_dict(cls, data: list[dict[str, Any]]) -> "_RefitSteps":
        return cls([{**step, "settings": Settings.from_dict(step["settings"])} for step in data])


@dataclass(frozen=True, eq=False)
class RefitSettings(SettingsSection):
    """How a finished run's best expressions are refitted on its training data.

    After every finished run of a dataset with ``y``
    ([Dataset.evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach],
    ``extend_run`` and grid jobs), slower fits look for better constants. The results hold the new
    constants and errors, so the best expression and ``success`` can change (see
    [Reevaluation][SRToolkit.evaluation.evaluator]). With a ranking without targets (e.g. BED) only
    the constants change; with others, only the best expression of a successful run is refitted.

    By default this takes about 15 s per unsuccessful run with 1000 rows; ``enabled=False`` turns it
    off. The run's seed and fitting settings are not used, so all approaches are refitted alike. If a
    refit fails, the run warns (``UserWarning``) and is kept. Changing this section does not block
    resuming or extending a run.

    Attributes:
        enabled: Refit after each finished run. Default ``True``.
        scope: Which expressions to refit, if they have constants to fit: ``"best"``, ``"top"``,
            ``"pareto"``, ``"all"`` or a list of them (see
            [result_augmentation][SRToolkit.evaluation.result_augmentation]). Default ``("top", "pareto")``.
        steps: The refits, a non-empty list of dicts. Each takes the best expressions of ``scope``,
            ranked by the results of the step before. Keys of a step:

            - ``"settings"``: the [Settings][SRToolkit.utils.settings.Settings] of the fit. What they
              leave out holds the defaults, so name ``"thorough"`` to use that estimator.
            - ``"expressions"``: how many to refit at most, a positive int, or ``None`` (default) for
              all of ``scope``.

            Default ``None``: all of ``scope`` with 20 starts of ``"thorough"``, then the 10 best
            with all its starts (400).

    Raises:
        TypeError: If a field or an entry of a step has the wrong type, or a step has an unknown key.
        ValueError: If a field or an entry of a step is not one of its values or out of range, or a
            step has no ``"settings"``.

    See Also:
        - [Refit][SRToolkit.evaluation.result_augmentation.Refit]: refit any results by hand.

    Examples:
        >>> fit = Settings(estimation={"estimator_class": "thorough", "num_starts": 5})
        >>> settings = Settings(refit={"steps": [{"expressions": 50, "settings": fit}]})
        >>> settings.refit.steps[0]["settings"].estimation.num_starts
        5
    """

    name: ClassVar[str] = "refit"

    enabled: bool = True
    scope: str | Sequence[str] = ("top", "pareto")
    # The default is not spelled out: its Settings would hold a refit section with the same default.
    steps: Sequence[Mapping[str, Any]] | None = field(default=None, metadata={"codec": _RefitSteps})

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(f"[Settings] refit.enabled must be a bool, got {self.enabled!r}.")
        object.__setattr__(self, "scope", _check_scope(self.scope, "[Settings] refit.scope"))
        if self.steps is not None:
            object.__setattr__(self, "steps", _RefitSteps(self.steps))

    def _steps(self) -> Sequence[Mapping[str, Any]]:
        # The steps, with the default ones for None.
        if self.steps is not None:
            return self.steps
        return [
            {"expressions": None, "settings": Settings(estimation={"estimator_class": "thorough", "num_starts": 20})},
            {"expressions": 10, "settings": Settings(estimation={"estimator_class": "thorough"})},
        ]


_BUILT_IN: dict[str, type[SettingsSection]] = {
    "evaluator": EvaluatorSettings,
    "estimation": EstimationSettings,
    "minimize": MinimizeSettings,
    "least_squares": LeastSquaresSettings,
    "rmse": RMSESettings,
    "bed": BEDSettings,
    "holdout": HoldoutSettings,
    "levenberg_marquardt": LevenbergMarquardtSettings,
    "refit": RefitSettings,
}


def _as_section(name: str, value: Any, current: SettingsSection | None) -> SettingsSection:
    # The section stored under name: an instance as given (checked), or a dict of fields applied
    # to the current section (or the built-in defaults). Built-in names take exactly their class.
    if isinstance(value, SettingsSection):
        if type(value).name != name or (name in _BUILT_IN and type(value) is not _BUILT_IN[name]):
            raise ValueError(
                f"[Settings] Section {name!r} got a {type(value).__name__} (section {type(value).name!r})."
            )
        section = value
    elif isinstance(value, Mapping):
        if current is None:
            if name not in _BUILT_IN:
                raise ValueError(
                    f"[Settings] Unknown section {name!r}; give a custom section as an instance of its class."
                )
            current = _BUILT_IN[name]()
        section = dataclasses.replace(current, **value)  # type: ignore[type-var]
    else:
        raise TypeError(f"[Settings] Section {name!r} must be a SettingsSection or a dict, got {type(value).__name__}.")
    section.to_dict()  # TypeError now, rather than when saved, for a value that cannot be saved
    return section


class Settings:
    """The settings of a run, as named sections (see the [module][SRToolkit.utils.settings]).

    Immutable; change it with ``replace``. Two ``Settings`` are equal when their ``to_dict``
    forms are, so a value given at its default equals one left out. Custom section classes must
    be importable to copy, pickle or load the settings.

    Give a built-in section by keyword, as an instance of its class or a dict of fields applied
    over its defaults; a section given as ``None`` or not given holds its defaults.

    Args:
        evaluator: [EvaluatorSettings][SRToolkit.utils.settings.EvaluatorSettings] or a dict.
        estimation: [EstimationSettings][SRToolkit.utils.settings.EstimationSettings] or a dict.
        minimize: [MinimizeSettings][SRToolkit.utils.settings.MinimizeSettings] or a dict.
        least_squares: [LeastSquaresSettings][SRToolkit.utils.settings.LeastSquaresSettings] or a
            dict.
        rmse: [RMSESettings][SRToolkit.utils.settings.RMSESettings] or a dict.
        bed: [BEDSettings][SRToolkit.utils.settings.BEDSettings] or a dict.
        holdout: [HoldoutSettings][SRToolkit.utils.settings.HoldoutSettings] or a dict.
        levenberg_marquardt:
            [LevenbergMarquardtSettings][SRToolkit.utils.settings.LevenbergMarquardtSettings] or a dict.
        refit: [RefitSettings][SRToolkit.utils.settings.RefitSettings] or a dict.
        **custom: Custom sections, each an instance of its class under its ``name``.

    Raises:
        ValueError: If a section's key differs from its ``name``, a built-in key holds an instance
            of another class, a dict is given for a custom section, or a field is out of range.
        TypeError: If a section is neither a ``SettingsSection`` nor a dict, a dict names an
            unknown field, or a field value has the wrong type or cannot be saved.

    See Also:
        - [Evaluator][SRToolkit.evaluation.evaluator.Evaluator]: the main consumer.
        - [SettingsSection][SRToolkit.utils.settings.SettingsSection]: to add a custom section.
    """

    __slots__ = ("_sections",)
    _sections: dict[str, SettingsSection]

    def __init__(
        self,
        *,
        evaluator: EvaluatorSettings | Mapping[str, Any] | None = None,
        estimation: EstimationSettings | Mapping[str, Any] | None = None,
        minimize: MinimizeSettings | Mapping[str, Any] | None = None,
        least_squares: LeastSquaresSettings | Mapping[str, Any] | None = None,
        rmse: RMSESettings | Mapping[str, Any] | None = None,
        bed: BEDSettings | Mapping[str, Any] | None = None,
        holdout: HoldoutSettings | Mapping[str, Any] | None = None,
        levenberg_marquardt: LevenbergMarquardtSettings | Mapping[str, Any] | None = None,
        refit: RefitSettings | Mapping[str, Any] | None = None,
        **custom: SettingsSection,
    ) -> None:
        given = {
            "evaluator": evaluator,
            "estimation": estimation,
            "minimize": minimize,
            "least_squares": least_squares,
            "rmse": rmse,
            "bed": bed,
            "holdout": holdout,
            "levenberg_marquardt": levenberg_marquardt,
            "refit": refit,
            **custom,
        }
        sections = {name: _as_section(name, value, None) for name, value in given.items() if value is not None}
        for name, cls in _BUILT_IN.items():
            sections.setdefault(name, cls())
        object.__setattr__(self, "_sections", sections)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("Settings is immutable; use replace().")

    @property
    def evaluator(self) -> EvaluatorSettings:
        """The ``evaluator`` section."""
        return self._sections["evaluator"]  # type: ignore[return-value]

    @property
    def estimation(self) -> EstimationSettings:
        """The ``estimation`` section."""
        return self._sections["estimation"]  # type: ignore[return-value]

    @property
    def minimize(self) -> MinimizeSettings:
        """The ``minimize`` section."""
        return self._sections["minimize"]  # type: ignore[return-value]

    @property
    def least_squares(self) -> LeastSquaresSettings:
        """The ``least_squares`` section."""
        return self._sections["least_squares"]  # type: ignore[return-value]

    @property
    def rmse(self) -> RMSESettings:
        """The ``rmse`` section."""
        return self._sections["rmse"]  # type: ignore[return-value]

    @property
    def bed(self) -> BEDSettings:
        """The ``bed`` section."""
        return self._sections["bed"]  # type: ignore[return-value]

    @property
    def holdout(self) -> HoldoutSettings:
        """The ``holdout`` section."""
        return self._sections["holdout"]  # type: ignore[return-value]

    @property
    def levenberg_marquardt(self) -> LevenbergMarquardtSettings:
        """The ``levenberg_marquardt`` section."""
        return self._sections["levenberg_marquardt"]  # type: ignore[return-value]

    @property
    def refit(self) -> RefitSettings:
        """The ``refit`` section."""
        return self._sections["refit"]  # type: ignore[return-value]

    def get[S: SettingsSection](self, cls: type[S]) -> S:
        """Return the section stored under ``cls.name``, or ``cls()`` (its defaults) if there is none.

        Args:
            cls: The section class.

        Returns:
            The stored section, or ``cls()``.

        Raises:
            TypeError: If the section stored under ``cls.name`` is not a ``cls``.
        """
        section = self._sections.get(cls.name)
        if section is None:
            return cls()
        if not isinstance(section, cls):
            raise TypeError(f"[Settings] Section {cls.name!r} holds a {type(section).__name__}, not a {cls.__name__}.")
        return section

    def replace(self, **sections: SettingsSection | Mapping[str, Any]) -> Settings:
        """Return a copy with sections replaced or updated; ``self`` is unchanged.

        Args:
            **sections: Sections by name. An instance replaces the section; a dict of fields
                updates the current one (a custom section only if it is present). Reset a section
                with an instance of its defaults (``None`` is not accepted). Sections not named
                are kept.

        Returns:
            The new settings.

        Raises:
            ValueError: As for the constructor, or if a dict is given for an absent custom section.
            TypeError: As for the constructor, or if a value is ``None``.
        """
        new = dict(self._sections)
        for name, value in sections.items():
            new[name] = _as_section(name, value, new.get(name))
        result = Settings.__new__(Settings)
        object.__setattr__(result, "_sections", new)
        return result

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a JSON-compatible dict (arrays as serialization markers).

        Returns:
            ``{"format_version": 1, "sections": {name: fields}}`` with the changed fields of each
            section (see [changed][SRToolkit.utils.settings.SettingsSection.changed]); sections
            without changes are left out. The fields of a custom section also hold
            ``"section_class"``, its import path (``module.QualName``).
        """
        out: dict[str, Any] = {}
        for name, section in self._sections.items():
            fields = section.to_dict()
            if not fields:
                continue
            if name not in _BUILT_IN:
                fields = {"section_class": f"{type(section).__module__}.{type(section).__qualname__}", **fields}
            out[name] = fields
        return {"format_version": 1, "sections": out}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Settings:
        """Rebuild settings from the output of ``to_dict``.

        A dict with a top-level ``_bundle`` key is first bound with
        [bind_config][SRToolkit.bundle.bind_config], so custom section classes resolve to an
        installed ``.srtk`` bundle.

        Args:
            data: The output of [to_dict][SRToolkit.utils.settings.Settings.to_dict].

        Returns:
            The settings.

        Raises:
            ValueError: If ``format_version`` is not ``1`` or a section without
                ``"section_class"`` is not built in; as for the constructor.
            ImportError: If a ``"section_class"`` cannot be imported.
            TypeError: If ``data`` is malformed or a ``"section_class"`` is not a settings
                section; as for the constructor.
        """
        data = _auto_bind(dict(data))
        if data.get("format_version") != 1:
            raise ValueError(f"[Settings] Unsupported format_version: {data.get('format_version')!r}. Expected 1.")
        sections: dict[str, Any] = {}
        sections_data = data.get("sections", {})
        if not isinstance(sections_data, Mapping):
            raise TypeError(f"[Settings] 'sections' must be a dict, got {type(sections_data).__name__}.")
        for name, entry in sections_data.items():
            if not isinstance(entry, Mapping):
                raise TypeError(f"[Settings] Section {name!r} must be a dict, got {type(entry).__name__}.")
            entry = dict(entry)
            path = entry.pop("section_class", None)
            if path is not None:
                section_cls = _import_class(path, "settings section", SettingsSection)
            elif name in _BUILT_IN:
                section_cls = _BUILT_IN[name]
            else:
                raise ValueError(f"[Settings] Unknown section {name!r} without a section_class.")
            sections[name] = section_cls.from_dict(entry)
        return cls(**sections)

    def __reduce__(self) -> tuple[Any, ...]:
        # Copied and pickled through the saved form.
        return (Settings.from_dict, (self.to_dict(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Settings) and other.to_dict() == self.to_dict()

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        changed = {name: section.changed() for name, section in self._sections.items()}
        parts = [f"{name}={fields!r}" for name, fields in changed.items() if fields]
        return f"Settings({', '.join(parts)})"
