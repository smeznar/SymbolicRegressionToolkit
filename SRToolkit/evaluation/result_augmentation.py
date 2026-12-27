"""Ready-made result augmenters, which add post-hoc information to finished results.

- [ExpressionToLatex][SRToolkit.evaluation.result_augmentation.ExpressionToLatex]: LaTeX forms
  of the found expressions.
- [ExpressionSimplifier][SRToolkit.evaluation.result_augmentation.ExpressionSimplifier]:
  simplified forms of the found expressions.
- [Refit][SRToolkit.evaluation.result_augmentation.Refit]: the best expressions with constants
  fitted again, more thoroughly.
- [HoldoutMetric][SRToolkit.evaluation.result_augmentation.HoldoutMetric]: scores of the found
  models on held-out data.
- [ConstraintFilter][SRToolkit.evaluation.result_augmentation.ConstraintFilter]: the best models
  that satisfy given constraints.

Apply augmenters with [Results.augment][SRToolkit.evaluation.results.Results.augment]. Each one
stores its data under its ``name`` in the ``augmentations`` of the
[EvalResult][SRToolkit.utils.types.EvalResult] (data on the best expression) and of each
[ModelResult][SRToolkit.utils.types.ModelResult] in its ``scope``;
[print_results][SRToolkit.evaluation.results.Results.print_results] shows it. If ``name`` is
already used on the result or on a model in scope, the data goes under the first of ``name_1``,
``name_2``, ... that is free on all of them, so applying an augmenter again keeps the earlier entry.
The name is chosen per result: if only some results of a ``Results`` already use it, one
``augment`` call stores the data under different names in different results. Give the augmenter
its own ``name`` to avoid that. ``scope`` is one of these, or a list of several, which covers the
models of each:

- ``"best"``: only the best expression.
- ``"top"``: the best expression and each of the result's top models.
- ``"pareto"``: the best expression and each model on the result's
  [pareto_front][SRToolkit.utils.types.EvalResult.pareto_front].
- ``"all"``: the best expression and every evaluated model. The result must keep all its models
  (a search run with ``keep_all_models=True``); otherwise the augmenter is skipped with a warning.

A result without models gets an entry without the best-expression key (e.g. no ``best_value``).
Augmenters can be saved and loaded with ``to_dict`` / ``from_dict``, except a ``HoldoutMetric``
whose metric is not a built-in one. Custom augmenters need no registration: subclass
[ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter].

## Sorting models by an augmentation

The data of ``HoldoutMetric`` and ``ConstraintFilter`` can order the models of a result:
``result.top_models(5, by="HoldoutMetric")`` gives the five with the best held-out score, and
``by=["constraints", "HoldoutMetric"]`` puts those that satisfy the constraints first (see
[top_models][SRToolkit.utils.types.EvalResult.top_models]). Models without data, e.g. those outside
the augmenter's ``scope``, come after those with data. A model picked by its held-out score needs
other data for a fair estimate of its error, since the lowest of many scores is partly luck.

## Refitting the best expressions

A search fits the constants of every candidate quickly, so a right expression can end up with a bad
error because the fit missed its constants. A dataset with targets ``y`` therefore refits the best
expressions of every finished run and updates its results (see
[RefitSettings][SRToolkit.utils.settings.RefitSettings]). Use ``Refit`` for results that were not
refitted this way or to try another fit. Its error is the one the estimator reports on the training
data (the RMSE for the built-in ones), not the error of the run's ranking. The default is the slow
``"thorough"`` estimator
([ThoroughLevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.ThoroughLevenbergMarquardt]).

Like every augmenter, ``Refit`` only adds data: the errors, the best expression and ``success`` do
not change. The constants of a model are kept where the refit is not better.

## Scoring on held-out data

``HoldoutMetric`` scores each model in one of three ways:

- **A built-in metric** (``"rmse"``, ``"r2"``, ``"nrmse"``, ``"mae"``, ``"mse"``) **or a callable**
  ``metric(predict, X, y) -> float``: the model is evaluated on the held-out ``X`` with its
  fitted constants (those of the last ``Refit``, if one was applied) and compared with the held-out
  ``y``. This measures how well the fitted model generalises. A
  model without fitted constants (e.g. from a BED search that was not refitted) is first fitted on
  the held-out data.
- **The same with** ``refit_constants=True``: every model's constants are fitted on the held-out
  data, which measures how well the expression's form fits new data. The values are marked as
  refit.
- **A** [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction]: the ranking is set up on
  the held-out data and scores each model, e.g. BED on the held-out ``X``.

Fits and ranking setups follow the augmenter's ``background_knowledge`` and ``settings``, not the
search's: e.g. a constant without a spec takes the background knowledge's ``default_constant``,
not [EvalResult.default_constant][SRToolkit.utils.types.EvalResult]. To score a dataset's test
split as its search did, use
[Dataset.holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]; a dataset with a
``test`` split is also scored automatically (see
[HoldoutSettings][SRToolkit.utils.settings.HoldoutSettings]). Models the search could not score
(a [status][SRToolkit.utils.types.Status] other than ``"ok"``) get ``nan``; a model that fails on
the held-out data (an error, or a value that is not finite) gets ``nan`` and a warning.
"""

import copy
import dataclasses
import hashlib
import numbers
import os
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from SRToolkit.evaluation.evaluator import _failed_checks, _metric_function, evaluate_metric
from SRToolkit.evaluation.parameter_estimator import (
    FIT_METRICS,
    ParameterEstimator,
    estimator_class,
)
from SRToolkit.evaluation.ranking import RankingFunction
from SRToolkit.evaluation.results import ResultAugmenter
from SRToolkit.utils import SymbolLibrary, simplify
from SRToolkit.utils.expression import Expression, _as_expression, _with_fixed_constants
from SRToolkit.utils.expression_constraints import ExpressionConstraint, _set_up_copy, _validate_limit
from SRToolkit.utils.expression_simplifier import DefaultRules, SimplificationRules, _check_fold_mode
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.settings import Settings, _check_scope
from SRToolkit.utils.types import EvalResult, ModelResult, _model_key

if TYPE_CHECKING:
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
    from SRToolkit.dataset.data_split import DataSplit


def _scoped_models(
    results: EvalResult, scope: str | Sequence[str], owner: str, include_best: bool = False
) -> list[ModelResult]:
    # The models of results in scope (one name or several), each once; "best" has none, as its data
    # goes on the result, unless include_best, which adds the best model to every scope. ValueError
    # for "all" on a result without all its models.
    scopes = [scope] if isinstance(scope, str) else scope
    models = results.top_models(1) if include_best else []
    if "all" in scopes:
        if results.summary is not None:
            raise ValueError(
                f"[{owner}] scope='all' needs all models, but this result keeps only its top models "
                "(keep_all_models=False)."
            )
        return results.all_models
    if "top" in scopes:
        models = models + results.top_models()
    if "pareto" in scopes:
        models = models + results.pareto_front()
    if results.summary is not None:
        # A compact result holds its top models and its front as separate copies: a model in both
        # gets the data on both.
        keys = {_model_key(model) for model in models}
        models = models + [m for m in [*results.top_models(), *results.pareto_front()] if _model_key(m) in keys]
    return list({id(model): model for model in models}.values())


def _free_name(name: str, results: EvalResult, models: list[ModelResult]) -> str:
    # The first of name, name_1, name_2, ... that neither results nor any of models uses, so an
    # augmenter stores its data under one name everywhere.
    taken = set(results.augmentations).union(*(model.augmentations for model in models))
    resolved, counter = name, 1
    while resolved in taken:
        resolved, counter = f"{name}_{counter}", counter + 1
    return resolved


def _last_refit(results: EvalResult) -> str:
    # The name of the last Refit applied to results, "" if there is none.
    refits = [name for name, data in results.augmentations.items() if data.get("_type") == Refit._type]
    return refits[-1] if refits else ""


def _check_task(
    background_knowledge: "BackgroundKnowledge | None", settings: Settings | None, owner: str
) -> "tuple[BackgroundKnowledge, Settings]":
    """Return the arguments with ``None`` replaced by the defaults; ``TypeError`` naming ``owner`` for a wrong type."""
    # Imported here: SRToolkit.dataset imports this module.
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge

    if background_knowledge is None:
        background_knowledge = BackgroundKnowledge(SymbolLibrary.get_or_default())
    if not isinstance(background_knowledge, BackgroundKnowledge):
        raise TypeError(
            f"[{owner}] background_knowledge must be a BackgroundKnowledge, got {type(background_knowledge).__name__}."
        )
    if settings is None:
        settings = Settings()
    if not isinstance(settings, Settings):
        raise TypeError(f"[{owner}] settings must be a Settings, got {type(settings).__name__}.")
    return background_knowledge, settings


class ExpressionToLatex(ResultAugmenter):
    """Augmenter that adds LaTeX forms of a result's expressions.

    Args:
        symbol_library: Symbol library whose LaTeX templates are used. ``None`` uses each result's
            own ``symbol_library`` (the active library if it has none).
        scope: Which expressions to convert: ``"best"``, ``"top"``, ``"pareto"``, ``"all"`` or a list of them
            (see [result_augmentation][SRToolkit.evaluation.result_augmentation]).
        verbose: Warn when an expression cannot be converted. Otherwise its LaTeX is left out
            silently.
        name: Key under which the data is stored in ``augmentations``.

    Raises:
        TypeError: If ``scope`` is not a string or a list of them.
        ValueError: If ``scope`` is not one of its values.

    See Also:
        - [Expression.to_latex][SRToolkit.utils.expression.Expression.to_latex]: LaTeX of a single
          expression.
    """

    def __init__(
        self,
        symbol_library: SymbolLibrary | None = None,
        scope: str | Sequence[str] = "top",
        verbose: bool = False,
        name: str = "ExpressionToLatex",
    ) -> None:
        super().__init__(name)
        self.symbol_library = symbol_library
        self.scope = _check_scope(scope, "[ExpressionToLatex] scope")
        self.verbose = verbose

    def _latex(self, model: ModelResult, symbol_library: SymbolLibrary | None) -> str | None:
        """Return the LaTeX of a model's expression, or None (with a warning if verbose) on failure."""
        try:
            return Expression(model.expr, symbol_library).to_latex()
        except Exception as e:
            if self.verbose:
                warnings.warn(f"Unable to convert expression {''.join(model.expr)} to LaTeX: {e}")
            return None

    def write_results(self, results: EvalResult) -> None:
        """Write LaTeX forms into *results* and its models.

        Stores ``{"best_expr_latex": ...}`` on the
        [EvalResult][SRToolkit.utils.types.EvalResult] and ``{"expr_latex": ...}`` on each model in
        ``scope``. An expression that cannot be converted gets no such key.

        Args:
            results: The [EvalResult][SRToolkit.utils.types.EvalResult] to augment.

        Raises:
            ValueError: If ``scope`` has ``"all"`` and *results* does not keep all its models.
        """
        scoped = _scoped_models(results, self.scope, type(self).__name__)
        name = _free_name(self.name, results, scoped)
        library = results.symbol_library if self.symbol_library is None else self.symbol_library
        best = results.top_models(1)
        best_latex = self._latex(best[0], library) if best else None
        results.add_augmentation(name, {} if best_latex is None else {"best_expr_latex": best_latex}, self._type)
        for model in scoped:
            latex = self._latex(model, library)
            if latex is not None:
                model.add_augmentation(name, {"expr_latex": latex}, self._type)

    @classmethod
    def format_eval_result(cls, data: dict[str, Any]) -> str:
        """Return the line print_results shows for the result's LaTeX data.

        Args:
            data: The augmentation stored on the result (``"best_expr_latex"``).

        Returns:
            A display line, or an empty string if the LaTeX is missing or empty.
        """
        latex = data.get("best_expr_latex", "")
        return f"LaTeX of the best expression: {latex}" if latex else ""

    @classmethod
    def format_model_result(cls, data: dict[str, Any]) -> str:
        """Return the fragment print_results shows for a model's LaTeX data.

        Args:
            data: The augmentation stored on a model (``"expr_latex"``).

        Returns:
            A display fragment, or an empty string if the LaTeX is missing or empty.
        """
        latex = data.get("expr_latex", "")
        return f"LaTeX: {latex}" if latex else ""

    def to_dict(self, base_path: str, name: str) -> dict:
        """Serialize the augmenter to a JSON-compatible dictionary.

        Args:
            base_path: Ignored.
            name: Ignored.

        Returns:
            A dictionary for [from_dict][SRToolkit.evaluation.result_augmentation.ExpressionToLatex.from_dict].
        """
        return {
            "format_version": 1,
            "name": self.name,
            "symbol_library": None if self.symbol_library is None else self.symbol_library.to_dict(),
            "scope": self.scope,
            "verbose": self.verbose,
        }

    @staticmethod
    def from_dict(data: dict) -> "ExpressionToLatex":
        """Reconstruct the augmenter from the output of ``to_dict``.

        Args:
            data: A dictionary produced by
                [to_dict][SRToolkit.evaluation.result_augmentation.ExpressionToLatex.to_dict].

        Returns:
            The augmenter.

        Raises:
            ValueError: If ``format_version`` is not ``1``.
        """
        if data.get("format_version", 1) != 1:
            raise ValueError(
                f"[ExpressionToLatex.from_dict] Unsupported format_version: {data.get('format_version')!r}. Expected 1."
            )
        return ExpressionToLatex(
            symbol_library=None if data["symbol_library"] is None else SymbolLibrary.from_dict(data["symbol_library"]),
            scope=data["scope"],
            verbose=data["verbose"],
            name=data["name"],
        )


class ExpressionSimplifier(ResultAugmenter):
    """Augmenter that adds simplified forms of a result's expressions.

    Each expression is simplified by [simplify][SRToolkit.utils.expression_simplifier.simplify]
    with its model's ``free_constants``, so a user reads e.g. ``2*X_0`` instead of ``X_0+X_0``.

    Args:
        symbol_library: Symbol library of the expressions. It also decides which of the
            [DefaultRules][SRToolkit.utils.expression_simplifier.DefaultRules] apply. ``None``
            uses each result's own ``symbol_library`` (the active library if it has none).
        scope: Which expressions to simplify: ``"best"``, ``"top"``, ``"pareto"``, ``"all"`` or a list of them
            (see [result_augmentation][SRToolkit.evaluation.result_augmentation]).
        verbose: Warn when an expression cannot be simplified. Otherwise its simplified form is
            left out silently.
        name: Key under which the data is stored in ``augmentations``.
        rules: As in ``simplify``; ``None`` for the default rules.
        max_iterations: As in ``simplify``; ``None`` for its default.
        max_nodes: As in ``simplify``; ``None`` for its default.
        max_time: As in ``simplify``; ``None`` for no time limit.
        fold: As in ``simplify``; ``None`` for its default (no folding).
        fold_aware: As in ``simplify``; ``None`` for its default.

    Raises:
        TypeError: If ``scope`` or a simplification setting has the wrong type.
        ValueError: If ``scope`` or a simplification setting is invalid; the message names it.

    See Also:
        - [simplify][SRToolkit.utils.expression_simplifier.simplify]: simplify a single expression.
    """

    def __init__(
        self,
        symbol_library: SymbolLibrary | None = None,
        scope: str | Sequence[str] = "top",
        verbose: bool = False,
        name: str = "ExpressionSimplifier",
        rules: SimplificationRules | None = None,
        max_iterations: int | None = None,
        max_nodes: int | None = None,
        max_time: float | None = None,
        fold: Literal["none", "default", "keep"] | None = None,
        fold_aware: bool | None = None,
    ) -> None:
        super().__init__(name)
        self.scope = _check_scope(scope, "[ExpressionSimplifier] scope")
        # Checked here, so a bad setting fails when the augmenter is built, not when it runs.
        # None means simplify's default and is not checked.
        if rules is not None and not isinstance(rules, SimplificationRules):
            raise TypeError(f"rules must be a SimplificationRules or None, got {rules!r}.")
        for limit_name, limit in (("max_iterations", max_iterations), ("max_nodes", max_nodes)):
            if limit is not None:
                _validate_limit(limit, limit_name)
        if max_time is not None and (
            isinstance(max_time, bool) or not isinstance(max_time, numbers.Real) or not float(max_time) > 0
        ):
            raise ValueError(f"max_time must be a positive number or None, got {max_time!r}.")
        if fold_aware is not None and not isinstance(fold_aware, bool):
            raise TypeError(f"fold_aware must be a bool or None, got {fold_aware!r}.")
        if fold is not None:
            _check_fold_mode(fold, "fold")
        self.symbol_library = symbol_library
        self.rules = DefaultRules() if rules is None else rules
        self.max_iterations = max_iterations
        self.max_nodes = max_nodes
        self.max_time = max_time
        self.fold = fold
        self.fold_aware = fold_aware
        self.verbose = verbose

    def _simplify(self, model: ModelResult, symbol_library: SymbolLibrary | None) -> str | None:
        """Return a model's simplified expression, or None (with a warning if verbose) on failure."""
        options: dict[str, Any] = {
            "max_iterations": self.max_iterations,
            "max_nodes": self.max_nodes,
            "fold": self.fold,
            "fold_aware": self.fold_aware,
        }
        try:
            return str(
                simplify(
                    Expression(model.expr, symbol_library, model.free_constants),
                    rules=self.rules,
                    max_time=self.max_time,
                    **{k: v for k, v in options.items() if v is not None},
                )
            )
        except BaseException as e:
            # A panic in egglog's Rust code is a PanicException, which is not an Exception.
            if not isinstance(e, Exception) and type(e).__name__ != "PanicException":
                raise
            if self.verbose:
                warnings.warn(f"Unable to simplify {''.join(model.expr)}: {e}")
            return None

    def write_results(self, results: EvalResult) -> None:
        """Write simplified expressions into *results* and its models.

        Stores ``{"simplified_best_expr": ...}`` on the
        [EvalResult][SRToolkit.utils.types.EvalResult] and ``{"simplified_expr": ...}`` on each
        model in ``scope``. A value is the simplified tokens joined into one string (e.g.
        ``"(C+C)*X_0"``). With folding (``fold`` other than ``None`` or ``"none"``), each entry also
        has ``"folded": True``: the simplified expression is then a different hypothesis. An
        expression that cannot be simplified gets no such key.

        Args:
            results: The [EvalResult][SRToolkit.utils.types.EvalResult] to augment.

        Raises:
            ValueError: If ``scope`` has ``"all"`` and *results* does not keep all its models.
        """
        scoped = _scoped_models(results, self.scope, type(self).__name__)
        # The best model is usually also in the scoped models: simplify each expression once, as an
        # e-graph run can take seconds.
        cache: dict[tuple[tuple[str, ...], str], str | None] = {}
        library = results.symbol_library if self.symbol_library is None else self.symbol_library

        def entry(model: ModelResult, key: str) -> dict[str, Any]:
            model_key = _model_key(model)
            if model_key not in cache:
                cache[model_key] = self._simplify(model, library)
            simplified = cache[model_key]
            if simplified is None:
                return {}
            return {key: simplified, "folded": True} if self.fold not in (None, "none") else {key: simplified}

        name = _free_name(self.name, results, scoped)
        best = results.top_models(1)
        results.add_augmentation(name, entry(best[0], "simplified_best_expr") if best else {}, self._type)
        for model in scoped:
            data = entry(model, "simplified_expr")
            if data:
                model.add_augmentation(name, data, self._type)

    @classmethod
    def format_eval_result(cls, data: dict[str, Any]) -> str:
        """Return the line print_results shows for the result's simplification data.

        Args:
            data: The augmentation stored on the result (``"simplified_best_expr"``, ``"folded"``).

        Returns:
            A display line (marked folded when ``folded`` is set), or an empty string if the
            simplified expression is missing or empty.
        """
        simplified = data.get("simplified_best_expr", "")
        label = "Simplified (folded)" if data.get("folded") else "Simplified"
        return f"{label}: {simplified}" if simplified else ""

    @classmethod
    def format_model_result(cls, data: dict[str, Any]) -> str:
        """Return the fragment print_results shows for a model's simplification data.

        Args:
            data: The augmentation stored on a model (``"simplified_expr"``, ``"folded"``).

        Returns:
            A display fragment (marked folded when ``folded`` is set), or an empty string if the
            simplified expression is missing or empty.
        """
        simplified = data.get("simplified_expr", "")
        label = "Simplified (folded)" if data.get("folded") else "Simplified"
        return f"{label}: {simplified}" if simplified else ""

    def to_dict(self, base_path: str, name: str) -> dict:
        """Serialize the augmenter to a JSON-compatible dictionary.

        Args:
            base_path: Ignored.
            name: Ignored.

        Returns:
            A dictionary for [from_dict][SRToolkit.evaluation.result_augmentation.ExpressionSimplifier.from_dict].
        """
        return {
            "format_version": 2,
            "name": self.name,
            "symbol_library": None if self.symbol_library is None else self.symbol_library.to_dict(),
            "scope": self.scope,
            "verbose": self.verbose,
            "rules": self.rules.to_dict(),
            "max_iterations": self.max_iterations,
            "max_nodes": self.max_nodes,
            "max_time": self.max_time,
            "fold": self.fold,
            "fold_aware": self.fold_aware,
        }

    @staticmethod
    def from_dict(data: dict) -> "ExpressionSimplifier":
        """Reconstruct the augmenter from the output of ``to_dict``.

        Args:
            data: A dictionary produced by
                [to_dict][SRToolkit.evaluation.result_augmentation.ExpressionSimplifier.to_dict], in
                the current format or the older format 1.

        Returns:
            The augmenter.

        Raises:
            ValueError: If ``format_version`` is neither ``1`` nor ``2``.
            ImportError: If the class of the saved rules cannot be imported.
        """
        if data.get("format_version", 1) not in (1, 2):
            raise ValueError(
                f"[ExpressionSimplifier.from_dict] Unsupported format_version: {data.get('format_version')!r}. "
                "Expected 1 or 2."
            )
        return ExpressionSimplifier(
            symbol_library=None if data["symbol_library"] is None else SymbolLibrary.from_dict(data["symbol_library"]),
            scope=data["scope"],
            verbose=data["verbose"],
            name=data["name"],
            rules=SimplificationRules.from_dict(data["rules"]) if "rules" in data else None,
            max_iterations=data.get("max_iterations"),
            max_nodes=data.get("max_nodes"),
            max_time=data.get("max_time"),
            fold=data.get("fold"),
            fold_aware=data.get("fold_aware"),
        )


class Refit(ResultAugmenter):
    """Augmenter that fits the constants of a result's best expressions again.

    It only adds data: the errors, the best expression and ``success`` do not change. See
    [Refitting the best expressions][SRToolkit.evaluation.result_augmentation].

    Args:
        data: The training data ``(X, y)`` of the search, of shapes ``(n_samples, n_features)`` and
            ``(n_samples,)``.
        scope: Which expressions can be refitted: ``"best"``, ``"top"``, ``"pareto"``, ``"all"`` or a
            list of them (see [result_augmentation][SRToolkit.evaluation.result_augmentation]).
        expressions: How many of them to refit at most, those with the lowest errors. ``None``: all.
            Expressions without constants to fit are skipped and do not count.
        background_knowledge: The search's task: its ``symbol_library`` and ``default_constant`` are
            used. ``None``: only the active symbol library.
        settings: The [Settings][SRToolkit.utils.settings.Settings] of the fit. ``None``: the
            ``"thorough"`` estimator with all its starts.
        seed: Seed of the fits' starting points. ``None``: fresh ones each time.
        name: Key under which the data is stored in ``augmentations``.

    Raises:
        TypeError: If ``scope``, ``background_knowledge`` or ``settings`` has the wrong type, or the
            ``estimator_class`` is not a ``ParameterEstimator`` subclass.
        ValueError: If ``scope`` is not one of its values, ``expressions`` is less than 1, or ``y`` is
            not 1-D with one value per row of ``X``.
        ImportError: If the ``estimator_class`` cannot be imported.

    See Also:
        - [RefitSettings][SRToolkit.utils.settings.RefitSettings]: the refits a dataset does after
          every run.
        - [Evaluator.reevaluate][SRToolkit.evaluation.evaluator.Evaluator.reevaluate]: rank an
          expression by its new constants.
        - [HoldoutMetric][SRToolkit.evaluation.result_augmentation.HoldoutMetric]: score the refitted
          models on held-out data.

    Examples:
        >>> from SRToolkit.evaluation import Evaluator
        >>> X = np.linspace(1, 5, 50)[:, None]
        >>> y = 2 * np.sin(3 * X[:, 0])
        >>> evaluator = Evaluator(X, y, seed=1)
        >>> _ = evaluator.evaluate_expr(["C", "*", "sin", "(", "C", "*", "X_0", ")"])
        >>> results = evaluator.get_results()
        >>> results.augment(Refit((X, y)))
        >>> bool(results[0].top_models(1)[0].augmentations["refit"]["error"] < 1e-6)
        True
    """

    def __init__(
        self,
        data: tuple[np.ndarray, np.ndarray],
        scope: str | Sequence[str] = ("top", "pareto"),
        expressions: int | None = None,
        background_knowledge: "BackgroundKnowledge | None" = None,
        settings: Settings | None = None,
        seed: int | None = 0,
        name: str = "refit",
    ) -> None:
        super().__init__(name)
        self.scope = _check_scope(scope, "[Refit] scope")
        if expressions is not None and expressions < 1:
            raise ValueError(f"[Refit] expressions must be at least 1 or None, got {expressions}.")
        self.expressions = expressions
        if settings is None:
            settings = Settings(estimation={"estimator_class": "thorough"})
        background_knowledge, settings = _check_task(background_knowledge, settings, "Refit")
        self._X, self._y = data
        self.background_knowledge = background_knowledge
        self.symbol_library = background_knowledge.symbol_library
        self.settings = settings
        self.seed = seed
        self._estimator: ParameterEstimator = estimator_class(settings.estimation.estimator_class)(
            self._X,
            self._y,
            self.symbol_library,
            seed=seed,
            settings=settings,
            default_constant=background_knowledge.default_constant,
        )

    def _refit(self, results: EvalResult) -> list[tuple[ModelResult, dict[str, Any]]]:
        """Return the refitted models of *results* with their entries, without storing anything."""
        models = _scoped_models(results, self.scope, "Refit", include_best=True)
        models = [m for m in models if m.status == "ok" and np.isfinite(m.error)]
        selected = sorted({_model_key(m): m for m in models}.values(), key=lambda m: (m.best_error, len(m.expr)))
        refitted: list[tuple[ModelResult, dict[str, Any]]] = []
        fits = 0
        for model in selected:
            if fits == self.expressions:
                break
            try:
                expr = Expression(model.expr, self.symbol_library, model.free_constants)
                if all(spec.fixed for spec in expr.resolve(self._estimator.default_constant)):
                    continue  # nothing to fit
                fits += 1
                parameters = model.best_parameters
                error = float("inf")
                if parameters is not None:
                    # Scored by the estimator too, so that both errors are of the same measure.
                    error = float(self._estimator.estimate_parameters(_with_fixed_constants(expr, parameters))[0])
                    error = error if np.isfinite(error) else float("inf")
                new_error, new_parameters = self._estimator.estimate_parameters(expr)
            except Exception as e:
                warnings.warn(f"[Refit] Error refitting '{''.join(model.expr)}': {e}")
                continue
            improved = bool(new_error < error * (1 - 1e-6))  # by more than rounding; False for nan
            if improved:
                error, parameters = float(new_error), new_parameters
            if parameters is not None:
                # A list, not an array, so that results can be compared with ==.
                parameters = np.asarray(parameters).tolist()
                refitted.append((model, {"error": error, "parameters": parameters, "improved": improved}))
        return refitted

    def write_results(self, results: EvalResult) -> None:
        """Refit the best expressions of *results* and store their new constants.

        Stores ``parameters``, their ``error`` and ``improved`` on each refitted model, also the best one.
        Where the refit is not better (``improved`` is ``False``), the entry holds the model's own
        constants. The result gets ``num_refitted``, the number of these models, improved or not,
        and ``deterministic: False`` if the estimator is not deterministic.

        Models the search could not score and models without constants to fit are left out. A model
        also gets no entry if its fit raises (with a warning), or if neither the search nor the refit
        found constants.

        Args:
            results: The [EvalResult][SRToolkit.utils.types.EvalResult] to augment.

        Raises:
            ValueError: If ``scope`` has ``"all"`` and *results* does not keep all its models.
        """
        entries = {_model_key(model): entry for model, entry in self._refit(results)}
        models = _scoped_models(results, self.scope, "Refit", include_best=True)
        name = _free_name(self.name, results, models)
        data: dict[str, Any] = {"num_refitted": len(entries)}
        if not self._estimator.deterministic:
            data["deterministic"] = False
        results.add_augmentation(name, data, self._type)
        for model in models:
            if _model_key(model) in entries:
                model.add_augmentation(name, dict(entries[_model_key(model)]), self._type)

    @classmethod
    def format_eval_result(cls, data: dict[str, Any]) -> str:
        """Return the lines print_results shows for the refit of a result.

        Args:
            data: The augmentation stored on the result (``num_refitted``, ``deterministic``).

        Returns:
            The number of refitted expressions, improved or not, followed by ``" (not reproducible)"``
            if the entry has ``deterministic: False``.
        """
        marker = " (not reproducible)" if data.get("deterministic") is False else ""
        return f"Refitted: {data['num_refitted']} expressions{marker}"

    @classmethod
    def format_model_result(cls, data: dict[str, Any]) -> str:
        """Return the fragment print_results shows for a refitted model.

        Args:
            data: The augmentation stored on a model (``error``, ``parameters``, ``improved``).

        Returns:
            The new error and constants, or an empty string if the refit was not better.
        """
        if not data["improved"]:
            return ""
        return f"error={data['error']:.6g}, params={np.round(data['parameters'], 4).tolist()}"

    def to_dict(self, base_path: str, name: str) -> dict:
        """Serialize this augmenter and write its training data to ``base_path``.

        The dictionary refers to the ``{name}_refit.npz`` file by its absolute path, so moving the
        saved directory breaks loading.

        Args:
            base_path: Directory to write the training data into (created if missing).
            name: Prefix of the data file name.

        Returns:
            A dictionary for [from_dict][SRToolkit.evaluation.result_augmentation.Refit.from_dict].
        """
        os.makedirs(base_path, exist_ok=True)
        # Absolute, so loading does not depend on the working directory at save time.
        data_path = os.path.abspath(os.path.join(base_path, f"{name}_refit.npz"))
        np.savez(data_path, X=self._X, y=self._y)
        return {
            "format_version": 1,
            "name": self.name,
            "scope": self.scope,
            "expressions": self.expressions,
            "seed": self.seed,
            "data": data_path,
            "symbol_library": self.symbol_library.to_dict(),
            "settings": self.settings.to_dict(),
            "default_constant": cast(Constant, self.background_knowledge.default_constant).to_dict(),
            "constant_bounds": list(self.background_knowledge.constant_bounds),
        }

    @staticmethod
    def from_dict(data: dict) -> "Refit":
        """Reconstruct the augmenter from the output of ``to_dict``.

        Args:
            data: A dictionary produced by
                [to_dict][SRToolkit.evaluation.result_augmentation.Refit.to_dict]; its data file
                must still exist.

        Returns:
            The augmenter.

        Raises:
            ValueError: If ``format_version`` is not ``1``.
            ImportError: If the ``estimator_class`` or a custom section cannot be imported.
        """
        if data.get("format_version") != 1:
            raise ValueError(
                f"[Refit.from_dict] Unsupported format_version: {data.get('format_version')!r}. Expected 1."
            )
        with np.load(data["data"]) as arrays:
            X, y = arrays["X"], arrays["y"]
        # Imported here: SRToolkit.dataset imports this module.
        from SRToolkit.dataset.background_knowledge import BackgroundKnowledge

        background_knowledge = BackgroundKnowledge(
            SymbolLibrary.from_dict(data["symbol_library"]),
            constant_bounds=tuple(data["constant_bounds"]),
            default_constant=Constant.from_dict(data["default_constant"]),
        )
        return Refit(
            (X, y),
            scope=data["scope"],
            expressions=data["expressions"],
            background_knowledge=background_knowledge,
            settings=Settings.from_dict(data["settings"]),
            seed=data["seed"],
            name=data["name"],
        )


class HoldoutMetric(ResultAugmenter):
    """Augmenter that scores a result's models on held-out data.

    Use it to measure how the expressions found by a search perform on data the search never
    saw. A model is scored with its fitted constants (those of the last ``Refit``, if one was
    applied), with constants fitted on the held-out data, or by a ranking (see
    [Scoring on held-out data][SRToolkit.evaluation.result_augmentation]).

    Args:
        data: The held-out data: a [DataSplit][SRToolkit.dataset.data_split.DataSplit] (e.g.
            ``dataset.test``) or an ``(X, y)`` or ``(X,)`` tuple, with ``X`` of shape
            ``(n_samples, n_features)`` and ``y`` of shape ``(n_samples,)``.
        metric: A built-in metric name (``"rmse"``, ``"r2"``, ``"nrmse"``, ``"mae"``, ``"mse"``),
            a callable ``metric(predict, X, y) -> float``, or a ``RankingFunction``. ``"r2"`` is
            stored as is (higher is better, unlike the others). A metric that needs targets (a
            name, a callable, or a ranking with ``needs_targets``) needs ``data`` with ``y``.
        scope: Which models to score: ``"best"``, ``"top"``, ``"pareto"``, ``"all"`` or a list of them
            (see [result_augmentation][SRToolkit.evaluation.result_augmentation]).
        ground_truth: Ground-truth expression, as a token list or an
            [Expression][SRToolkit.utils.expression.Expression] with its specs, for a
            ``RankingFunction`` metric that uses one (e.g. BED).
        background_knowledge: The task: its ``symbol_library`` compiles the expressions, its
            ``default_constant`` is used in fits, and a ``RankingFunction`` metric gets all of it
            (e.g. BED's ``samplers``). ``None``: only the active symbol library.
        settings: [Settings][SRToolkit.utils.settings.Settings] for fitting constants and for a
            ``RankingFunction`` metric's setup. ``None``: the defaults.
        seed: Seed for constant fitting and the ranking setup (e.g. BED point sampling). For a
            ranking, ``settings.evaluator.ranking_seed`` overrides it when set.
        refit_constants: Fit every model's constants on the held-out data instead of reusing its
            fitted ones. The default estimator minimises the squared error; to minimise ``metric``
            itself (the RMSE for ``"r2"`` and ``"nrmse"``), set ``settings.estimation.estimator_class``
            to ``"minimize"``. Only for built-in metrics and lower-is-better callables.
        name: Key under which the data is stored in ``augmentations``.

    Raises:
        ValueError: If ``scope`` or the ``metric`` name is unknown, ``X`` and ``y`` differ in
            length, a metric that needs targets gets data without ``y``, or
            ``refit_constants=True`` is combined with a ``RankingFunction``.
        TypeError: If an argument has the wrong type, or the ``estimator_class`` is not a
            ``ParameterEstimator`` subclass; the message names it.
        ImportError: If the ``estimator_class`` cannot be imported.

    See Also:
        - [Refit][SRToolkit.evaluation.result_augmentation.Refit]: fit the constants again on the
          training data before scoring.
        - [Dataset.holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]: a
          HoldoutMetric that scores a dataset's test split as its search did.
        - [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction]: rankings usable as
          ``metric``.

    Examples:
        >>> from SRToolkit.evaluation import Evaluator
        >>> X = np.array([[1.0, 2.0], [8.0, 4.0], [5.0, 4.0], [7.0, 9.0]])
        >>> se = Evaluator(X, 2 * X[:, 1] - X[:, 0], seed=42)
        >>> _ = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
        >>> results = se.get_results(top_k=1)
        >>> X_test = np.array([[2.0, 3.0], [4.0, 1.0], [0.0, 5.0]])
        >>> results.augment(HoldoutMetric((X_test, 2 * X_test[:, 1] - X_test[:, 0]), metric="rmse"))
        >>> bool(results[0].augmentations["HoldoutMetric"]["best_value"] < 1e-6)
        True
    """

    def __init__(
        self,
        data: "DataSplit | tuple[np.ndarray, ...]",
        metric: str
        | Callable[[Callable[[np.ndarray], np.ndarray], np.ndarray, np.ndarray], float]
        | RankingFunction = "rmse",
        scope: str | Sequence[str] = ("top", "pareto"),
        ground_truth: list[str] | Expression | None = None,
        background_knowledge: "BackgroundKnowledge | None" = None,
        settings: Settings | None = None,
        seed: int | None = 0,
        refit_constants: bool = False,
        name: str = "HoldoutMetric",
    ) -> None:
        super().__init__(name)
        self.scope = _check_scope(scope, "[HoldoutMetric] scope")
        background_knowledge, settings = _check_task(background_knowledge, settings, "HoldoutMetric")
        self.background_knowledge = background_knowledge
        self.symbol_library = background_knowledge.symbol_library
        self.settings = settings
        self.metric = metric
        self.seed = seed
        self.refit_constants = refit_constants
        self._estimator: ParameterEstimator | None = None

        if isinstance(data, tuple):
            if len(data) not in (1, 2):
                raise ValueError(f"[HoldoutMetric] data must be an (X,) or (X, y) tuple, got {len(data)} elements.")
            self._X = data[0]
            self._y = data[1] if len(data) > 1 else None
        elif hasattr(data, "arrays"):  # DataSplit (duck-typed to avoid an import cycle)
            self._X, self._y = data.X, data.y
        else:
            raise TypeError(
                f"[HoldoutMetric] data must be a DataSplit or an (X[, y]) tuple, got {type(data).__name__}."
            )
        if self._y is not None and len(self._y) != len(self._X):
            raise ValueError(f"[HoldoutMetric] data: X has {len(self._X)} rows but y has {len(self._y)} values.")
        digest = hashlib.blake2b(digest_size=8)
        for array in (self._X, self._y):
            if array is not None:
                array = np.ascontiguousarray(array)
                digest.update(f"{array.dtype}|{array.shape}|".encode() + array.tobytes())
        self._data_hash = digest.hexdigest()
        # Dataset sets this to False for its automatic scores, which must not see the test split.
        self._fits_missing_constants = True

        if isinstance(metric, RankingFunction):
            self._metric_label = metric.name
        elif isinstance(metric, str) or callable(metric):
            _metric_function(metric, "HoldoutMetric")  # rejects an unknown name
            self._metric_label = metric if isinstance(metric, str) else getattr(metric, "__name__", "custom")
            # Resolved now so an unknown estimator fails here; built at the first fit.
            self._estimator_class = estimator_class(self.settings.estimation.estimator_class)
        else:
            raise TypeError(
                f"[HoldoutMetric] metric must be a string, a callable, or a RankingFunction, got {type(metric).__name__}."
            )
        # Fail fast rather than give every model NaN: a string/callable metric compares with y (and
        # refits against it), and a ranking with needs_targets requires it in setup.
        if self._y is None and (not isinstance(metric, RankingFunction) or metric.needs_targets):
            raise ValueError(
                f"[HoldoutMetric] metric {self._metric_label!r} requires held-out targets y, but the "
                "data provided none (a single-element (X,) tuple or a DataSplit without a 'y' array)."
            )

        if isinstance(metric, RankingFunction):
            if refit_constants:
                raise ValueError(
                    "[HoldoutMetric] refit_constants applies to string/callable metrics only; a "
                    "RankingFunction metric is set up on the data provided and refits constants there "
                    "if it uses any (e.g. RMSE); it never uses the constants from the search."
                )
            # Deep-copy so setup() mutates our own instance, not the caller's (which may be shared
            # with an Evaluator or another HoldoutMetric).
            self.metric = copy.deepcopy(metric)
            # As in Evaluator, a ranking_seed replaces the seed for the ranking.
            ranking_seed = self.settings.evaluator.ranking_seed
            self.metric.setup(
                self._X,
                self._y,
                None if ground_truth is None else _as_expression(ground_truth, self.symbol_library, "ground_truth"),
                background_knowledge,
                seed if ranking_seed is None else ranking_seed,
                self.settings,
            )

    def _value(self, model: ModelResult, refitted: list[float] | None) -> float:
        # The score of model; refitted are its constants from a Refit, None if it was not refitted.
        # A model the search could not score (invalid, rejected e.g. for max_constants, ...) gets
        # NaN with every metric; scoring it here would make a rejected expression look like an answer.
        if model.status != "ok":
            return float("nan")
        # NaN with a warning on failure: an expression that cannot be parsed, fitted or scored, or
        # whose score is not finite, must not abort augmentation of the remaining models.
        tokens = "".join(model.expr)
        try:
            expr = Expression(model.expr, self.symbol_library, model.free_constants)
            if isinstance(self.metric, RankingFunction):
                value = float(self.metric.score(expr).score)
            else:
                # Reuse the constants fitted on the training data when there are some (true
                # generalization; an empty array is a valid fit of a constant-free expression). When
                # there are none (results from a ranking that fits no constants, such as BED, without
                # a refit) or refit_constants is set, fit them on the held-out data.
                # __init__ rejects string/callable metrics without y, so it is set in this mode.
                assert self._y is not None
                fitted = model.best_parameters if refitted is None else np.array(refitted)
                parameters = None if self.refit_constants else fitted
                if parameters is None and expr.num_parameters == 0:
                    parameters = np.array([])  # nothing to fit
                elif parameters is None:
                    default = cast(Constant, self.background_knowledge.default_constant)
                    free = not all(spec.fixed for spec in expr.resolve(default))
                    if free and not self.refit_constants and not self._fits_missing_constants:
                        # The same text for every model, so that Python shows it once.
                        warnings.warn("[HoldoutMetric] Models without constants fitted on the training data get nan.")
                        return float("nan")
                    fit_error, parameters = self._fit_parameters(expr)
                    if not np.isfinite(fit_error):
                        warnings.warn(f"[HoldoutMetric] No finite fit of '{tokens}' on the held-out data.")
                        return float("nan")
                value = evaluate_metric(
                    expr, parameters, self._X, self._y, self.metric, backend=self.settings.evaluator.backend
                )
        except Exception as e:
            warnings.warn(f"[HoldoutMetric] Error scoring expression '{tokens}': {e}")
            return float("nan")
        if not np.isfinite(value):
            warnings.warn(f"[HoldoutMetric] '{tokens}' has a non-finite {self._metric_label} on the held-out data.")
            return float("nan")
        return value

    def _fit_parameters(self, expr: Expression) -> tuple[float, np.ndarray]:
        """Return ``(error, parameters)`` of a fit of ``expr`` under its specs on the held-out data."""
        # __init__ rejects string/callable metrics without y, so it is set in this mode.
        assert self._y is not None
        # refit_constants is refused for a ranking metric, so this one is a string or a callable.
        assert not isinstance(self.metric, RankingFunction)
        if self._estimator is None:
            self._estimator = self._estimator_class(
                self._X,
                self._y,
                self.symbol_library,
                self.seed,
                self.settings,
                self.background_knowledge.default_constant,
                # Fit by the reported metric where it can be an objective (not r2).
                self.metric if callable(self.metric) or self.metric in FIT_METRICS else "rmse",
            )
        return self._estimator.estimate_parameters(expr)

    def write_results(self, results: EvalResult) -> None:
        """Write the held-out metric into *results* and its models.

        Stores the keys ``best_value``, ``metric``, ``refit_constants``, ``data_hash`` and
        ``data_rows`` on the [EvalResult][SRToolkit.utils.types.EvalResult] and ``value``,
        ``metric`` and ``refit_constants`` on each model in ``scope``. ``data_hash`` (a short hash
        of the held-out arrays) and ``data_rows`` tell scores on different held-out data apart.
        ``"metric"`` is the ``metric`` string, the ranking's ``name``, or the callable's
        ``__name__`` (``"custom"`` if it has none).

        ``refitted: True`` is added where the constants scored are ones that the last
        [Refit][SRToolkit.evaluation.result_augmentation.Refit] improved. If at least one stored value
        came from a ranking or a constant fit (also that of the ``Refit``) that is not deterministic,
        the result's entry also gets ``deterministic: False``.

        Args:
            results: The [EvalResult][SRToolkit.utils.types.EvalResult] to augment.

        Raises:
            ValueError: If ``scope`` has ``"all"`` and *results* does not keep all its models.
        """
        scoped = _scoped_models(results, self.scope, type(self).__name__)
        refit = _last_refit(results)
        # The best model is also in the scoped models, so score each expression once: rescoring would
        # cost a fit each time and, with a refit, could give a different value.
        values: dict[tuple[tuple[str, ...], str], float] = {}

        def value(model: ModelResult) -> float:
            key = _model_key(model)
            if key not in values:
                values[key] = self._value(model, model.augmentations.get(refit, {}).get("parameters"))
            return values[key]

        def refitted(model: ModelResult) -> bool:
            return uses_refit and model.augmentations.get(refit, {}).get("improved", False)

        name = _free_name(self.name, results, scoped)
        labels = {"metric": self._metric_label, "refit_constants": self.refit_constants}
        # Which held-out data was scored, so entries from different data can be told apart.
        data = {"data_hash": self._data_hash, "data_rows": len(self._X), **labels}
        uses_refit = not self.refit_constants and not isinstance(self.metric, RankingFunction)
        best = results.top_models(1)
        if best:
            data = {"best_value": value(best[0]), **data}
            if refitted(best[0]):
                data["refitted"] = True
        model_values = [value(model) for model in scoped]
        # Read after scoring: the estimator is built by the first fit.
        if isinstance(self.metric, RankingFunction):
            deterministic = self.metric.deterministic
        else:
            deterministic = self._estimator is None or self._estimator.deterministic
        if results.augmentations.get(refit, {}).get("deterministic") is False:
            deterministic = deterministic and not any(refitted(model) for model in [*best, *scoped])
        if not deterministic:
            data["deterministic"] = False
        results.add_augmentation(name, data, self._type)
        for model, model_value in zip(scoped, model_values):
            marker = {"refitted": True} if refitted(model) else {}
            model.add_augmentation(name, {"value": model_value, **labels, **marker}, self._type)

    @classmethod
    def format_eval_result(cls, data: dict[str, Any]) -> str:
        """Return the line print_results shows for the result's held-out score.

        Args:
            data: The augmentation stored on the result (``best_value``, ``metric``,
                ``refit_constants``, ``refitted``, ``deterministic``).

        Returns:
            A display line, which says if the constants were refitted and if the score is not
            reproducible, or an empty string if there is no value.
        """
        val = data.get("best_value", "")
        if val == "":
            return ""
        refit = " (refit)" if data.get("refit_constants") else " (refitted constants)" if data.get("refitted") else ""
        marker = " (not reproducible)" if data.get("deterministic") is False else ""
        return f"Holdout {data['metric']}{refit} (best): {val}{marker}"

    @classmethod
    def format_model_result(cls, data: dict[str, Any]) -> str:
        """Return the fragment print_results shows for a model's held-out score.

        Args:
            data: The augmentation stored on a model (``value``, ``metric``, ``refit_constants``).

        Returns:
            A display fragment, or an empty string if there is no value.
        """
        val = data.get("value", "")
        if val == "":
            return ""
        refit = " (refit)" if data.get("refit_constants") else ""
        return f"holdout {data['metric']}{refit}={val}"

    @classmethod
    def sort_key(cls, data: dict[str, Any]) -> float:
        """Return the held-out score, negated for ``"r2"``, where higher is better.

        Any other metric, also a callable, is taken as lower is better.

        Args:
            data: The augmentation stored on a model (``value``, ``metric``).

        Returns:
            The number to sort by; ``nan`` for a model that could not be scored.
        """
        return -data["value"] if data["metric"] == "r2" else data["value"]

    def to_dict(self, base_path: str, name: str) -> dict:
        """Serialize this augmenter and write its held-out arrays to ``base_path``.

        Supported only with a built-in (string) metric. The dictionary refers to the
        ``{name}_holdout.npz`` file by its absolute path, so moving the saved directory breaks
        loading.

        Args:
            base_path: Directory to write the held-out data into (created if missing).
            name: Prefix of the data file name.

        Returns:
            A dictionary for [from_dict][SRToolkit.evaluation.result_augmentation.HoldoutMetric.from_dict].

        Raises:
            NotImplementedError: If ``metric`` is a callable or a ``RankingFunction``; recreate
                such augmenters manually.
        """
        if not isinstance(self.metric, str):
            raise NotImplementedError(
                "[HoldoutMetric.to_dict] Only a built-in (string) metric is serialisable; "
                "reconstruct callable/RankingFunction holdout metrics manually."
            )
        os.makedirs(base_path, exist_ok=True)
        # Absolute, so loading does not depend on the working directory at save time.
        data_path = os.path.abspath(os.path.join(base_path, f"{name}_holdout.npz"))
        np.savez(data_path, X=self._X, y=cast(np.ndarray, self._y))  # a string metric always has held-out y

        return {
            "format_version": 1,
            "name": self.name,
            "scope": self.scope,
            "metric": self.metric,
            "data": data_path,
            "symbol_library": self.symbol_library.to_dict(),
            "seed": self.seed,
            "refit_constants": self.refit_constants,
            "settings": self.settings.to_dict(),
            "default_constant": cast(Constant, self.background_knowledge.default_constant).to_dict(),
            "constant_bounds": list(self.background_knowledge.constant_bounds),
        }

    @staticmethod
    def from_dict(data: dict) -> "HoldoutMetric":
        """Reconstruct the augmenter from the output of ``to_dict``.

        Args:
            data: A dictionary produced by
                [to_dict][SRToolkit.evaluation.result_augmentation.HoldoutMetric.to_dict]; its
                held-out data file must still exist.

        Returns:
            The augmenter.

        Raises:
            ValueError: If ``format_version`` is not ``1``.
        """
        if data.get("format_version", 1) != 1:
            raise ValueError(
                f"[HoldoutMetric.from_dict] Unsupported format_version: {data.get('format_version')!r}. Expected 1."
            )
        with np.load(data["data"]) as arrays:
            X, y = arrays["X"], arrays["y"]
        # Imported here: SRToolkit.dataset imports this module.
        from SRToolkit.dataset.background_knowledge import BackgroundKnowledge

        background_knowledge = BackgroundKnowledge(
            SymbolLibrary.from_dict(data["symbol_library"]),
            constant_bounds=tuple(data.get("constant_bounds", (-5.0, 5.0))),
            default_constant=Constant.from_dict(data["default_constant"]),
        )
        return HoldoutMetric(
            (X, y),
            metric=data["metric"],
            scope=data["scope"],
            background_knowledge=background_knowledge,
            settings=Settings.from_dict(data["settings"]),
            seed=data.get("seed", 0),
            refit_constants=data.get("refit_constants", False),
            name=data["name"],
        )


class ConstraintFilter(ResultAugmenter):
    """Augmenter that finds the best models that satisfy given constraints.

    By default, it checks the top models from the best one down until enough of them passed, and the
    Pareto front, so checks that are too slow for every expression of a search can be used. It only
    records the outcome: the order, the errors and ``success`` do not change.
    ``top_models(by="constraints")`` puts the models that passed first. To apply a constraint during
    the search, make it a required or advisory one (see
    [expression_constraints][SRToolkit.utils.expression_constraints]).

    Args:
        constraints: The [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint]s
            a model must satisfy, checked in order, all pre-checks first. To find the models that follow a
            task's hints, pass ``background_knowledge.constraints``.
        scope: Which models to check: ``"best"``, ``"top"``, ``"pareto"``, ``"all"`` or a list of them (see
            [result_augmentation][SRToolkit.evaluation.result_augmentation]). ``"all"`` finds passing
            models when too few of the top models pass.
        expressions: Stop once this many models passed. ``None``: do not stop early.
        max_checked: Check at most this many models. ``None``: no limit. ``expressions`` and
            ``max_checked`` do not limit the models of the ``"pareto"`` scope.
        symbol_library: Symbol library of the expressions. ``None`` uses each result's own
            ``symbol_library`` (the active library if it has none).
        name: Key under which the data is stored in ``augmentations``.

    Raises:
        TypeError: If ``constraints`` is not a sequence of ``ExpressionConstraint`` objects, or ``scope``
            is not a string or a list of them.
        ValueError: If ``constraints`` is empty, ``scope`` is not one of its values, or ``expressions`` or
            ``max_checked`` is less than 1.

    See Also:
        - [top_models][SRToolkit.utils.types.EvalResult.top_models]: sort the models by the outcome.

    Examples:
        >>> from SRToolkit.evaluation import Evaluator
        >>> from SRToolkit.utils.expression_constraints import OutputBounds
        >>> X = np.array([[1.0], [2.0], [3.0]])
        >>> evaluator = Evaluator(X, X[:, 0] + 0.1)
        >>> for expr in (["X_0"], ["X_0", "^2"]):
        ...     _ = evaluator.evaluate_expr(expr)
        >>> results = evaluator.get_results()
        >>> results.augment(ConstraintFilter([OutputBounds(np.array([[-1.0]]), lower=0.0)]))
        >>> results[0].best_expr, results[0].augmentations["constraints"]["best_expr"]
        ('X_0', 'X_0^2')
    """

    def __init__(
        self,
        constraints: Sequence[ExpressionConstraint],
        scope: str | Sequence[str] = ("top", "pareto"),
        expressions: int | None = 10,
        max_checked: int | None = 1000,
        symbol_library: SymbolLibrary | None = None,
        name: str = "constraints",
    ) -> None:
        super().__init__(name)
        if not isinstance(constraints, Sequence) or not all(isinstance(c, ExpressionConstraint) for c in constraints):
            raise TypeError(
                f"[ConstraintFilter] constraints must be a list of ExpressionConstraint objects, got {constraints!r}."
            )
        if not constraints:
            raise ValueError("[ConstraintFilter] constraints must not be empty.")
        for value, argument in ((expressions, "expressions"), (max_checked, "max_checked")):
            if value is not None and value < 1:
                raise ValueError(f"[ConstraintFilter] {argument} must be at least 1 or None, got {value}.")
        self.constraints = list(constraints)
        self.scope = _check_scope(scope, "[ConstraintFilter] scope")
        self.expressions = expressions
        self.max_checked = max_checked
        self.symbol_library = symbol_library

    def write_results(self, results: EvalResult) -> None:
        """Check the models of *results* in ``scope`` and store which of them passed.

        Stores ``passed`` on each checked model and, if it failed, the ``constraint`` (its class name)
        and the ``message`` of the first failed check. The result gets ``num_checked`` and
        ``num_passed``, which count the models of all scopes, and, if a model passed, ``best_expr`` (a
        string) and ``best_error`` of the best one. Models the search could not score are not checked. A
        check that raises counts as failed, with a warning.

        A model is checked with its fitted constants: those of the last
        [Refit][SRToolkit.evaluation.result_augmentation.Refit], if one was applied.

        Args:
            results: The [EvalResult][SRToolkit.utils.types.EvalResult] to augment.

        Raises:
            ValueError: If ``scope`` has ``"all"`` and *results* does not keep all its models, or the symbol
                library does not fit a constraint (raised by its ``setup``) or a model's
                ``free_constants``.
        """
        library = self.symbol_library or results.symbol_library or SymbolLibrary.get_or_default()
        constraints = [_set_up_copy(constraint, library) for constraint in self.constraints]
        scopes = [self.scope] if isinstance(self.scope, str) else self.scope
        scoped = _scoped_models(results, self.scope, "ConstraintFilter", include_best=True)
        ranked = results.top_models(-1 if "all" in scopes else results.top_k or 1 if "top" in scopes else 1)
        ranked = [model for model in ranked if model.status == "ok" and np.isfinite(model.error)]
        refit = _last_refit(results)
        entries: dict[tuple[tuple[str, ...], str], dict[str, Any]] = {}
        passed: list[ModelResult] = []

        def check(model: ModelResult) -> None:
            parameters = model.augmentations.get(refit, {}).get("parameters", model.best_parameters)
            fitted = dataclasses.replace(
                model, error=model.best_error, parameters=None if parameters is None else np.array(parameters)
            )
            expr = Expression(model.expr, library, model.free_constants)
            failed = _failed_checks(constraints, "pre", expr, first_only=True, owner="ConstraintFilter")
            failed = failed or _failed_checks(constraints, "post", fitted, first_only=True, owner="ConstraintFilter")
            if failed:
                entry = {"passed": False, "constraint": failed[0].constraint, "message": failed[0].message}
            else:
                entry = {"passed": True}
                passed.append(model)
            entries[_model_key(model)] = entry

        for model in ranked[: self.max_checked]:
            check(model)
            if len(passed) == self.expressions:
                break
        if "pareto" in scopes:
            # Best first. These are worse than the models checked above, so passed stays in order.
            for model in reversed(results.pareto_front()):
                if model.status == "ok" and _model_key(model) not in entries:
                    check(model)
        name = _free_name(self.name, results, scoped)
        data: dict[str, Any] = {"num_checked": len(entries), "num_passed": len(passed)}
        if passed:
            data |= {"best_expr": "".join(passed[0].expr), "best_error": passed[0].best_error}
        results.add_augmentation(name, data, self._type)
        for model in scoped:
            if _model_key(model) in entries:
                model.add_augmentation(name, dict(entries[_model_key(model)]), self._type)

    @classmethod
    def format_eval_result(cls, data: dict[str, Any]) -> str:
        """Return the line print_results shows for the result.

        Args:
            data: The augmentation stored on the result (``num_checked``, ``num_passed``, ``best_expr``,
                ``best_error``).

        Returns:
            A display line.
        """
        text = f"Satisfy the constraints: {data['num_passed']} of the {data['num_checked']} checked models"
        return f"{text}; best: {data['best_expr']} (error={data['best_error']:.6g})" if "best_expr" in data else text

    @classmethod
    def format_model_result(cls, data: dict[str, Any]) -> str:
        """Return the fragment print_results shows for a checked model.

        Args:
            data: The augmentation stored on a model (``passed``, ``constraint``, ``message``).

        Returns:
            ``"passed"``, or the constraint that failed and why.
        """
        return "passed" if data["passed"] else f"failed {data['constraint']}: {data['message']}"

    @classmethod
    def sort_key(cls, data: dict[str, Any]) -> float:
        """Return ``0`` for a model that passed and ``1`` for one that failed.

        Args:
            data: The augmentation stored on a model (``passed``).

        Returns:
            The number to sort by.
        """
        return 0.0 if data["passed"] else 1.0

    def to_dict(self, base_path: str, name: str) -> dict:
        """Serialize the augmenter to a JSON-compatible dictionary.

        Args:
            base_path: Ignored.
            name: Ignored.

        Returns:
            A dictionary for [from_dict][SRToolkit.evaluation.result_augmentation.ConstraintFilter.from_dict].
        """
        return {
            "format_version": 1,
            "name": self.name,
            "constraints": [constraint.to_dict() for constraint in self.constraints],
            "scope": self.scope,
            "expressions": self.expressions,
            "max_checked": self.max_checked,
            "symbol_library": None if self.symbol_library is None else self.symbol_library.to_dict(),
        }

    @staticmethod
    def from_dict(data: dict) -> "ConstraintFilter":
        """Reconstruct the augmenter from the output of ``to_dict``.

        Args:
            data: A dictionary produced by
                [to_dict][SRToolkit.evaluation.result_augmentation.ConstraintFilter.to_dict].

        Returns:
            The augmenter.

        Raises:
            ValueError: If ``format_version`` is not ``1``.
        """
        if data.get("format_version", 1) != 1:
            raise ValueError(
                f"[ConstraintFilter.from_dict] Unsupported format_version: {data.get('format_version')!r}. Expected 1."
            )
        return ConstraintFilter(
            constraints=[ExpressionConstraint.from_dict(constraint) for constraint in data["constraints"]],
            scope=data["scope"],
            expressions=data["expressions"],
            max_checked=data["max_checked"],
            symbol_library=None if data["symbol_library"] is None else SymbolLibrary.from_dict(data["symbol_library"]),
            name=data["name"],
        )
