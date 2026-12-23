"""Shared constants and result dataclasses for SRToolkit.

- **Symbol types** (``VAR``, ``CONST``, ``FN``, ``OP``, ``LIT``) tag the entries of a
  [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary].
- **Precedence levels** (``OP_ADDITIVE``, ``OP_MULTIPLICATIVE``, ``OP_POWER``, ``FN_PREFIX``,
  ``FN_POSTFIX``, ``LEAF``) order symbols for parsing and printing. Custom operators can use values
  between the levels.
- [ModelResult][SRToolkit.utils.types.ModelResult] (one evaluated expression) and
  [EvalResult][SRToolkit.utils.types.EvalResult] (one SR run) hold experiment outcomes. Each model
  has a [Status][SRToolkit.utils.types.Status]. Both save to JSON through
  [serialization][SRToolkit.utils.serialization].
  [CheckResult][SRToolkit.utils.types.CheckResult] is the outcome of one check of an
  [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint]; a
  ``ModelResult`` saves the failed advisory ones. The trace-based metrics of ``EvalResult``, compact
  results ([RunSummary][SRToolkit.utils.types.RunSummary]) and checkpoints are explained in
  [evaluator][SRToolkit.evaluation.evaluator].
"""

import bisect
import dataclasses
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from .serialization import from_json_safe, to_json_safe

if TYPE_CHECKING:
    # Imported for annotations only: free_constants imports symbol_library, which imports this module.
    from SRToolkit.evaluation.model_store import ModelStore

    from .expression import Expression
    from .free_constants import Constant
    from .symbol_library import SymbolLibrary

VAR = "var"
"""Symbol type of a variable (e.g. ``X_0``)."""
CONST = "const"
"""Symbol type of a free constant whose value is fitted (e.g. ``C``)."""
FN = "fn"
"""Symbol type of a function (e.g. ``sin``, or postfix ``^2``)."""
OP = "op"
"""Symbol type of a binary operator (e.g. ``+``)."""
LIT = "lit"
"""Symbol type of a named constant, a symbol with a fixed value (e.g. ``pi``, ``e``)."""
VALID_SYMBOL_TYPES: set[str] = {VAR, CONST, FN, OP, LIT}
"""The set of valid symbol types: ``VAR``, ``CONST``, ``FN``, ``OP`` and ``LIT``."""

OP_ADDITIVE = 100
"""Precedence of additive operators (``+``, ``-``)."""
OP_MULTIPLICATIVE = 200
"""Precedence of multiplicative operators (``*``, ``/``)."""
OP_POWER = 300
"""Precedence of the power operator (``^``)."""

FN_PREFIX = 1000
"""Precedence of prefix functions (``sin(E)``). It is higher than every operator precedence."""
FN_POSTFIX = -1000
"""Precedence of postfix functions (``E^2``). Negative: any function precedence ``<= 0`` makes a
function postfix."""

LEAF = 1000
"""Precedence stored for atoms (``VAR``, ``CONST``, ``LIT``). Atoms never take part in precedence
comparisons. The large value prevents spurious parentheses if a high-precedence operator is added."""

Status = Literal["ok", "invalid", "rejected", "undefined", "error"]
"""
Outcome of evaluating one expression, stored as [ModelResult.status][SRToolkit.utils.types.ModelResult].

- ``"ok"``: scored, with a finite error.
- ``"invalid"``: not a well-formed expression; the parser raised an
  [ExpressionParseError][SRToolkit.utils.expression_tree.ExpressionParseError].
- ``"rejected"``: well-formed, but it fails a check of a required constraint of the evaluator (by
  default the ``max_constants`` / ``max_expr_length`` limits), or the ranking function rejected it.
  A failed pre-check means it was not scored; a failed post-check means it was scored and its fit
  kept, but its error is still ``+inf``.
- ``"undefined"``: scored, but the ranking function gave a non-finite error, e.g. because the
  expression is undefined at some inputs (``sqrt`` of a negative number, ``log(0)``) or
  overflows. For RMSE this describes the fitted model: other constants might have been fine.
- ``"error"``: the ranking function, or a check of a required constraint, raised an exception for
  a well-formed expression. This is a failure of the evaluation, not of the expression.

Every status except ``"ok"`` gets the error ``+inf``.
"""

STATUSES: tuple[str, ...] = get_args(Status)
"""The values of [Status][SRToolkit.utils.types.Status], in the same order. This is also the key order
of [status_counts][SRToolkit.utils.types.EvalResult.status_counts]."""


def _add_augmentation(augmentations: dict[str, dict[str, Any]], name: str, data: dict[str, Any], aug_type: str) -> None:
    # Shared body of ModelResult/EvalResult.add_augmentation: store a shallow copy under the first
    # free key among name, name_1, name_2, ...
    resolved = name
    counter = 1
    while resolved in augmentations:
        resolved = f"{name}_{counter}"
        counter += 1
    augmentations[resolved] = {**data, "_type": aug_type}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one check of an [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint].

    A constraint's ``pre_check`` / ``post_check`` returns one with ``passed``, ``message`` and
    ``amount`` set. The [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] records a copy with
    ``constraint`` and ``stage`` filled in.

    Attributes:
        passed: Whether the expression satisfies the constraint. ``True`` also when the check is
            not implemented.
        message: Why the check failed (e.g. ``"9 constants, limit 8"``); may be empty.
        amount: How far outside the constraint the expression is, in the constraint's own unit
            (e.g. ``1.0`` for one constant too many). The built-in constraints return ``0.0`` when
            the check passes and a positive value when it fails.
        implemented: ``False`` if the constraint has no such check.
        constraint: The class name of the constraint that produced it, filled in by the
            evaluator; ``""`` otherwise.
        stage: ``"pre"`` or ``"post"``, filled in by the evaluator; ``""`` otherwise.
        error: ``"<ExceptionType>: <message>"`` if the check raised, ``None`` otherwise (see
            [Checks that raise][SRToolkit.utils.expression_constraints]). Such a result says
            nothing about the expression; leave it out when counting violations.

    Examples:
        >>> CheckResult().passed
        True
        >>> CheckResult(passed=False, message="9 constants, limit 8", amount=1.0).amount
        1.0
    """

    passed: bool = True
    message: str = ""
    amount: float = 0.0
    implemented: bool = True
    constraint: str = ""
    stage: str = ""
    error: str | None = None


@dataclass
class ModelResult:
    """One evaluated expression: an entry of [EvalResult.all_models][SRToolkit.utils.types.EvalResult].

    Two models are equal when their [to_dict][SRToolkit.utils.types.ModelResult.to_dict] are equal.

    Attributes:
        expr: Token list representing the expression, e.g. ``["C", "*", "X_0"]``.
        error: The score of the ranking function (e.g. RMSE or BED); lower is better. ``+inf``
            unless ``status`` is ``"ok"``.
        parameters: Fitted values, one per parameter in the order of
            [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels], shape
            ``(n_parameters,)``, fixed values included. Set by rankings that fit parameters
            (RMSE) and by a refit after the search; ``None`` when nothing was fitted.
        ranking_data: Extra data from the ranking function (the ``extra`` dict of its
            [RankingResult][SRToolkit.evaluation.ranking.RankingResult]); empty if it gave none.
        augmentations: Per-augmenter data keyed by augmenter name, added by
            [ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter]s via
            [add_augmentation][SRToolkit.utils.types.ModelResult.add_augmentation].
        status: How the evaluation ended; see [Status][SRToolkit.utils.types.Status].
        status_detail: Why the status is not ``"ok"``: the parse error, the failed check of a
            required constraint (e.g. ``"MaxConstants: 9 constants, limit 8"``), the exception, or the
            non-finite score. ``None`` for ``"ok"``.
        advisory_violations: The failed checks of the evaluator's advisory constraints, as
            [CheckResult][SRToolkit.utils.types.CheckResult]s with ``constraint`` and ``stage``
            filled in; empty if none failed. They never affect ``error``. See
            [expression_constraints][SRToolkit.utils.expression_constraints].
        free_constants: The specs ``parameters`` were fitted under (priors, bounds, fixed values),
            as [Constant][SRToolkit.utils.free_constants.Constant]s sorted by label; ``None`` when
            no specs were given. Parameters without a spec, and a spec's unset fields, used
            [EvalResult.default_constant][SRToolkit.utils.types.EvalResult].
        search_error: The error the search found, if the constants were changed after it (see
            [Reevaluation][SRToolkit.evaluation.evaluator]); ``None`` if they were not. Equal to
            ``error`` for a ranking without targets (BED), which does not score constants.
        search_parameters: The ``parameters`` the search found, if ``search_error`` is set;
            ``None`` if it fitted none.

    Examples:
        >>> result = ModelResult(expr=["C", "*", "X_0"], error=0.42)
        >>> result.error, result.status
        (0.42, 'ok')
    """

    expr: list[str]
    error: float
    parameters: "np.ndarray | None" = None
    ranking_data: dict[str, Any] = field(default_factory=dict)
    augmentations: dict[str, dict[str, Any]] = field(default_factory=dict)
    status: Status = "ok"
    status_detail: str | None = None
    advisory_violations: list[CheckResult] = field(default_factory=list)
    free_constants: tuple["Constant", ...] | None = None
    search_error: float | None = None
    search_parameters: "np.ndarray | None" = None

    def __eq__(self, other: object) -> bool:
        """Return whether both models have the same [to_dict][SRToolkit.utils.types.ModelResult.to_dict]."""
        # Field-wise dataclass equality raises for arrays with several elements; to_dict does not.
        if not isinstance(other, ModelResult):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def add_augmentation(self, name: str, data: dict[str, Any], aug_type: str) -> None:
        """Attach augmentation data produced by a [ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter].

        ``data`` is stored in [augmentations][SRToolkit.utils.types.ModelResult] under ``name``, with
        ``"_type"`` set to ``aug_type``. If ``name`` is taken, the first free key among ``name_1``,
        ``name_2``, … is used, so existing data is never overwritten.

        Args:
            name: Key under which the augmentation is stored.
            data: Augmentation data. Its values must be ones that can be saved (see
                [serialization][SRToolkit.utils.serialization]), or
                [to_dict][SRToolkit.utils.types.ModelResult.to_dict] raises ``TypeError``.
            aug_type: Augmenter class name, stored under ``"_type"``.

        Examples:
            >>> result = ModelResult(expr=["X_0"], error=0.1)
            >>> result.add_augmentation("latex", {"value": "$X_0$"}, "LaTeXAugmenter")
            >>> result.augmentations["latex"]
            {'value': '$X_0$', '_type': 'LaTeXAugmenter'}
        """
        _add_augmentation(self.augmentations, name, data, aug_type)

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary of this model result.

        Returns:
            A dictionary that ``json.dump`` can write, with one entry per field;
            [from_dict][SRToolkit.utils.types.ModelResult.from_dict] restores the model from it.

        Raises:
            TypeError: If ``parameters``, ``ranking_data`` or ``augmentations`` hold a value that
                cannot be saved (see [serialization][SRToolkit.utils.serialization]); the message
                gives its path, e.g. ``ranking_data['z']``.

        See Also:
            - [ModelResult.from_dict][SRToolkit.utils.types.ModelResult.from_dict]: load the model again.

        Examples:
            >>> ModelResult(expr=["X_0", "+", "C"], error=0.25).to_dict()["error"]
            0.25
        """
        return self._to_dict("")

    def _to_dict(self, prefix: str) -> dict:
        # to_dict with ``prefix`` (e.g. "all_models[3].") prepended to the paths in error messages.
        return {
            "expr": self.expr,
            "error": float(self.error),
            "parameters": to_json_safe(self.parameters, f"{prefix}parameters"),
            "ranking_data": to_json_safe(self.ranking_data, f"{prefix}ranking_data"),
            "augmentations": to_json_safe(self.augmentations, f"{prefix}augmentations"),
            "status": self.status,
            "status_detail": self.status_detail,
            "advisory_violations": [
                to_json_safe(dataclasses.asdict(r), f"{prefix}advisory_violations[{i}]")
                for i, r in enumerate(self.advisory_violations)
            ],
            "free_constants": (
                None
                if self.free_constants is None
                else to_json_safe([c.to_dict() for c in self.free_constants], f"{prefix}free_constants")
            ),
            "search_error": None if self.search_error is None else float(self.search_error),
            "search_parameters": to_json_safe(self.search_parameters, f"{prefix}search_parameters"),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelResult":
        """Rebuild a model result from the output of [to_dict][SRToolkit.utils.types.ModelResult.to_dict].

        Args:
            data: Dictionary produced by ``to_dict``, possibly after a JSON round trip.

        Returns:
            The reconstructed model.

        Raises:
            ValueError: If ``data`` lacks a required field (the message names it; a missing
                ``status`` means it was saved by SRToolkit 1.x) or its ``status`` is not one of
                [STATUSES][SRToolkit.utils.types.STATUSES].
            ImportError: If the prior of a saved spec cannot be imported.

        See Also:
            - [ModelResult.to_dict][SRToolkit.utils.types.ModelResult.to_dict]: save the model.

        Examples:
            >>> result = ModelResult(expr=["X_0", "+", "C"], error=0.25)
            >>> ModelResult.from_dict(result.to_dict()).expr
            ['X_0', '+', 'C']
        """
        # Models saved before 2.1.0 have no search_error and search_parameters.
        data = {"search_error": None, "search_parameters": None, **data}
        _check_fields(data, cls, "ModelResult.from_dict")
        if data["status"] not in STATUSES:
            raise ValueError(f"[ModelResult.from_dict] Unknown status {data['status']!r}; expected one of {STATUSES}.")
        # Imported here: free_constants imports symbol_library, which imports this module.
        from .free_constants import Constant

        specs = data["free_constants"]
        return cls(
            expr=data["expr"],
            error=data["error"],
            parameters=from_json_safe(data["parameters"]),
            ranking_data=from_json_safe(data["ranking_data"]),
            augmentations=from_json_safe(data["augmentations"]),
            status=data["status"],
            status_detail=data["status_detail"],
            advisory_violations=[CheckResult(**r) for r in data["advisory_violations"]],
            free_constants=None if specs is None else tuple(Constant.from_dict(c) for c in from_json_safe(specs)),
            search_error=data["search_error"],
            search_parameters=from_json_safe(data["search_parameters"]),
        )


@dataclass
class RunSummary:
    """What an [EvalResult][SRToolkit.utils.types.EvalResult] keeps of a run instead of all its models.

    Made by ``get_results(keep_all_models=False)`` (see
    [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]) and
    stored in [EvalResult.summary][SRToolkit.utils.types.EvalResult]. Each field equals what the full
    result would give, so the methods of ``EvalResult`` answer the same with either.

    Attributes:
        num_evaluated: The number of distinct models evaluated.
        evaluation_calls: The number of counted calls (the length of the trace).
        incumbents: One ``(call_number, model_index, model)`` per call where the best finite error
            strictly improved, in call order: as
            [best_so_far][SRToolkit.utils.types.EvalResult.best_so_far], with each model as the
            search found it. ``model_index`` is the model's position in the full run (and in its
            checkpoint).
        status_counts: The number of distinct models with each status, as ``status_counts()``.
        call_status_counts: The number of counted calls with each status, as
            ``status_counts(per="call")``.
        pareto_front: The models of [pareto_front][SRToolkit.utils.types.EvalResult.pareto_front].
    """

    num_evaluated: int
    evaluation_calls: int
    incumbents: list[tuple[int, int, ModelResult]]
    status_counts: dict[str, int]
    call_status_counts: dict[str, int]
    pareto_front: list[ModelResult]


def _check_fields(data: dict, cls: type, where: str) -> None:
    # Every dataclass field is saved by to_dict, so a missing one means another SRToolkit version.
    missing = [f.name for f in dataclasses.fields(cls) if f.init and f.name not in data]
    if missing:
        raise ValueError(
            f"[{where}] The saved data lacks the field(s) {', '.join(missing)}: it was saved by another "
            "SRToolkit version and cannot be loaded. Rerun the experiment."
        )


def _search_error(model: ModelResult) -> float:
    return model.error if model.search_error is None else model.search_error


def _ranking_key(model: ModelResult) -> tuple[bool, float, int, float]:
    # Non-finite errors (failed models, or NaN in hand-built results) sort after every finite one;
    # NaN compares false with everything, so the flag leads and the error slot is a placeholder.
    # Among equal errors, shorter expressions come first, then those with the lower search error (a
    # compact result has no evaluation order to break ties by, only the order of the search errors).
    failed = not math.isfinite(model.error)
    return failed, 0.0 if failed else model.error, len(model.expr), 0.0 if failed else _search_error(model)


def _model_key(model: ModelResult) -> tuple[tuple[str, ...], str]:
    """Return what identifies a model: its tokens and its constant specs."""
    # Imported here: free_constants imports symbol_library, which imports this module.
    from .free_constants import _spec_key

    return tuple(model.expr), _spec_key(model.free_constants)


def _front(models: Iterable[ModelResult]) -> list[ModelResult]:
    # The error-length Pareto front of models (see EvalResult.pareto_front).
    best: dict[int, ModelResult] = {}  # per length, the first of the best-ranked models with a finite error
    for model in models:
        length = len(model.expr)
        if math.isfinite(model.error) and (length not in best or _ranking_key(model) < _ranking_key(best[length])):
            best[length] = model
    front: list[ModelResult] = []
    for length in sorted(best):
        if not front or best[length].error < front[-1].error:
            front.append(best[length])
    return front


@dataclass
class EvalResult:
    """Result of a single SR experiment, as returned by ``Results[i]``.

    The stored data is the list of evaluated models and the evaluation trace; summary values
    such as ``min_error``, ``best_expr``, ``best_expression``, ``success`` and ``top_models()`` are
    derived from them.

    Constants can be fitted better after the search (see
    [Reevaluation][SRToolkit.evaluation.evaluator]). The values above and ``pareto_front()`` then use
    the new errors, while ``best_so_far()``, ``calls_to_threshold()`` and ``best_error_within()``
    describe the search. So a run can succeed without its search having reached the threshold.

    Do not modify or replace models after construction, or the summaries can be stale.

    A result of a long run can instead keep only its top models and a
    [RunSummary][SRToolkit.utils.types.RunSummary] (``keep_all_models=False``, see
    [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]); its
    methods then give the same answers, except where noted. All models of such a run stay in its
    checkpoint, if it was kept (see
    [open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint]).

    Attributes:
        all_models: All evaluated models, in the order they were first evaluated. With a
            ``summary``, only the ``top_k`` best models, best first.
        trace: For each counted call to ``evaluate_expr``, in order, the index into ``all_models``
            of the requested model; cache hits repeat an index (see
            [Evaluation trace][SRToolkit.evaluation.evaluator]). Empty with a ``summary``.
        approach_name: Name of the SR approach, or empty string if not provided.
        success_threshold: The experiment succeeds if an error strictly below this is found.
            ``None`` if not set.
        top_k: Default number of models returned by ``top_models()``. ``0`` means none; negative
            means all models.
        dataset_name: Name of the dataset. ``None`` if not provided.
        metadata: The evaluator's metadata without ``dataset_name`` (e.g. model name, seed, and
            the dataset's metadata under ``"dataset_metadata"``). ``None`` if there is none.
        wall_time: Seconds the run took, all sessions of a resumed run together (see
            [Evaluator.wall_time][SRToolkit.evaluation.evaluator.Evaluator.wall_time]). ``None``
            if not known.
        augmentations: Per-augmenter data keyed by augmenter name, added by
            [ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter]s via
            [add_augmentation][SRToolkit.utils.types.EvalResult.add_augmentation].
        default_constant: The run's default spec (a
            [Constant][SRToolkit.utils.free_constants.Constant] template), used for every parameter
            without a spec of its own. ``Expression(model.expr, symbol_library,
            model.free_constants).resolve(result.default_constant)`` gives the complete specs of a
            saved model (see [Expression.resolve][SRToolkit.utils.expression.Expression.resolve]).
        stop_reason: Why the run ended, e.g. ``"max_evaluations"``, ``"success_threshold"`` or
            ``"returned"`` (see [Stopping][SRToolkit.evaluation.evaluator]).
        summary: What is kept of the run instead of all its models, or ``None`` if
            ``all_models`` and ``trace`` are complete.
        checkpoint: The run's checkpoint, ``{"path": ..., "fingerprint": ...}``, used by
            [open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint]. ``None`` if the
            checkpoint file was not kept, and in results from ``get_results``.
        limits: The run's limit segments: one for its start and one per
            [extension][SRToolkit.dataset.dataset.Dataset.extend_run] that changed something (see
            [Extending runs][SRToolkit.evaluation.evaluator]). Check
            [extended][SRToolkit.utils.types.EvalResult.extended] beside ``stop_reason`` before
            comparing runs.
        skips: How many expressions the approach skipped without evaluating them, by reason (see
            [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip]), e.g.
            ``{"evaluated": 12}``.
        symbol_library: The library the run's expressions are written in. ``None`` if not known
            (e.g. results saved by SRToolkit 2.0); the library active when it is needed (e.g. when
            ``best_expression`` is read) is then used (see [symbol_library][SRToolkit.utils.symbol_library]).
            Not compared by ``==``.
        deterministic: Whether the run's scores are reproducible for its seed, across runs and
            processes. ``False`` if the ranking of any session, or an estimator that refitted the
            constants, was not deterministic (e.g. it runs on a GPU). ``True`` for results saved
            before the field existed. See
            [RankingFunction.deterministic][SRToolkit.evaluation.ranking.RankingFunction.deterministic].

    See Also:
        - [Results][SRToolkit.evaluation.results.Results]: the results of several runs.
        - [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]: make one.

    Examples:
        >>> models = [ModelResult(expr=["X_0"], error=0.5), ModelResult(expr=["C", "*", "X_0"], error=0.05)]
        >>> result = EvalResult(
        ...     all_models=models,
        ...     trace=[0, 1, 0],
        ...     approach_name="MyApproach",
        ...     success_threshold=0.1,
        ... )
        >>> result.best_expr, result.min_error, result.success
        ('C*X_0', 0.05, True)
    """

    all_models: list[ModelResult]
    trace: list[int]
    approach_name: str
    success_threshold: float | None = None
    top_k: int = 100
    dataset_name: str | None = None
    metadata: dict | None = None
    wall_time: float | None = None
    augmentations: dict[str, dict[str, Any]] = field(default_factory=dict)
    default_constant: "Constant | None" = None
    stop_reason: str | None = None
    summary: RunSummary | None = None
    checkpoint: dict[str, Any] | None = None
    limits: list[dict[str, Any]] = field(default_factory=list)
    skips: dict[str, int] = field(default_factory=dict)
    symbol_library: "SymbolLibrary | None" = field(default=None, compare=False)
    deterministic: bool = True

    def _ranking(self) -> list[int]:
        # Indices into all_models from best to worst. The sort is stable, so models that tie on
        # error and length keep their first-seen order.
        return sorted(range(len(self.all_models)), key=lambda i: _ranking_key(self.all_models[i]))

    def _incumbents(self) -> list[tuple[int, int, float]]:
        # (call_number, model_index, error) where the best finite error of the search strictly improved.
        if self.summary is not None:
            return [(call, index, model.error) for call, index, model in self.summary.incumbents]
        history: list[tuple[int, int, float]] = []
        for call, index in enumerate(self.trace, start=1):
            error = _search_error(self.all_models[index])
            if math.isfinite(error) and (not history or error < history[-1][2]):
                history.append((call, index, error))
        return history

    def _replace_models(self, models: Sequence[ModelResult]) -> None:
        # Put models, which are new versions of the run's models with errors no higher, in place of
        # the old ones.
        new = {_model_key(model): model for model in models}
        if self.summary is None:
            self.all_models = [new.get(_model_key(model), model) for model in self.all_models]
            return
        # The models that were not kept are worse than the kept ones, so the new top models and
        # front are among those.
        kept = {_model_key(model): model for model in [*self.all_models, *self.summary.pareto_front]} | new
        self.all_models = sorted(kept.values(), key=_ranking_key)[: self.top_k]
        self.summary.pareto_front = _front(kept.values())

    @property
    def extended(self) -> bool:
        """Whether the run was extended with new limits: ``limits`` has more than one segment.

        An extended run may differ from one that had its final limits from the start: e.g. an
        approach that reads its budget ran its first segment under the old one.
        """
        return len(self.limits) > 1

    @property
    def num_evaluated(self) -> int:
        """Number of distinct models evaluated (an expression with its specs).

        ``len(all_models)``, or ``summary.num_evaluated`` for a compact result.
        """
        return len(self.all_models) if self.summary is None else self.summary.num_evaluated

    @property
    def evaluation_calls(self) -> int:
        """Number of counted calls to ``evaluate_expr``, cache hits included.

        ``len(trace)``, or ``summary.evaluation_calls`` for a compact result.
        """
        return len(self.trace) if self.summary is None else self.summary.evaluation_calls

    def top_models(self, k: int | None = None) -> list[ModelResult]:
        """Return the ``k`` best models, best first.

        Models are sorted by error, with failed models (non-finite error) last. Ties are broken by
        length (fewer tokens first), then by the error the search found (``search_error``, or ``error``
        if unchanged), then by the order of first evaluation.

        Args:
            k: Number of models to return. Defaults to ``top_k``. A negative value returns all
                models (with a ``summary``, the ``top_k`` kept ones).

        Returns:
            The best ``k`` models, best first.

        See Also:
            - [pareto_front][SRToolkit.utils.types.EvalResult.pareto_front]: the best model of each
              length.

        Examples:
            >>> models = [ModelResult(expr=["X_0"], error=0.5), ModelResult(expr=["X_1"], error=0.1)]
            >>> result = EvalResult(all_models=models, trace=[0, 1], approach_name="", top_k=1)
            >>> [m.expr for m in result.top_models()]
            [['X_1']]
        """
        if k is None:
            k = self.top_k
        ranking = self._ranking()
        if 0 <= k < len(ranking):
            ranking = ranking[:k]
        return [self.all_models[i] for i in ranking]

    @property
    def min_error(self) -> float:
        """Lowest finite error across all models of the run.

        ``+inf`` if every model failed, ``nan`` if no model was evaluated.
        """
        ranking = self._ranking()
        if not ranking:
            return float("nan")
        error = self.all_models[ranking[0]].error
        return error if math.isfinite(error) else float("inf")

    @property
    def best_expr(self) -> str:
        """Tokens of ``top_models(1)[0]`` joined without a separator (e.g. ``"C*X_0"``).

        If every model failed, this is still the top-ranked failed model. Empty if no model was evaluated.
        """
        ranking = self._ranking()
        return "".join(self.all_models[ranking[0]].expr) if ranking else ""

    @property
    def best_expression(self) -> "Expression | None":
        """``top_models(1)[0]`` as an [Expression][SRToolkit.utils.expression.Expression] in ``symbol_library``.

        It carries the model's ``free_constants``, so it can be passed directly to e.g.
        [simplify][SRToolkit.utils.expression_simplifier.simplify]. Its specs are not resolved; see
        ``default_constant``. If every model failed, this is still the top-ranked failed model.
        ``None`` if no model was evaluated.
        """
        # Imported here: expression imports symbol_library, which imports this module.
        from .expression import Expression

        ranking = self._ranking()
        if not ranking:
            return None
        model = self.all_models[ranking[0]]
        return Expression(model.expr, self.symbol_library, model.free_constants)

    @property
    def success(self) -> bool:
        """Whether ``min_error < success_threshold``; ``False`` if no threshold is set."""
        return self.success_threshold is not None and bool(self.min_error < self.success_threshold)

    def best_so_far(self) -> list[tuple[int, int]]:
        """Return the counted calls at which the search's best error strictly improved (the incumbent history).

        Failed models (non-finite error) never become the incumbent. Only a strictly lower error
        counts, so after a tie broken by length, or a refit, the last entry need not be
        ``top_models(1)[0]``.

        Returns:
            A list of ``(call_number, model_index)`` pairs, where ``call_number`` is 1-based and
            ``model_index`` indexes into ``all_models``; with a ``summary``, it indexes the full
            run's models, as in its checkpoint. Empty if no model was scored successfully.

        See Also:
            - [calls_to_threshold][SRToolkit.utils.types.EvalResult.calls_to_threshold]: calls to reach a threshold.
            - [best_error_within][SRToolkit.utils.types.EvalResult.best_error_within]: best error per budget.

        Examples:
            >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["X_1"], 0.7), ModelResult(["C"], 0.1)]
            >>> result = EvalResult(all_models=models, trace=[0, 1, 0, 2], approach_name="")
            >>> result.best_so_far()
            [(1, 0), (4, 2)]
        """
        return [(call, index) for call, index, _ in self._incumbents()]

    def calls_to_threshold(self, threshold: float | None = None) -> int | None:
        """Return the number of calls the search needed to first reach an error below ``threshold``.

        Uses the errors the search found, so it can be ``None`` for a run whose ``success`` is
        ``True`` only because of a refit.

        Args:
            threshold: Error threshold. Defaults to ``success_threshold``.

        Returns:
            The 1-based call number at which a model with an error strictly below ``threshold`` was
            first requested, or ``None`` if that never happened. When aggregating over runs, treat
            ``None`` as censored, not missing (see [Evaluation trace][SRToolkit.evaluation.evaluator]).

        Raises:
            ValueError: If ``threshold`` is not given and ``success_threshold`` is ``None``.

        See Also:
            - [best_so_far][SRToolkit.utils.types.EvalResult.best_so_far]: calls where the best error improved.
            - [best_error_within][SRToolkit.utils.types.EvalResult.best_error_within]: best error per budget.

        Examples:
            >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["C"], 0.01)]
            >>> result = EvalResult(all_models=models, trace=[0, 0, 1], approach_name="", success_threshold=0.1)
            >>> result.calls_to_threshold()
            3
        """
        if threshold is None:
            threshold = self.success_threshold
        if threshold is None:
            raise ValueError("[EvalResult.calls_to_threshold] No threshold given and success_threshold is None.")
        # Errors strictly decrease along the incumbents, so the first one below the threshold is the first call.
        return next((call for call, _, error in self._incumbents() if error < threshold), None)

    def best_error_within(self, budgets: Sequence[int]) -> np.ndarray:
        """Return the best error the search found within each of the given numbers of counted calls.

        Args:
            budgets: Numbers of calls.

        Returns:
            Array of shape ``(len(budgets),)`` with the best finite error within each budget, in the
            order of ``budgets``; ``nan`` where no model had been scored successfully yet. A budget
            beyond ``evaluation_calls`` gets the search's best error, which is only an upper bound for
            a run that stopped early (see [Evaluation trace][SRToolkit.evaluation.evaluator]).

        See Also:
            - [best_so_far][SRToolkit.utils.types.EvalResult.best_so_far]: calls where the best error improved.
            - [calls_to_threshold][SRToolkit.utils.types.EvalResult.calls_to_threshold]: calls to reach a threshold.

        Examples:
            >>> models = [ModelResult(["X_1"], 0.5), ModelResult(["C"], 0.1)]
            >>> result = EvalResult(all_models=models, trace=[0, 0, 1], approach_name="")
            >>> result.best_error_within([1, 3])
            array([0.5, 0.1])
        """
        incumbents = self._incumbents()
        calls = [call for call, _, _ in incumbents]
        curve = np.full(len(budgets), np.nan)
        for j, budget in enumerate(budgets):
            position = bisect.bisect_right(calls, budget)  # incumbents found within the budget
            if position > 0:
                curve[j] = incumbents[position - 1][2]
        return curve

    def status_counts(self, per: Literal["unique", "call"] = "unique") -> dict[str, int]:
        """Return the number of models with each [Status][SRToolkit.utils.types.Status].

        Args:
            per: ``"unique"`` counts each model (an expression with its specs) once; ``"call"``
                counts every counted call in the trace, cache hits included.

        Returns:
            A dictionary with one entry per status in the order of
            [STATUSES][SRToolkit.utils.types.STATUSES], zeros included.

        Raises:
            ValueError: If ``per`` is not ``"unique"`` or ``"call"``.

        See Also:
            - [Status][SRToolkit.utils.types.Status]: what each status means.

        Examples:
            >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["X_0", "X_1"], float("inf"), status="invalid")]
            >>> result = EvalResult(all_models=models, trace=[0, 1, 1], approach_name="")
            >>> result.status_counts()
            {'ok': 1, 'invalid': 1, 'rejected': 0, 'undefined': 0, 'error': 0}
            >>> result.status_counts(per="call")["invalid"]
            2
        """
        if per not in ("unique", "call"):
            raise ValueError(f"[EvalResult.status_counts] per must be 'unique' or 'call', got {per!r}.")
        if self.summary is not None:
            return dict(self.summary.status_counts if per == "unique" else self.summary.call_status_counts)
        models = self.all_models if per == "unique" else [self.all_models[i] for i in self.trace]
        counts = {status: 0 for status in STATUSES}
        for model in models:
            counts[model.status] += 1
        return counts

    def pareto_front(self) -> list[ModelResult]:
        """Return the models on the error-complexity Pareto front, shortest first.

        Complexity is the number of tokens (``len(model.expr)``); failed models (non-finite error)
        are excluded. Each model on the front is the best of its length (ties are broken as in
        ``top_models()``) and has a strictly lower error than every shorter one, so its last model is
        ``top_models(1)[0]`` whenever that has a finite error.

        Returns:
            The models on the front, by increasing length. Empty if no model has a finite error.

        See Also:
            - [top_models][SRToolkit.utils.types.EvalResult.top_models]: the best models by error alone.

        Examples:
            >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["X_1"], 0.7), ModelResult(["C", "*", "X_0"], 0.1)]
            >>> result = EvalResult(all_models=models, trace=[0, 1, 2], approach_name="")
            >>> ["".join(m.expr) for m in result.pareto_front()]
            ['X_0', 'C*X_0']
        """
        if self.summary is not None:
            return list(self.summary.pareto_front)
        return _front(self.all_models)

    def open_checkpoint(self, path: "str | os.PathLike | None" = None) -> "ModelStore":
        """Open the run's checkpoint read-only, to reach all its models.

        Its ``models`` and ``trace`` read from the file on demand, so a run of any length can be
        gone through without loading it. Close it when done.

        Args:
            path: Where the checkpoint is now, if it was moved. Defaults to the path in
                ``checkpoint``.

        Returns:
            The checkpoint, opened with ``mode="read"``.

        Raises:
            ValueError: If ``checkpoint`` is ``None``, or the file is not this run's checkpoint,
                e.g. after an [extension][SRToolkit.dataset.dataset.Dataset.extend_run] that
                changed its limits; the message names the settings that differ.
            FileNotFoundError: If no file exists at the path.

        See Also:
            - [ModelStore][SRToolkit.evaluation.model_store.ModelStore]: the returned store.
            - [Results.from_checkpoint][SRToolkit.evaluation.results.Results.from_checkpoint]: load a
              checkpoint as results.
        """
        # Imported here: model_store imports this module.
        from SRToolkit.evaluation.model_store import _LIMIT_KEYS, ModelStore, _fingerprint_changes

        if self.checkpoint is None:
            raise ValueError("[EvalResult.open_checkpoint] This result has no checkpoint reference.")
        target = self.checkpoint["path"] if path is None else path
        store = ModelStore(target, "read")
        try:
            saved = store.get_header("fingerprint", {})
        except BaseException:
            store.close()
            raise
        expected = self.checkpoint["fingerprint"]
        changed = _fingerprint_changes(saved, expected)
        if changed:
            store.close()
            hint = " If the run was extended, use the extended run's results." if set(changed) <= _LIMIT_KEYS else ""
            raise ValueError(
                f"[EvalResult.open_checkpoint] The checkpoint at {os.fspath(target)!r} is of another run: "
                f"these parameters differ: {', '.join(changed)}.{hint}"
            )
        return store

    def add_augmentation(self, name: str, data: dict[str, Any], aug_type: str) -> None:
        """Attach augmentation data produced by a [ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter].

        ``data`` is stored in [augmentations][SRToolkit.utils.types.EvalResult] under ``name``, with
        ``"_type"`` set to ``aug_type``. If ``name`` is taken, the first free key among ``name_1``,
        ``name_2``, … is used, so existing data is never overwritten.

        Args:
            name: Key under which the augmentation is stored.
            data: Augmentation data. Its values must be ones that can be saved (see
                [serialization][SRToolkit.utils.serialization]), or
                [to_dict][SRToolkit.utils.types.EvalResult.to_dict] raises ``TypeError``.
            aug_type: Augmenter class name, stored under ``"_type"``.

        Examples:
            >>> result = EvalResult(all_models=[ModelResult(["X_0"], 0.05)], trace=[0], approach_name="MyApproach")
            >>> result.add_augmentation("complexity", {"value": 3}, "ComplexityAugmenter")
            >>> result.augmentations["complexity"]
            {'value': 3, '_type': 'ComplexityAugmenter'}
        """
        _add_augmentation(self.augmentations, name, data, aug_type)

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary of this evaluation result.

        Returns:
            A dictionary that ``json.dump`` can write, with ``"format_version": 5`` and one entry
            per field; [from_dict][SRToolkit.utils.types.EvalResult.from_dict] restores the result
            from it. It also holds the derived summaries ``min_error``, ``best_expr``,
            ``success``, ``num_evaluated``, ``evaluation_calls`` and ``status_counts``, for reading
            the file directly. ``min_error`` is ``nan`` for a result without models, which
            ``json`` writes as the non-standard token ``NaN``.

        Raises:
            TypeError: If a field holds a value that cannot be saved (see
                [serialization][SRToolkit.utils.serialization]); the message gives its path, e.g.
                ``all_models[3].ranking_data['z']``.

        See Also:
            - [EvalResult.from_dict][SRToolkit.utils.types.EvalResult.from_dict]: load the result again.

        Examples:
            >>> result = EvalResult(all_models=[ModelResult(["X_0"], 0.05)], trace=[0, 0], approach_name="MyApproach")
            >>> d = result.to_dict()
            >>> d["trace"], d["min_error"]
            ([0, 0], 0.05)
        """
        summary = None
        if self.summary is not None:
            summary = {
                "num_evaluated": self.summary.num_evaluated,
                "evaluation_calls": self.summary.evaluation_calls,
                "incumbents": [
                    [call, index, model._to_dict(f"summary.incumbents[{i}].")]
                    for i, (call, index, model) in enumerate(self.summary.incumbents)
                ],
                "status_counts": dict(self.summary.status_counts),
                "call_status_counts": dict(self.summary.call_status_counts),
                "pareto_front": [
                    m._to_dict(f"summary.pareto_front[{i}].") for i, m in enumerate(self.summary.pareto_front)
                ],
            }
        return {
            "format_version": 5,
            "min_error": float(self.min_error),
            "best_expr": self.best_expr,
            "success": self.success,
            "num_evaluated": self.num_evaluated,
            "evaluation_calls": self.evaluation_calls,
            "status_counts": self.status_counts(),
            "approach_name": self.approach_name,
            "dataset_name": self.dataset_name,
            "success_threshold": None if self.success_threshold is None else float(self.success_threshold),
            "top_k": int(self.top_k),
            "metadata": to_json_safe(self.metadata, "metadata"),
            "wall_time": None if self.wall_time is None else float(self.wall_time),
            "stop_reason": self.stop_reason,
            "augmentations": to_json_safe(self.augmentations, "augmentations"),
            "trace": [int(i) for i in self.trace],
            "all_models": [m._to_dict(f"all_models[{i}].") for i, m in enumerate(self.all_models)],
            "default_constant": (
                None
                if self.default_constant is None
                else to_json_safe(self.default_constant.to_dict(), "default_constant")
            ),
            "summary": summary,
            "checkpoint": to_json_safe(self.checkpoint, "checkpoint"),
            "limits": to_json_safe(self.limits, "limits"),
            "skips": to_json_safe(self.skips, "skips"),
            "symbol_library": None if self.symbol_library is None else self.symbol_library.to_dict(),
            "deterministic": bool(self.deterministic),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvalResult":
        """Rebuild an evaluation result from the output of [to_dict][SRToolkit.utils.types.EvalResult.to_dict].

        Args:
            data: Dictionary produced by ``to_dict``, possibly after a JSON round trip. Format 4
                (SRToolkit 2.0) is also read; it has no ``symbol_library``, which is then ``None``.

        Returns:
            The reconstructed result.

        Raises:
            ValueError: If ``format_version`` is not ``4`` or ``5`` (saved by another SRToolkit version),
                ``data`` lacks a required field (the message names it), or a model cannot be loaded (see
                [ModelResult.from_dict][SRToolkit.utils.types.ModelResult.from_dict]).
            ImportError: If the prior of a saved spec cannot be imported.

        See Also:
            - [EvalResult.to_dict][SRToolkit.utils.types.EvalResult.to_dict]: save the result.

        Examples:
            >>> result = EvalResult(all_models=[ModelResult(["X_0"], 0.05)], trace=[0], approach_name="MyApproach")
            >>> EvalResult.from_dict(result.to_dict()).best_expr
            'X_0'
        """
        fmt = data.get("format_version")
        if fmt not in (4, 5):
            if fmt is None:
                raise ValueError(
                    "[EvalResult.from_dict] These results were saved by an older SRToolkit version, without "
                    "an evaluation trace, and cannot be loaded. Rerun the experiment; with ExperimentGrid, "
                    "delete the old result files first, since existing files count as completed jobs."
                )
            raise ValueError(f"[EvalResult.from_dict] Unsupported format_version: {fmt!r}. Expected 4 or 5.")
        # Imported here: free_constants imports symbol_library, which imports this module.
        from .free_constants import Constant
        from .symbol_library import SymbolLibrary

        if fmt == 4:
            data = {**data, "symbol_library": None}
        # Format 5 saved before 2.1.0 has no deterministic; every estimator then was.
        data = {"deterministic": True, **data}

        _check_fields(data, cls, "EvalResult.from_dict")
        default = data["default_constant"]
        summary = data["summary"]
        if summary is not None:
            _check_fields(summary, RunSummary, "EvalResult.from_dict")
            values = {f.name: summary[f.name] for f in dataclasses.fields(RunSummary)}
            values["incumbents"] = [(call, index, ModelResult.from_dict(m)) for call, index, m in values["incumbents"]]
            values["pareto_front"] = [ModelResult.from_dict(m) for m in values["pareto_front"]]
            summary = RunSummary(**values)
        return cls(
            all_models=[ModelResult.from_dict(m) for m in data["all_models"]],
            trace=list(data["trace"]),
            approach_name=data["approach_name"],
            success_threshold=data["success_threshold"],
            top_k=data["top_k"],
            dataset_name=data["dataset_name"],
            metadata=from_json_safe(data["metadata"]),
            wall_time=data["wall_time"],
            augmentations=from_json_safe(data["augmentations"]),
            default_constant=None if default is None else Constant.from_dict(from_json_safe(default)),
            stop_reason=data["stop_reason"],
            summary=summary,
            checkpoint=from_json_safe(data["checkpoint"]),
            limits=from_json_safe(data["limits"]),
            skips=from_json_safe(data["skips"]),
            symbol_library=None if data["symbol_library"] is None else SymbolLibrary.from_dict(data["symbol_library"]),
            deterministic=bool(data["deterministic"]),
        )
