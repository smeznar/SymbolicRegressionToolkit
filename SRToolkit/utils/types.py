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
  ``ModelResult`` saves the failed advisory ones. Compact results
  ([RunSummary][SRToolkit.utils.types.RunSummary]) and checkpoints are explained in
  [evaluator][SRToolkit.evaluation.evaluator].
- [RunHistory][SRToolkit.utils.types.RunHistory] records what an approach did in a run, and
  [Budget][SRToolkit.utils.types.Budget] says when a run ends.

## What is counted

The length of a run can be measured by four counts, each a part of the one before it:

- ``"generated"``: every expression the approach put forward, including skips (expressions it
  discarded without evaluating them);
- ``"proposed"``: the calls to ``evaluate_expr``, including repeats, which return the saved model;
- ``"unique"``: the distinct models;
- ``"scored"``: the distinct models that reached the ranking function, so not those that are
  malformed or were stopped by a pre-check.

``"proposed"`` is the default. ``"scored"`` compares approaches by the expensive part of the work,
and ``"generated"`` also charges them for what they discard.

[Budget][SRToolkit.utils.types.Budget] limits a run by any of these. The ``EvalResult`` methods that
measure progress take them as ``count``, and also ``"steps"``: the number of the
[step][SRToolkit.approaches.approach] in which something was found. A call outside a step belongs to
the last step before it, or to step ``0``.
"""

import bisect
import dataclasses
import math
import numbers
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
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

Count = Literal["generated", "proposed", "unique", "scored"]
"""The ways to measure the length of a run (see [What is counted][SRToolkit.utils.types])."""

COUNTS: tuple[Count, ...] = get_args(Count)
"""The values of [Count][SRToolkit.utils.types.Count], from the widest to the narrowest."""


@dataclass(frozen=True)
class Budget:
    """When a run must end: at the first limit it reaches.

    ``None`` means no limit, so ``Budget()`` never ends a run. The counts are explained in
    [What is counted][SRToolkit.utils.types].

    Args:
        generated: Most expressions put forward, skips included.
        proposed: Most calls to ``evaluate_expr``, repeats included.
        unique: Most distinct models.
        scored: Most distinct models that reach the ranking function.
        steps: Most steps.
        time: Most wall time, in seconds or as a ``datetime.timedelta`` (kept as seconds).

    Raises:
        TypeError: If a limit has the wrong type, e.g. a float for a count.
        ValueError: If a limit is not positive and finite.

    Examples:
        >>> budget = Budget(proposed=1000, scored=200)
        >>> budget.reached({"proposed": 350, "scored": 200})
        'scored'
    """

    generated: int | None = None
    proposed: int | None = None
    unique: int | None = None
    scored: int | None = None
    steps: int | None = None
    time: float | timedelta | None = None

    def __post_init__(self) -> None:
        """Check the limits and bring them to Python numbers."""
        for name, value in vars(self).copy().items():
            if value is None:
                continue
            if name == "time" and isinstance(value, timedelta):
                value = value.total_seconds()
            kind: Any = numbers.Real if name == "time" else numbers.Integral
            if isinstance(value, bool) or not isinstance(value, kind):
                expected = "a number of seconds or a timedelta" if name == "time" else "an int"
                raise TypeError(f"[Budget] {name} must be {expected} or None, got {type(value).__name__}.")
            if not 0 < value < math.inf:
                raise ValueError(f"[Budget] {name} must be positive and finite, or None for no limit; got {value}.")
            object.__setattr__(self, name, float(value) if name == "time" else int(value))

    def reached(self, counts: Mapping[str, int], time: float = 0.0) -> str | None:
        """Return the name of a limit the run has reached, or ``None`` if it may go on.

        Args:
            counts: The counts so far, keyed like
                [EvalResult.counts][SRToolkit.utils.types.EvalResult.counts]; a missing one is ``0``.
            time: The wall time so far, in seconds.

        Returns:
            The name of the limit, e.g. ``"scored"``. If several are reached, the first in the order
            of the arguments.
        """
        for name, limit in vars(self).items():
            if limit is not None and (time if name == "time" else counts.get(name, 0)) >= limit:
                return name
        return None

    def to_dict(self) -> dict[str, int | float | None]:
        """Return the limits as a JSON-safe dictionary."""
        return dict(vars(self))

    @classmethod
    def from_dict(cls, data: dict) -> "Budget":
        """Return the budget saved by [to_dict][SRToolkit.utils.types.Budget.to_dict]."""
        return cls(**data)


def _as_budget(value: Budget | int | None) -> Budget:
    # A budget= argument as a Budget: a plain int limits the proposed calls, None is no limit.
    return value if isinstance(value, Budget) else Budget(proposed=value)


def _budget_of_2_0(max_evaluations: int) -> Budget:
    # The budget of a file saved by SRToolkit 2.0, where a negative max_evaluations was no limit.
    return Budget(proposed=None if max_evaluations < 0 else max_evaluations)


@dataclass(eq=False)
class RunHistory:
    """What an approach did in a run, in order: one row per call to ``evaluate_expr`` or skip.

    Use it for analysis by step or by skip; the methods of
    [EvalResult][SRToolkit.utils.types.EvalResult] cover the usual measures. The columns are integer
    arrays of the same length, e.g. ``history.idx[history.step == 3]`` are the models of step 3.
    ``==`` ignores ``step_times``.

    Attributes:
        step: The step of each row, counted from 1; ``-1`` outside a step.
        idx: The index of each row's model in the run's models; ``-1`` for a skipped expression that
            was never evaluated.
        skip: ``-1`` for a call; for a skip, the index of its reason in ``reasons``.
        reasons: The reasons for skips, in the order they first appeared.
        step_times: The run's wall time in seconds at the end of each step; ``nan`` for a last step
            that was cut short, which ended with the run (see
            [EvalResult.wall_time][SRToolkit.utils.types.EvalResult]).
        unplaced_skips: Skips by reason whose place in the order is not known (results saved by
            SRToolkit 2.0).

    Examples:
        >>> history = RunHistory(step=[1, 1, 2], idx=[0, -1, 0], skip=[-1, 0, -1], reasons=["rejected"])
        >>> history.skips, history.idx[history.step == 2].tolist()
        ({'rejected': 1}, [0])
    """

    step: np.ndarray = field(default_factory=lambda: np.empty(0))
    idx: np.ndarray = field(default_factory=lambda: np.empty(0))
    skip: np.ndarray = field(default_factory=lambda: np.empty(0))
    reasons: list[str] = field(default_factory=list)
    step_times: np.ndarray = field(default_factory=lambda: np.empty(0))
    unplaced_skips: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Bring the columns to arrays."""
        for name in ("step", "idx", "skip"):
            setattr(self, name, np.array(getattr(self, name), dtype=np.int32))
        self.step_times = np.array(self.step_times, dtype=float)

    @classmethod
    def from_calls(cls, calls: Sequence[int]) -> "RunHistory":
        """Return the history of a run given only its calls.

        Use it to build an [EvalResult][SRToolkit.utils.types.EvalResult] from the results of another
        tool.

        Args:
            calls: The index of the model each call evaluated, in order; a repeated index is a
                repeated call.

        Returns:
            A history without skips and steps.
        """
        return cls(step=np.full(len(calls), -1), idx=np.array(calls), skip=np.full(len(calls), -1))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RunHistory):
            return NotImplemented
        return {**self.to_dict(), "step_times": None} == {**other.to_dict(), "step_times": None}

    @property
    def skips(self) -> dict[str, int]:
        """The number of skips by reason, in the order of ``reasons``."""
        counts = np.bincount(self.skip[self.skip >= 0], minlength=len(self.reasons)).tolist()
        return {**self.unplaced_skips, **dict(zip(self.reasons, counts))}

    def _first_calls(self) -> np.ndarray:
        # Mask of the rows that are the first call of their model.
        first = np.zeros(len(self.idx), dtype=bool)
        calls = np.flatnonzero(self.skip < 0)
        first[calls[np.unique(self.idx[calls], return_index=True)[1]]] = True
        return first

    def to_dict(self) -> dict[str, Any]:
        """Return the history as a JSON-safe dictionary."""
        return {
            "step": self.step.tolist(),
            "idx": self.idx.tolist(),
            "skip": self.skip.tolist(),
            "reasons": list(self.reasons),
            "step_times": [None if math.isnan(t) else t for t in self.step_times.tolist()],
            "unplaced_skips": to_json_safe(self.unplaced_skips, "history.unplaced_skips"),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RunHistory":
        """Return the history saved by [to_dict][SRToolkit.utils.types.RunHistory.to_dict]."""
        return cls(**{**data, "unplaced_skips": dict(data["unplaced_skips"])})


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
            (e.g. ``1.0`` for one constant too many). ``pre_check`` and ``post_check`` of the
            built-in constraints return ``0.0`` when they pass and a positive value when they fail.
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
            (RMSE); ``None`` when nothing was fitted. Like ``error``, the search's: a refit after it
            sets ``refitted_error`` and ``refitted_parameters``.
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
        refitted_error: The error with the constants of a refit after the search, if they were kept (see
            [Reevaluation][SRToolkit.evaluation.evaluator]); otherwise ``None``. Equal to ``error``
            for a ranking without targets (BED), which does not score constants.
        refitted_parameters: The constants of that refit; ``None`` if ``refitted_error`` is.
        scored: Whether the model reached the ranking function, even if that then failed. ``None`` if
            not known, e.g. for a rejected model saved by SRToolkit 2.0.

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
    refitted_error: float | None = None
    refitted_parameters: "np.ndarray | None" = None
    scored: bool | None = None

    @property
    def best_error(self) -> float:
        """``refitted_error`` if the model was refitted, otherwise ``error``."""
        return self.error if self.refitted_error is None else self.refitted_error

    @property
    def best_parameters(self) -> "np.ndarray | None":
        """The constants of ``best_error``: ``refitted_parameters`` or ``parameters``."""
        return self.parameters if self.refitted_error is None else self.refitted_parameters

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
            "refitted_error": None if self.refitted_error is None else float(self.refitted_error),
            "refitted_parameters": to_json_safe(self.refitted_parameters, f"{prefix}refitted_parameters"),
            "scored": None if self.scored is None else bool(self.scored),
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
        if "search_error" in data:
            # Development versions of 2.1.0 put the refit in error and parameters, the search's here.
            data = dict(data)
            search_error, search_parameters = data.pop("search_error"), data.pop("search_parameters")
            if search_error is not None:
                data |= {"refitted_error": data["error"], "refitted_parameters": data["parameters"]}
                data |= {"error": search_error, "parameters": search_parameters}
        # Models saved before 2.1.0 have no refitted_error, refitted_parameters and scored. A rejected
        # model or one with status "error" may have failed before the ranking or after it.
        scored = {"ok": True, "undefined": True, "invalid": False}.get(data.get("status", ""))
        data = {"refitted_error": None, "refitted_parameters": None, "scored": scored, **data}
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
            refitted_error=data["refitted_error"],
            refitted_parameters=from_json_safe(data["refitted_parameters"]),
            scored=data["scored"],
        )


@dataclass
class RunSummary:
    """What an [EvalResult][SRToolkit.utils.types.EvalResult] keeps of a run instead of all its models.

    Made by ``get_results(keep_all_models=False)`` (see
    [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]) and
    stored in [EvalResult.summary][SRToolkit.utils.types.EvalResult]. Each field equals what the full
    result would give, so the methods of ``EvalResult`` answer the same with either.

    Attributes:
        counts: How long the run was, as [counts][SRToolkit.utils.types.EvalResult.counts].
        skips: The number of skips by reason, as [skips][SRToolkit.utils.types.EvalResult.skips].
        incumbents: One ``(positions, model_index, model)`` for each time the search's best error
            improved, in order, with the model as the search found it. ``positions`` maps each count and
            ``"steps"`` to its value at that point; ``model_index`` is the model's index in the full run
            (and in its checkpoint).
        status_counts: ``status_counts(count)`` for each count it accepts.
        top_models: The ``top_k`` best models, best first.
        pareto_front: The models of [pareto_front][SRToolkit.utils.types.EvalResult.pareto_front].
    """

    counts: dict[str, int | None]
    skips: dict[str, int]
    incumbents: list[tuple[dict[str, int], int, ModelResult]]
    status_counts: dict[str, dict[str, int]]
    top_models: list[ModelResult]
    pareto_front: list[ModelResult]


def _check_fields(data: dict, cls: type, where: str) -> None:
    # Every dataclass field is saved by to_dict, so a missing one means another SRToolkit version.
    missing = [f.name for f in dataclasses.fields(cls) if f.init and f.name not in data]
    if missing:
        raise ValueError(
            f"[{where}] The saved data lacks the field(s) {', '.join(missing)}: it was saved by another "
            "SRToolkit version and cannot be loaded. Rerun the experiment."
        )


def _upgrade_result(data: dict) -> dict:
    # The saved form of a result of format 4 (SRToolkit 2.0) or 5, brought to format 6.
    missing = [name for name in ("trace", "skips", "summary", "limits", "stop_reason") if name not in data]
    if missing:
        raise ValueError(f"[EvalResult.from_dict] The saved data lacks the field(s) {', '.join(missing)}.")
    history = RunHistory.from_calls(data["trace"])
    summary = data["summary"]
    if summary is None:
        history.unplaced_skips = data["skips"]
    else:
        # Only the first call of a model can improve the best error, and models are numbered by it.
        positions = [{"proposed": call, "unique": index + 1} for call, index, _ in summary["incumbents"]]
        if not data["skips"]:
            positions = [{**p, "generated": p["proposed"]} for p in positions]
        summary = {
            "counts": {
                "generated": None if data["skips"] else summary["evaluation_calls"],
                "proposed": summary["evaluation_calls"],
                "unique": summary["num_evaluated"],
                "scored": None,
                "steps": 0,
            },
            "skips": data["skips"],
            "incumbents": [[p, index, model] for p, (_, index, model) in zip(positions, summary["incumbents"])],
            "status_counts": {"proposed": summary["call_status_counts"], "unique": summary["status_counts"]},
            "pareto_front": summary["pareto_front"],
        }
    # The budget takes the place of max_evaluations in the limit segments and stop reasons.
    renamed = {
        "max_evaluations": "budget:proposed",
        "early_stopping:max_evaluations": "early_stopping:budget:proposed",
    }
    limits = [
        {
            "calls": segment["calls"],
            "budget": _budget_of_2_0(segment["max_evaluations"]).to_dict(),
            "success_threshold": segment["success_threshold"],
            "callbacks": segment["callbacks"],
            "previous_stop_reason": renamed.get(segment["previous_stop_reason"], segment["previous_stop_reason"]),
        }
        for segment in from_json_safe(data["limits"])
    ]
    data = {
        **data,
        "history": history.to_dict(),
        "summary": summary,
        "limits": to_json_safe(limits, "limits"),
        "stop_reason": renamed.get(data["stop_reason"], data["stop_reason"]),
    }
    if data["format_version"] == 4:
        data["symbol_library"] = None
    return data


def _ranking_key(model: ModelResult) -> tuple[bool, float, int, float]:
    # Non-finite errors (failed models, or NaN in hand-built results) sort after every finite one;
    # NaN compares false with everything, so the flag leads and the error slot is a placeholder.
    # Among equal errors, shorter expressions come first, then those with the lower search error (a
    # compact result has no evaluation order to break ties by, only the order of the search errors).
    failed = not math.isfinite(model.error)
    return failed, 0.0 if failed else model.best_error, len(model.expr), 0.0 if failed else model.error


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
        if not front or best[length].best_error < front[-1].best_error:
            front.append(best[length])
    return front


@dataclass
class EvalResult:
    """Result of a single SR experiment, as returned by ``Results[i]``.

    The stored data is the list of evaluated models and the history of the run; summary values
    such as ``min_error``, ``best_expr``, ``best_expression``, ``success`` and ``top_models()`` are
    derived from them.

    Constants can be fitted better after the search (see
    [Reevaluation][SRToolkit.evaluation.evaluator]). The values above and ``pareto_front()`` then use
    the new errors, while ``best_so_far()``, ``calls_to_threshold()`` and ``best_error_within()``
    describe the search. So a run can succeed without its search having reached the threshold.

    Do not modify or replace models after construction, or the summaries can be stale.

    A result of a long run can instead keep only a [RunSummary][SRToolkit.utils.types.RunSummary] with its
    top models (``keep_all_models=False``, see
    [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]); its
    methods then give the same answers, except where noted. All models of such a run stay in its
    checkpoint, if it was kept (see
    [open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint]);
    [iter_models][SRToolkit.analysis.runs.iter_models] goes through them for either kind of result.

    Attributes:
        all_models: All evaluated models, in the order they were first evaluated. With a ``summary``
            they were not kept: give ``[]``, and reading it raises ``ValueError``.
        history: Everything the approach put forward, in order (see
            [RunHistory][SRToolkit.utils.types.RunHistory]). Empty with a ``summary``.
        approach_name: Name of the SR approach, or empty string if not provided.
        success_threshold: The experiment succeeds if an error strictly below this is found.
            ``None`` if not set.
        top_k: Default number of models returned by ``top_models()``. ``0`` means none; negative
            means all models.
        dataset_name: Name of the dataset. ``None`` if not provided.
        metadata: The evaluator's metadata without ``dataset_name`` (e.g. model name, and
            the dataset's metadata under ``"dataset_metadata"``). ``None`` if there is none.
        wall_time: Seconds the run took, without the work a resume lost (see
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
        stop_reason: Why the run ended, e.g. ``"budget:proposed"``, ``"success_threshold"`` or
            ``"returned"`` (see [Stopping][SRToolkit.evaluation.evaluator]).
        summary: What is kept of the run instead of all its models, top models included, or ``None`` if
            ``all_models`` and ``history`` are complete.
        checkpoint: The run's checkpoint, ``{"path": ..., "fingerprint": ...}``, used by
            [open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint]. ``None`` if the
            checkpoint file was not kept, and in results from ``get_results``.
        limits: The run's limit segments: one for its start and one per
            [extension][SRToolkit.dataset.dataset.Dataset.extend_run] that changed something (see
            [Extending runs][SRToolkit.evaluation.evaluator]). Check
            [extended][SRToolkit.utils.types.EvalResult.extended] beside ``stop_reason`` before
            comparing runs.
        symbol_library: The library the run's expressions are written in. ``None`` if not known
            (e.g. results saved by SRToolkit 2.0); the library active when it is needed (e.g. when
            ``best_expression`` is read) is then used (see [symbol_library][SRToolkit.utils.symbol_library]).
            Not compared by ``==``.
        deterministic: Whether the run's scores are reproducible for its seed, across runs and
            processes. ``False`` if the ranking of any session, or an estimator that refitted the
            constants, was not deterministic (e.g. it runs on a GPU). ``True`` for results saved
            before the field existed. See
            [RankingFunction.deterministic][SRToolkit.evaluation.ranking.RankingFunction.deterministic].
        ranking: Name of the ranking that scored the run, e.g. ``"rmse"``. ``None`` if it was not
            recorded (e.g. results saved by SRToolkit 2.0).
        targets_accessed: Whether the targets ``y`` were read from the evaluator before evaluation
            stopped (in any session), so the budget does not cover all use of them (see
            [Reading the targets][SRToolkit.evaluation.evaluator]). ``None`` if it was not recorded
            (e.g. results saved by SRToolkit 2.0).
        single_pass: Whether a [SinglePassApproach][SRToolkit.approaches.approach.SinglePassApproach]
            made the run. The budget does not cover what it computes from the targets, so do not
            compare such a run with others by the number of evaluations (see
            [Single-pass approaches][SRToolkit.approaches.approach]). ``None`` if it was not recorded
            (e.g. results saved by SRToolkit 2.0).
        seed: Seed of the run. ``None`` if it had none or it was not recorded (e.g. results saved by
            SRToolkit 2.0).

    See Also:
        - [Results][SRToolkit.evaluation.results.Results]: the results of several runs.
        - [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]: make one.

    Examples:
        >>> models = [ModelResult(expr=["X_0"], error=0.5), ModelResult(expr=["C", "*", "X_0"], error=0.05)]
        >>> result = EvalResult(
        ...     all_models=models,
        ...     history=RunHistory.from_calls([0, 1, 0]),
        ...     approach_name="MyApproach",
        ...     success_threshold=0.1,
        ... )
        >>> result.best_expr, result.min_error, result.success
        ('C*X_0', 0.05, True)
    """

    all_models: list[ModelResult]
    history: RunHistory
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
    symbol_library: "SymbolLibrary | None" = field(default=None, compare=False)
    deterministic: bool = True
    ranking: str | None = None
    targets_accessed: bool | None = None
    single_pass: bool | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        """Check that a result with a summary has no other models."""
        if self.summary is not None:
            if self.all_models:
                raise ValueError(
                    "[EvalResult] with a summary, all_models must be []; put the kept ones in the summary."
                )
            del self.all_models  # reading it then ends in __getattr__

    if not TYPE_CHECKING:  # type checkers would accept any attribute

        def __getattr__(self, name: str) -> Any:
            """Raise for ``all_models`` of a result that did not keep them."""
            if name == "all_models":
                raise ValueError(
                    "[EvalResult.all_models] This result keeps only its best models (keep_all_models=False): use "
                    "top_models() or pareto_front(), or SRToolkit.analysis.iter_models(result) for all models from "
                    "its checkpoint."
                )
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __eq__(self, other: object) -> bool:
        """Return whether all fields but ``symbol_library`` are equal."""
        if not isinstance(other, EvalResult):
            return NotImplemented
        names = [f.name for f in dataclasses.fields(self) if f.compare]
        # vars, since all_models is not there with a summary.
        return [vars(self).get(name) for name in names] == [vars(other).get(name) for name in names]

    def __repr__(self) -> str:
        """Return the fields that the result has."""
        return f"EvalResult({', '.join(f'{name}={value!r}' for name, value in vars(self).items())})"

    def _kept_models(self) -> list[ModelResult]:
        return self.all_models if self.summary is None else self.summary.top_models

    def _ranking(self) -> list[ModelResult]:
        # The kept models from best to worst. The sort is stable, so models that tie on error and length
        # keep their first-seen order.
        return sorted(self._kept_models(), key=_ranking_key)

    def _ranking_by(
        self, by: "str | Callable[[ModelResult], float] | Sequence[str | Callable[[ModelResult], float]]"
    ) -> list[ModelResult]:
        # The models sorted by the criteria of top_models(by=...) before the error. Unlike by error, a
        # model of a compact result's front can come before the kept ones.
        # Imported here: results imports this module.
        from SRToolkit.bundle._relocate import _import_class
        from SRToolkit.evaluation.results import ResultAugmenter

        models = self._kept_models()
        if self.summary is not None:
            kept = {_model_key(model) for model in models}
            models = models + [model for model in self.summary.pareto_front if _model_key(model) not in kept]
        scored = [model for model in models if math.isfinite(model.error)]
        criteria = [by] if isinstance(by, str) or callable(by) else list(by)
        for criterion in criteria:
            if not isinstance(criterion, str) and not callable(criterion):
                raise TypeError(
                    "[EvalResult.top_models] by must be the name of an augmentation, a function of the model or a "
                    f"list of these, got {type(criterion).__name__}."
                )
            if isinstance(criterion, str) and scored:
                names = {name for model in models for name in model.augmentations}
                if criterion not in names:
                    raise ValueError(
                        f"[EvalResult.top_models] no model has the augmentation {criterion!r}; "
                        f"available: {sorted(names)}."
                    )

        def key(model: ModelResult) -> tuple[Any, ...]:
            values: list[tuple[bool, float]] = []
            if not math.isfinite(model.error):
                return True, values, _ranking_key(model)
            for criterion in criteria:
                if not isinstance(criterion, str):
                    value = criterion(model)
                elif criterion in model.augmentations:
                    data = model.augmentations[criterion]
                    value = _import_class(data["_type"], "augmenter", ResultAugmenter).sort_key(data)
                else:
                    value = math.nan
                # nan compares false with everything, so it is replaced and the flag puts it last.
                values.append((True, 0.0) if math.isnan(value) else (False, value))
            return False, values, _ranking_key(model)

        return sorted(models, key=key)

    def _check_count(self, count: str, caller: str, allowed: Sequence[str] = (*COUNTS, "steps")) -> None:
        # Raise ValueError if count is unknown or this run does not know it.
        if count not in allowed:
            raise ValueError(f"[EvalResult.{caller}] count must be one of {', '.join(allowed)}; got {count!r}.")
        if count in COUNTS and self.counts[count] is None:
            why = "the position of its skips" if count == "generated" else "which rejected or failed models were scored"
            raise ValueError(
                f"[EvalResult.{caller}] count {count!r} is not available: this result was saved or built without {why}."
            )
        if count == "steps" and not self.counts["steps"]:
            raise ValueError(f"[EvalResult.{caller}] count 'steps' is not available: the run recorded no steps.")

    def _incumbents(self) -> list[tuple[dict[str, int], int, float]]:
        # (positions, model_index, error) where the best finite error of the search strictly
        # improved; positions as in RunSummary.incumbents.
        if self.summary is not None:
            return [(positions, index, model.error) for positions, index, model in self.summary.incumbents]
        history = self.history
        first = history._first_calls()
        scored = np.array([bool(m.scored) for m in self.all_models], dtype=bool)
        columns = {
            "generated": np.arange(1, len(first) + 1),
            "proposed": np.cumsum(history.skip < 0),
            "unique": np.cumsum(first),
            "scored": np.cumsum([f and scored[i] for f, i in zip(first, history.idx)]),
            "steps": np.maximum.accumulate(np.maximum(history.step, 0)),
        }
        incumbents: list[tuple[dict[str, int], int, float]] = []
        for row in np.flatnonzero(first):
            index = int(history.idx[row])
            error = self.all_models[index].error
            if math.isfinite(error) and (not incumbents or error < incumbents[-1][2]):
                incumbents.append(({name: int(column[row]) for name, column in columns.items()}, index, error))
        return incumbents

    def _replace_models(self, models: Sequence[ModelResult]) -> None:
        # Put models, which are new versions of the run's models with errors no higher, in place of
        # the old ones.
        new = {_model_key(model): model for model in models}
        if self.summary is None:
            self.all_models = [new.get(_model_key(model), model) for model in self.all_models]
            return
        # The models that were not kept are worse than the kept ones, so the new top models and
        # front are among those.
        kept = {_model_key(model): model for model in [*self.summary.top_models, *self.summary.pareto_front]} | new
        self.summary.top_models = sorted(kept.values(), key=_ranking_key)[: self.top_k]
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
        """Number of distinct models evaluated (an expression with its specs), ``counts["unique"]``."""
        return len(self.all_models) if self.summary is None else self.summary.counts["unique"] or 0

    @property
    def evaluation_calls(self) -> int:
        """Number of calls to ``evaluate_expr``, repeats included, ``counts["proposed"]``."""
        return self.counts["proposed"] or 0

    @property
    def counts(self) -> dict[str, int | None]:
        """The length of the run in each count and its number of ``"steps"``.

        The counts are explained in [What is counted][SRToolkit.utils.types]. ``None`` for a count that is not known, which happens only for results built by hand or saved by
        SRToolkit 2.0: ``"generated"`` if the run had skips, ``"scored"`` if it is not known which models
        were scored.
        """
        if self.summary is not None:
            return dict(self.summary.counts)
        history = self.history
        first = history._first_calls()
        scored = [self.all_models[i].scored for i in history.idx[first]]
        return {
            "generated": None if history.unplaced_skips else len(history.idx),
            "proposed": int(np.sum(history.skip < 0)),
            "unique": int(np.sum(first)),
            "scored": None if None in scored else sum(map(bool, scored)),
            "steps": max(len(history.step_times), int(history.step.max(initial=0))),
        }

    @property
    def skips(self) -> dict[str, int]:
        """Number of expressions the approach discarded without evaluating them, by reason.

        For example ``{"evaluated": 12}`` for 12 expressions that had been evaluated before; see
        [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip].
        """
        return dict(self.summary.skips) if self.summary is not None else self.history.skips

    def trace(self, count: Count = "proposed") -> list[int | None]:
        """Return which model each call was for, in order.

        Use it to follow the search, e.g. to plot the error of every call. ``count`` chooses what is
        listed instead of the calls.

        Args:
            count: What to list: one of [COUNTS][SRToolkit.utils.types.COUNTS].

        Returns:
            Indices into ``all_models``. A repeated call repeats its index. With ``"generated"``, a skip
            gives the index of the model it repeats, or ``None`` if the expression was never evaluated.

        Raises:
            ValueError: If ``count`` is unknown or not known for this result (see
                [counts][SRToolkit.utils.types.EvalResult.counts]), or the result has a ``summary``,
                which keeps no history (use
                [open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint]).

        See Also:
            - [best_so_far][SRToolkit.utils.types.EvalResult.best_so_far]: only the calls that improved the best error.

        Examples:
            >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["C"], 0.1)]
            >>> result = EvalResult(all_models=models, history=RunHistory.from_calls([0, 1, 0]), approach_name="")
            >>> result.trace(), result.trace("unique")
            ([0, 1, 0], [0, 1])
        """
        self._check_count(count, "trace", COUNTS)
        if self.summary is not None:
            raise ValueError(
                "[EvalResult.trace] a compact result keeps no history; read the trace of its checkpoint with "
                "open_checkpoint()."
            )
        history = self.history
        if count == "generated":
            return [None if i < 0 else i for i in history.idx.tolist()]
        rows = history.skip < 0 if count == "proposed" else history._first_calls()
        indices = history.idx[rows].tolist()
        return [i for i in indices if self.all_models[i].scored] if count == "scored" else indices

    def top_models(
        self,
        k: int | None = None,
        by: "str | Callable[[ModelResult], float] | Sequence[str | Callable[[ModelResult], float]] | None" = None,
    ) -> list[ModelResult]:
        """Return the ``k`` best models, best first.

        Models are sorted by ``best_error``, with failed models (non-finite error) last. Ties are broken
        by length (fewer tokens first), then by ``error``, then by the order of first evaluation.

        With ``by``, the models are sorted by something else, such as their score on held-out data.
        Failed models are still last, and ties are broken as above. With a ``summary``, only the kept
        models and those on the Pareto front are sorted, not the whole run. The result itself does not
        change: e.g. ``best_expr`` and ``success`` always follow ``best_error``.

        Args:
            k: Number of models to return. Defaults to ``top_k``. A negative value returns all
                models (with a ``summary``, the kept ones).
            by: What to sort by, lowest first: the name of an augmentation, sorted by its augmenter's
                [sort_key][SRToolkit.evaluation.results.ResultAugmenter.sort_key], a function of a
                scored model that returns a number, or a list of these, where each decides the ties of
                the one before it. Models without the augmentation, or with the value ``nan``, come
                after those with a value. ``None``: ``best_error``.

        Returns:
            The best ``k`` models, best first.

        Raises:
            ValueError: If no model has an augmentation named in ``by``.
            TypeError: If ``by`` has an entry that is neither a string nor callable.
            NotImplementedError: If an augmenter named in ``by`` has no ``sort_key``.

        See Also:
            - [pareto_front][SRToolkit.utils.types.EvalResult.pareto_front]: the models better than
              every shorter one.

        Examples:
            >>> models = [ModelResult(expr=["X_0"], error=0.5), ModelResult(expr=["X_1"], error=0.1)]
            >>> result = EvalResult(all_models=models, history=RunHistory.from_calls([0, 1]), approach_name="", top_k=1)
            >>> [m.expr for m in result.top_models()]
            [['X_1']]
            >>> [m.expr for m in result.top_models(by=lambda model: model.expr.count("X_1"))]
            [['X_0']]
        """
        if k is None:
            k = self.top_k
        models = self._ranking() if by is None else self._ranking_by(by)
        return models[:k] if k >= 0 else models

    @property
    def min_error(self) -> float:
        """Lowest finite ``best_error`` across all models of the run.

        ``+inf`` if every model failed, ``nan`` if no model was evaluated.
        """
        ranking = self._ranking()
        if not ranking:
            return float("nan")
        error = ranking[0].best_error
        return error if math.isfinite(error) else float("inf")

    @property
    def best_expr(self) -> str:
        """Tokens of ``top_models(1)[0]`` joined without a separator (e.g. ``"C*X_0"``).

        If every model failed, this is still the top-ranked failed model. Empty if no model was evaluated.
        """
        ranking = self._ranking()
        return "".join(ranking[0].expr) if ranking else ""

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
        model = ranking[0]
        return Expression(model.expr, self.symbol_library, model.free_constants)

    @property
    def success(self) -> bool:
        """Whether ``min_error < success_threshold``; ``False`` if no threshold is set."""
        return self.success_threshold is not None and bool(self.min_error < self.success_threshold)

    def best_so_far(self, count: Count | Literal["steps"] = "proposed") -> list[tuple[int, int]]:
        """Return the points at which the search's best error strictly improved (the incumbent history).

        Failed models (non-finite error) never become the incumbent. Only a strictly lower error
        counts, so after a tie broken by length, or a refit, the last entry need not be
        ``top_models(1)[0]``.

        Args:
            count: What to measure the run in: one of [COUNTS][SRToolkit.utils.types.COUNTS] or
                ``"steps"``.

        Returns:
            A list of ``(position, model_index)`` pairs. ``position`` is the value of ``count`` at that
            point, by default the number of the call (from 1). ``model_index`` indexes into
            ``all_models``; with a ``summary``, it indexes the full run's models, as in its checkpoint. Empty if no model was
            scored successfully.

        Raises:
            ValueError: If ``count`` is unknown, not known for this result (see
                [counts][SRToolkit.utils.types.EvalResult.counts]), or ``"steps"`` for a run without
                steps.

        See Also:
            - [calls_to_threshold][SRToolkit.utils.types.EvalResult.calls_to_threshold]: calls to reach a threshold.
            - [best_error_within][SRToolkit.utils.types.EvalResult.best_error_within]: best error per budget.

        Examples:
            >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["X_1"], 0.7), ModelResult(["C"], 0.1)]
            >>> result = EvalResult(all_models=models, history=RunHistory.from_calls([0, 1, 0, 2]), approach_name="")
            >>> result.best_so_far()
            [(1, 0), (4, 2)]
        """
        self._check_count(count, "best_so_far")
        return [(positions[count], index) for positions, index, _ in self._incumbents()]

    def calls_to_threshold(
        self, threshold: float | None = None, count: Count | Literal["steps"] = "proposed"
    ) -> int | None:
        """Return how much the search needed to first reach an error below ``threshold``, by default in calls.

        Uses the errors the search found, so it can be ``None`` for a run whose ``success`` is
        ``True`` only because of a refit.

        Args:
            threshold: Error threshold. Defaults to ``success_threshold``.
            count: What to measure the run in: one of [COUNTS][SRToolkit.utils.types.COUNTS] or
                ``"steps"``.

        Returns:
            The value of ``count``, by default the number of the call (from 1), when a model with an error
            strictly below ``threshold`` was first found; ``None`` if none was. When aggregating over
            runs, treat ``None`` as censored, not missing (see
            [Evaluation trace][SRToolkit.evaluation.evaluator]).

        Raises:
            ValueError: If ``threshold`` is not given and ``success_threshold`` is ``None``, or
                ``count`` is unknown, not known for this result (see
                [counts][SRToolkit.utils.types.EvalResult.counts]), or ``"steps"`` for a run without
                steps.

        See Also:
            - [best_so_far][SRToolkit.utils.types.EvalResult.best_so_far]: calls where the best error improved.
            - [best_error_within][SRToolkit.utils.types.EvalResult.best_error_within]: best error per budget.

        Examples:
            >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["C"], 0.01)]
            >>> result = EvalResult(all_models=models, history=RunHistory.from_calls([0, 0, 1]), approach_name="", success_threshold=0.1)
            >>> result.calls_to_threshold()
            3
        """
        self._check_count(count, "calls_to_threshold")
        if threshold is None:
            threshold = self.success_threshold
        if threshold is None:
            raise ValueError("[EvalResult.calls_to_threshold] No threshold given and success_threshold is None.")
        # Errors strictly decrease along the incumbents, so the first one below the threshold is the first call.
        return next((positions[count] for positions, _, error in self._incumbents() if error < threshold), None)

    def best_error_within(self, budgets: Sequence[int], count: Count | Literal["steps"] = "proposed") -> np.ndarray:
        """Return the best error the search found within each of the given budgets, by default in calls.

        Args:
            budgets: Lengths of the search to look at, in calls or in what ``count`` names.
            count: What to measure the run in: one of [COUNTS][SRToolkit.utils.types.COUNTS] or
                ``"steps"``.

        Returns:
            Array of shape ``(len(budgets),)`` with the best finite error within each budget, in the
            order of ``budgets``; ``nan`` where no model had been scored successfully yet. A budget
            beyond the end of the run (its ``counts[count]``) gets the search's best error, which is only
            an upper bound for a run that stopped early (see
            [Evaluation trace][SRToolkit.evaluation.evaluator]).

        Raises:
            ValueError: If ``count`` is unknown, not known for this result (see
                [counts][SRToolkit.utils.types.EvalResult.counts]), or ``"steps"`` for a run without
                steps.

        See Also:
            - [best_so_far][SRToolkit.utils.types.EvalResult.best_so_far]: calls where the best error improved.
            - [calls_to_threshold][SRToolkit.utils.types.EvalResult.calls_to_threshold]: calls to reach a threshold.

        Examples:
            >>> models = [ModelResult(["X_1"], 0.5), ModelResult(["C"], 0.1)]
            >>> result = EvalResult(all_models=models, history=RunHistory.from_calls([0, 0, 1]), approach_name="")
            >>> result.best_error_within([1, 3])
            array([0.5, 0.1])
        """
        self._check_count(count, "best_error_within")
        incumbents = self._incumbents()
        found_at = [positions[count] for positions, _, _ in incumbents]
        curve = np.full(len(budgets), np.nan)
        for j, budget in enumerate(budgets):
            position = bisect.bisect_right(found_at, budget)  # incumbents found within the budget
            if position > 0:
                curve[j] = incumbents[position - 1][2]
        return curve

    def status_counts(self, count: Literal["proposed", "unique", "scored"] = "unique") -> dict[str, int]:
        """Return the number of models with each [Status][SRToolkit.utils.types.Status].

        Args:
            count: ``"unique"`` counts each model once, ``"scored"`` only the models that reached the
                ranking function, and ``"proposed"`` every call, repeats included. ``"generated"`` is not
                allowed, since a skip has no status (see
                [skips][SRToolkit.utils.types.EvalResult.skips]).

        Returns:
            A dictionary with one entry per status in the order of
            [STATUSES][SRToolkit.utils.types.STATUSES], zeros included.

        Raises:
            ValueError: If ``count`` is not one of the three, or not known for this result (see
                [counts][SRToolkit.utils.types.EvalResult.counts]).

        See Also:
            - [Status][SRToolkit.utils.types.Status]: what each status means.

        Examples:
            >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["X_0", "X_1"], float("inf"), status="invalid")]
            >>> result = EvalResult(all_models=models, history=RunHistory.from_calls([0, 1, 1]), approach_name="")
            >>> result.status_counts()
            {'ok': 1, 'invalid': 1, 'rejected': 0, 'undefined': 0, 'error': 0}
            >>> result.status_counts("proposed")["invalid"]
            2
        """
        if count == "generated":
            raise ValueError(
                "[EvalResult.status_counts] skips have no status, so count cannot be 'generated'; see skips."
            )
        self._check_count(count, "status_counts", COUNTS[1:])
        if self.summary is not None:
            return dict(self.summary.status_counts[count])
        history = self.history
        if count == "proposed":
            models = [self.all_models[i] for i in history.idx[history.skip < 0]]
        else:
            models = [m for m in self.all_models if count == "unique" or m.scored]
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
            >>> result = EvalResult(all_models=models, history=RunHistory.from_calls([0, 1, 2]), approach_name="")
            >>> ["".join(m.expr) for m in result.pareto_front()]
            ['X_0', 'C*X_0']
        """
        if self.summary is not None:
            return list(self.summary.pareto_front)
        return _front(self.all_models)

    def open_checkpoint(self, path: "str | os.PathLike | None" = None) -> "ModelStore":
        """Open the run's checkpoint read-only, to reach all its models.

        Its ``models`` read from the file on demand, so a run of any length can be gone through without
        loading them all. Close it when done.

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
            >>> result = EvalResult(all_models=[ModelResult(["X_0"], 0.05)], history=RunHistory.from_calls([0]), approach_name="MyApproach")
            >>> result.add_augmentation("complexity", {"value": 3}, "ComplexityAugmenter")
            >>> result.augmentations["complexity"]
            {'value': 3, '_type': 'ComplexityAugmenter'}
        """
        _add_augmentation(self.augmentations, name, data, aug_type)

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary of this evaluation result.

        Returns:
            A dictionary that ``json.dump`` can write, with ``"format_version": 6`` and one entry
            per field (``all_models`` is ``None`` with a ``summary``);
            [from_dict][SRToolkit.utils.types.EvalResult.from_dict] restores the result
            from it. It also holds the derived summaries ``min_error``, ``best_expr``,
            ``success``, ``num_evaluated``, ``counts``, ``skips`` and ``status_counts``, for reading
            the file directly. ``min_error`` is ``nan`` for a result without models, which
            ``json`` writes as the non-standard token ``NaN``.

        Raises:
            TypeError: If a field holds a value that cannot be saved (see
                [serialization][SRToolkit.utils.serialization]); the message gives its path, e.g.
                ``all_models[3].ranking_data['z']``.

        See Also:
            - [EvalResult.from_dict][SRToolkit.utils.types.EvalResult.from_dict]: load the result again.

        Examples:
            >>> result = EvalResult(all_models=[ModelResult(["X_0"], 0.05)], history=RunHistory.from_calls([0, 0]), approach_name="MyApproach")
            >>> d = result.to_dict()
            >>> d["history"]["idx"], d["min_error"]
            ([0, 0], 0.05)
        """
        summary = None
        if self.summary is not None:
            summary = {
                "counts": dict(self.summary.counts),
                "skips": to_json_safe(self.summary.skips, "summary.skips"),
                "incumbents": [
                    [dict(positions), index, model._to_dict(f"summary.incumbents[{i}].")]
                    for i, (positions, index, model) in enumerate(self.summary.incumbents)
                ],
                "status_counts": {name: dict(counts) for name, counts in self.summary.status_counts.items()},
                "top_models": [m._to_dict(f"summary.top_models[{i}].") for i, m in enumerate(self.summary.top_models)],
                "pareto_front": [
                    m._to_dict(f"summary.pareto_front[{i}].") for i, m in enumerate(self.summary.pareto_front)
                ],
            }
        return {
            "format_version": 6,
            "min_error": float(self.min_error),
            "best_expr": self.best_expr,
            "success": self.success,
            "num_evaluated": self.num_evaluated,
            "counts": self.counts,
            "skips": to_json_safe(self.skips, "skips"),
            "status_counts": self.status_counts(),
            "approach_name": self.approach_name,
            "dataset_name": self.dataset_name,
            "success_threshold": None if self.success_threshold is None else float(self.success_threshold),
            "top_k": int(self.top_k),
            "metadata": to_json_safe(self.metadata, "metadata"),
            "wall_time": None if self.wall_time is None else float(self.wall_time),
            "stop_reason": self.stop_reason,
            "augmentations": to_json_safe(self.augmentations, "augmentations"),
            "history": self.history.to_dict(),
            "all_models": (
                None
                if self.summary is not None
                else [m._to_dict(f"all_models[{i}].") for i, m in enumerate(self.all_models)]
            ),
            "default_constant": (
                None
                if self.default_constant is None
                else to_json_safe(self.default_constant.to_dict(), "default_constant")
            ),
            "summary": summary,
            "checkpoint": to_json_safe(self.checkpoint, "checkpoint"),
            "limits": to_json_safe(self.limits, "limits"),
            "symbol_library": None if self.symbol_library is None else self.symbol_library.to_dict(),
            "deterministic": bool(self.deterministic),
            "ranking": self.ranking,
            "targets_accessed": self.targets_accessed,
            "single_pass": self.single_pass,
            "seed": None if self.seed is None else int(self.seed),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvalResult":
        """Rebuild an evaluation result from the output of [to_dict][SRToolkit.utils.types.EvalResult.to_dict].

        Args:
            data: Dictionary produced by ``to_dict``, possibly after a JSON round trip. Results
                saved by SRToolkit 2.0 also load: their stop reason ``"max_evaluations"`` becomes
                ``"budget:proposed"``, they have no steps, ``seed`` or ``symbol_library``, and may
                not know every count (see [counts][SRToolkit.utils.types.EvalResult.counts]).

        Returns:
            The reconstructed result.

        Raises:
            ValueError: If ``data`` was saved by an unsupported SRToolkit version, it lacks a required field
                (the message names it), or a model cannot be loaded (see
                [ModelResult.from_dict][SRToolkit.utils.types.ModelResult.from_dict]).
            ImportError: If the prior of a saved spec cannot be imported.

        See Also:
            - [EvalResult.to_dict][SRToolkit.utils.types.EvalResult.to_dict]: save the result.

        Examples:
            >>> result = EvalResult(all_models=[ModelResult(["X_0"], 0.05)], history=RunHistory.from_calls([0]), approach_name="MyApproach")
            >>> EvalResult.from_dict(result.to_dict()).best_expr
            'X_0'
        """
        fmt = data.get("format_version")
        if fmt not in (4, 5, 6):
            if fmt is None:
                raise ValueError(
                    "[EvalResult.from_dict] These results were saved by an older SRToolkit version, without "
                    "an evaluation trace, and cannot be loaded. Rerun the experiment; with ExperimentGrid, "
                    "delete the old result files first, since existing files count as completed jobs."
                )
            raise ValueError(f"[EvalResult.from_dict] Unsupported format_version: {fmt!r}. Expected 4, 5 or 6.")
        # Imported here: free_constants imports symbol_library, which imports this module.
        from .free_constants import Constant
        from .symbol_library import SymbolLibrary

        if fmt != 6:
            data = _upgrade_result(data)
        # Results saved before 2.1.0 have none of these; every estimator then was deterministic.
        added = {"deterministic": True, "ranking": None, "targets_accessed": None, "single_pass": None, "seed": None}
        data = {**added, **data}

        _check_fields(data, cls, "EvalResult.from_dict")
        default = data["default_constant"]
        summary = data["summary"]
        if summary is not None:
            if data["all_models"] is not None:  # before 2.1.0 the top models were saved there
                summary = {"top_models": data["all_models"], **summary}
            _check_fields(summary, RunSummary, "EvalResult.from_dict")
            values = {f.name: summary[f.name] for f in dataclasses.fields(RunSummary)}
            values["skips"] = from_json_safe(values["skips"])
            values["incumbents"] = [(p, index, ModelResult.from_dict(m)) for p, index, m in values["incumbents"]]
            for name in ("top_models", "pareto_front"):
                values[name] = [ModelResult.from_dict(m) for m in values[name]]
            summary = RunSummary(**values)
        return cls(
            all_models=[] if summary is not None else [ModelResult.from_dict(m) for m in data["all_models"]],
            history=RunHistory.from_dict(data["history"]),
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
            symbol_library=None if data["symbol_library"] is None else SymbolLibrary.from_dict(data["symbol_library"]),
            deterministic=bool(data["deterministic"]),
            ranking=data["ranking"],
            targets_accessed=data["targets_accessed"],
            single_pass=data["single_pass"],
            seed=data["seed"],
        )
