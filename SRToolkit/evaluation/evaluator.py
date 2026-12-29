"""Expression evaluation for symbolic regression.

Contains [Evaluator][SRToolkit.evaluation.evaluator.Evaluator], which ranks expressions
with a [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction] (RMSE by default) and
collects them into [Results][SRToolkit.evaluation.results.Results].

## Settings

A run is configured by one [Settings][SRToolkit.utils.settings.Settings] object, passed as
``settings``. The evaluator reads its ``evaluator`` section
([EvaluatorSettings][SRToolkit.utils.settings.EvaluatorSettings]: stored form, limits, skip limit,
backend, ``ranking_seed``); the ranking reads its own section and shared ones (see
[ranking][SRToolkit.evaluation.ranking]). Facts about the task are not settings: ``constant_bounds``,
``default_constant`` and ``samplers`` are arguments of the evaluator, which passes them to the
ranking in its
[background_knowledge][SRToolkit.evaluation.evaluator.Evaluator.background_knowledge].

## Evaluation statuses

Each evaluated expression gets a [Status][SRToolkit.utils.types.Status] and, unless it is ``"ok"``,
a ``status_detail`` saying why. The evaluator checks in this order and stops at the first match:

1. ``"invalid"``: the parser raises an
   [ExpressionParseError][SRToolkit.utils.expression_tree.ExpressionParseError].
2. ``"rejected"``: a pre-check of a required constraint fails (see below), so the expression is
   not scored; or the ranking function rejects it while scoring.
3. ``"error"``: the ranking function, or a check of a required constraint, raises. The evaluator
   also emits a warning.
4. ``"undefined"``: the ranking function returns a non-finite error.
5. ``"rejected"``: a post-check of a required constraint fails. The fit is kept in ``parameters``.
6. ``"ok"``: otherwise.

A model that cannot be saved (see [ModelResult.to_dict][SRToolkit.utils.types.ModelResult.to_dict])
is stored as ``"error"`` instead, with a warning.

Every status except ``"ok"`` gets the error ``+inf``, so an evaluated expression never gives
``NaN`` and failed models rank after every scored one. Every call is a ``"proposed"`` one, which an
``int`` budget limits, whatever its status.

The statuses are saved with the results, so validity can be measured after the run from
[status_counts][SRToolkit.utils.types.EvalResult.status_counts]. Count every well-formed
expression as valid, including rejected and undefined ones, and leave ``"error"`` out entirely,
because those failures belong to the evaluation, not to the approach:

```python
counts = result.status_counts()  # per unique expression; count="proposed" counts every call
validity_rate = 1 - counts["invalid"] / (sum(counts.values()) - counts["error"])
```

## Stopping

Evaluation stops at the first of these, which is recorded as ``stop_reason`` and saved in the
results as [EvalResult.stop_reason][SRToolkit.utils.types.EvalResult]:

- ``"success_threshold"``: a new expression has an error strictly below ``success_threshold``;
- ``"budget:<limit>"``: the run reached a limit of its [Budget][SRToolkit.utils.types.Budget], e.g.
  ``"budget:proposed"`` (a call that does both records ``"success_threshold"``). The budget is
  checked after every call and skip and at the end of every step, so a time limit can be exceeded by
  one evaluation or proposal, and a limit on steps lets the last step finish;
- ``"max_consecutive_skips"``: ``max_consecutive_skips`` expressions in a row used none of the budget
  (the setting ``evaluator.max_consecutive_skips``, default ``10000``), so the search has nothing new
  to propose. Usually those are skips; under e.g. ``Budget(scored=1000)`` also repeats and
  expressions rejected before scoring;
- a callback asked to stop (see [Callback][SRToolkit.evaluation.callbacks.Callback]);
- ``"interrupted"``: Ctrl-C or SIGTERM (see
  [stop_on_signals][SRToolkit.evaluation.evaluator.Evaluator.stop_on_signals]);
- the approach called [stop][SRToolkit.evaluation.evaluator.Evaluator.stop] with its own
  reason, e.g. because its search space is exhausted.

An approach loops while ``should_stop`` is ``False``. If its search returns without any of these,
the results record ``"returned"``. Once evaluation has stopped, further ``evaluate_expr``
calls are not evaluated: they warn, return ``None`` and are not counted.

## Reevaluation

The search fits constants quickly and can miss good ones. Once evaluation has stopped,
[reevaluate][SRToolkit.evaluation.evaluator.Evaluator.reevaluate] scores expressions the run has
already evaluated with other constants, e.g. from a longer fit. It uses the run's ranking and
constraints, so better constants can change which expression is best and whether the run succeeded.
A dataset with targets does this after every finished run, unless its refit is disabled (see
[RefitSettings][SRToolkit.utils.settings.RefitSettings]). A ranking that does not use targets
(``needs_targets`` is ``False``, e.g. BED) does not score fitted constants: they are stored, but
the errors stay the same.

Reevaluating is not a part of the search: it is not counted, recorded in the history or reported to
the callbacks, and ``models``, ``stop_reason`` and a checkpoint stay as the search left them. So a
run can succeed although its ``stop_reason`` is ``"budget:proposed"``. Only the results
([get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]) get the new values, as the
``refitted_error`` and ``refitted_parameters`` of a model. Everything else about it stays as the
search left it, also its ``advisory_violations``.

## Free constants

An approach can give specs for the labelled constants of an expression (priors, bounds, fixed
values; see [free_constants][SRToolkit.utils.free_constants]) by passing an
[Expression][SRToolkit.utils.expression.Expression] that carries them to
[evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr]; a token list has
no specs. A **model** is an expression together with its specs: the same tokens with different
specs are two models, each scored, cached, counted in ``num_evaluated`` and ``status_counts`` and
stored in ``models`` on its own. Specs are matched by value (the fields that affect the score) and
in any order. They are stored in [ModelResult.free_constants][SRToolkit.utils.types.ModelResult]
sorted by label, or ``None`` when there are none. Parameters without a spec, and a spec's unset
``prior`` or ``bounds``, use the evaluator's ``default_constant``, which is recorded in the results
as [EvalResult.default_constant][SRToolkit.utils.types.EvalResult]. Expressions that differ only in
how their constants are written (``C_0*X_0 + C_0`` and ``C_1*X_0 + C_1``) are separate models
unless the setting ``evaluator.canonicalise_constants`` makes them one (see Stored form below).

Specs that do not fit the expression or ``default_constant`` raise; nothing is then recorded or
counted. The ranking's [score][SRToolkit.evaluation.ranking.RankingFunction.score] receives the
stored form as an ``Expression``, with its specs.

## Stored form

An expression is checked, scored and stored in its **stored form**, which three settings of the
``evaluator`` section (see [EvaluatorSettings][SRToolkit.utils.settings.EvaluatorSettings])
produce, in this order:

1. ``simplify_expr``: [simplified][SRToolkit.utils.expression_simplifier.simplify] with the
   ``simplify_*`` settings. If simplification fails, the expression is kept as given;
   [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr] then warns,
   unless the expression is malformed (it is scored ``"invalid"``, which says why). A malformed
   expression is still canonicalised token by token in step 3.
2. ``fold_constants``: [folded][SRToolkit.utils.expression_simplifier.fold] (during simplification
   with ``simplify_expr``, otherwise on the expression as given).
3. ``canonicalise_constants``: [canonicalised][SRToolkit.utils.expression.canonicalise], only
   if no specs are left.

Simplifying and folding drop the specs of the labels they remove; if none remain, the model is one
without specs (``ModelResult.free_constants`` is ``None``). Inputs with the same stored form and
the same remaining specs are one model: scored once, cached once. ``ModelResult.expr`` holds the
stored form, the pre-checks see it, and
[get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model],
[get_metric][SRToolkit.evaluation.evaluator.Evaluator.get_metric] and
[check_constraints][SRToolkit.evaluation.evaluator.Evaluator.check_constraints] bring their
input to it first. [stored_tokens][SRToolkit.evaluation.evaluator.Evaluator.stored_tokens]
returns it.

With ``simplify_expr``, a recently used input keeps its stored form within a run, even with a
``simplify_max_time`` limit; after a resume, a time limit can simplify an input differently.

## Constraints

The evaluator enforces the ``required_constraints`` and records the advisory ones, which are the
``constraints`` of its background knowledge (see below). Both are
[ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint]s; that module
explains what the checks look at and the two roles. The evaluator calls ``setup`` with its symbol
library on its own copies, so the instances passed in are not changed.

- ``required_constraints``: pre-checks run in order after parsing, post-checks in order after an
  ``"ok"`` score. The first failure gives ``"rejected"`` with the ``status_detail``
  ``"<ClassName>: <message>"``, e.g. ``"MaxConstants: 9 constants, limit 8"``, and the later checks
  of that stage are not run. The settings ``evaluator.max_constants`` (default 8) and
  ``evaluator.max_expr_length`` add a ``MaxConstants`` and a ``MaxTreeSize`` in front of the list,
  unless a negative setting disables them or the list already has one of that class (a setting
  changed from its default to another limit than the listed one raises ``ValueError``), so ``[]``
  still allows at most 8 constants.
- ``advisory_constraints``: pre-checks run on every parsed expression, post-checks on every ``"ok"``
  model. Each failed check is recorded in
  [ModelResult.advisory_violations][SRToolkit.utils.types.ModelResult] as a
  [CheckResult][SRToolkit.utils.types.CheckResult] with ``constraint`` and ``stage`` filled in; the
  error is not affected.

For one expression the order is: parse, advisory pre-checks, required pre-checks, score, required
post-checks, advisory post-checks. So rejected models and models with status ``"error"`` still
carry their advisory pre-check results. Pre-checks get ``ModelResult.expr`` (the stored form),
post-checks the ``ModelResult``. Checks a constraint does not implement are skipped.

A check that raises warns and counts as failed, which gives the status ``"error"`` for a required
constraint (see [Checks that raise][SRToolkit.utils.expression_constraints]).

To avoid spending evaluations on expressions that would fail a pre-check, or to filter candidates
by the advisory constraints, an approach can call
[check_constraints][SRToolkit.evaluation.evaluator.Evaluator.check_constraints] first: it runs
the pre-checks only, on the stored form, and is not billed.

## Background knowledge

The search sees only the evaluator, so the evaluator carries the task's
[BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge] as
[background_knowledge][SRToolkit.evaluation.evaluator.Evaluator.background_knowledge].
[describe][SRToolkit.evaluation.evaluator.Evaluator.describe] and
[priors][SRToolkit.evaluation.evaluator.Evaluator.priors] give the task as text and as
records, the same as the dataset's, e.g. to build an LLM prompt. Neither mentions the answer, but
the evaluator does not hide it: ``ground_truth`` is a public attribute, which an approach must not
read.

## Reading the targets

An approach should evaluate its expressions only through
[evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr], so that the budget and the
history cover all of them. Reading the targets ``y`` is allowed but discouraged, because the budget
does not limit what an approach computes from them. Read them only for what ``evaluate_expr`` cannot
give, e.g. to scale proposals or as the input of a pretrained model, not to score expressions. A method that computes its expressions
from the targets at once is a [single-pass approach][SRToolkit.approaches.approach].

Such reads are recorded: [EvalResult.targets_accessed][SRToolkit.utils.types.EvalResult] is ``True``
if ``y`` was read before evaluation stopped. Report these runs separately. Only reads of the
evaluator's ``y`` are noticed, so an approach must not take the targets from elsewhere, e.g. from the
``ranking`` or through a callable metric of
[get_metric][SRToolkit.evaluation.evaluator.Evaluator.get_metric].

## Evaluation trace

The evaluator records everything the approach puts forward in order: every counted call to
[evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr] and every skip. Each
[EvalResult][SRToolkit.utils.types.EvalResult] carries this record as its
[history][SRToolkit.utils.types.RunHistory]. ``result.trace()[k]`` is the index into ``all_models`` of
the expression requested by call ``k + 1``. Cache hits appear as repeated indices; calls and
skips made after evaluation stopped are not recorded. Three methods derive the usual fixed-target and
fixed-budget quantities from it. They count calls by default; ``count`` chooses something else (see [What
is counted][SRToolkit.utils.types]), e.g. the unique models:

- [best_so_far][SRToolkit.utils.types.EvalResult.best_so_far]: the calls at which the best error
  strictly improved;
- [calls_to_threshold][SRToolkit.utils.types.EvalResult.calls_to_threshold]: the number of calls
  needed to first reach an error below a threshold (``success_threshold`` by default), or ``None``;
- [best_error_within][SRToolkit.utils.types.EvalResult.best_error_within]: the best error within each
  of the given numbers of calls.

A run that never reaches the threshold is censored, not missing: it shows that more than
``evaluation_calls`` calls were needed. Keep such runs when aggregating, for example as the
fraction of runs whose ``calls_to_threshold()`` is at most each budget.

A run is complete for such a comparison if its ``stop_reason`` is ``"success_threshold"`` or the
budget's limit on the count you compare by, e.g. ``"budget:proposed"`` for calls. Any other run (e.g.
``"budget:time"``) ended early: ``best_error_within`` past its last call is only an upper bound, and a
``None`` from ``calls_to_threshold`` is censored at fewer calls than the budget. Check
``stop_reason``, and [extended][SRToolkit.utils.types.EvalResult.extended] (see Extending runs
below), before comparing approaches.
[success_curve][SRToolkit.analysis.success.success_curve] compares them for you. It asks how often an approach
succeeds with the settings it had, so it counts a run that stopped by itself or ran out of time as unsolved.

## Storage

``models`` is a read-only view of a SQLite database, which also holds the history. It is in memory by
default or in the ``checkpoint`` file, which keeps memory constant during long runs (see
[model_store][SRToolkit.evaluation.model_store]). ``se.models[i]`` returns a new
[ModelResult][SRToolkit.utils.types.ModelResult] each time, so changing it saves nothing. An
evaluator holds an open database connection, so it cannot be pickled or deep-copied; release it
with [close][SRToolkit.evaluation.evaluator.Evaluator.close] when done (a dropped evaluator
loses only what was not committed). It is not thread-safe: call it from one thread at a time.
With a ``checkpoint``, any call that commits can raise ``sqlite3.Error`` if the write fails.

## Checkpoints

With ``checkpoint=path`` the evaluator writes the models and history to that file as it goes, so a
run that crashes, is killed or is stopped keeps what it evaluated: convert it to results with
[Results.from_checkpoint][SRToolkit.evaluation.results.Results.from_checkpoint], or continue
it with ``resume=True``. A resume must match the saved run in:

- the data, ranking, symbols, ground truth and seed;
- the constraints (``evaluator.max_constants`` and ``evaluator.max_expr_length`` are compared as
  the ``MaxConstants`` / ``MaxTreeSize`` they add to the required constraints);
- ``default_constant``, ``constant_bounds``, ``samplers`` and the ground truth's specs (compared
  in any order);
- ``budget`` and ``success_threshold``, which only
  [extending the run][SRToolkit.dataset.dataset.Dataset.extend_run] changes;
- every setting that differs from its default, in every section but ``refit`` and ``holdout``
  (which only refit and score the results after the run), whether the ranking reads it or not. Settings are
  compared by their saved form, so a setting written at its default is the same as one left out.

Otherwise it raises ``ValueError`` naming what differs (a setting as ``<section>.<field>``).
``snapshot_interval`` and the approach are not checked, and other callbacks only warn.

Resuming continues from the run's last [snapshot][SRToolkit.evaluation.model_store.Snapshot], the
approach's state saved between two steps. Approaches that support snapshots (see
[Approach][SRToolkit.approaches.approach.Approach]) save one every ``snapshot_interval``
seconds (5 minutes by default) and when they stop. A crash loses only the work since the last
snapshot. A run without any snapshot starts over. A finished run (stopped for any reason except an
interrupt) is not run again. Snapshots may be pickled, so resume only checkpoints you trust.

## Extending runs

To give a run a larger budget or a lower threshold, extend it with
[Dataset.extend_run][SRToolkit.dataset.dataset.Dataset.extend_run]:

```python
results = dataset.evaluate_approach(approach, checkpoint_dir="runs", keep_checkpoint=True)
path = results[0].checkpoint["path"]
results = dataset.extend_run(approach, path, budget=50_000)
```

The run goes back to its last snapshot and continues from there with the new limits. So the result
is the same as a run that had these limits from the start, if the approach's search depends only
on its saved state. The work since that snapshot is done again. If the run already meets the new
limits, it stops right away. An extension that changes nothing is a plain resume: a finished run
stays finished and an interrupted one continues.

The checkpoint is extended in place. Results of the original run keep their values, but their
[open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint] raises once the limits
change. For an approach that is deterministic from its state, the extended run starts with the
original run's calls, so the statistics of its first ``n`` calls (e.g.
[best_error_within][SRToolkit.utils.types.EvalResult.best_error_within] ``([n])``) are those of
the original run, with ``n`` its ``evaluation_calls``.

[EvalResult.limits][SRToolkit.utils.types.EvalResult] holds one segment for the run's start and
one per extension that changes something (a plain resume adds nothing), each a dict with ``calls``
(calls kept when the segment starts), ``budget`` (its ``to_dict()``), ``success_threshold``, ``callbacks``
(their ``to_dict()``) and ``previous_stop_reason``. The ``callbacks`` of a segment are ``None``
until its first counted call of ``evaluate_expr`` or ``count_skip``, then the registered ones
(``[]`` if none).

To change callbacks, extend the run too: a plain resume with other callbacks only warns.
"""

import copy
import dataclasses
import hashlib
import json
import logging
import math
import os
import signal
import sys
import threading
import time
import warnings
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import numpy as np

from SRToolkit.evaluation.callbacks import (
    BestExpressionFound,
    Callback,
    CallbackDispatcher,
    ExprEvaluated,
    ExprSkipped,
)
from SRToolkit.evaluation.model_store import _LIMIT_KEYS, ModelStore, Snapshot, _capture_rngs, _fingerprint_changes
from SRToolkit.evaluation.ranking import RankingFunction, build_ranking
from SRToolkit.evaluation.results import Results
from SRToolkit.utils.expression import Expression, _as_expression, _with_fixed_constants, canonicalise
from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.expression_constraints import (
    ExpressionConstraint,
    MaxConstants,
    MaxTreeSize,
    _set_up_copy,
    _validate_limit,
)
from SRToolkit.utils.expression_simplifier import fold, simplify
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.free_constants import Constant, _spec_key
from SRToolkit.utils.grammar.grammar import Grammar
from SRToolkit.utils.measures import REGRESSION_METRICS
from SRToolkit.utils.serialization import from_json_safe, to_json_safe
from SRToolkit.utils.settings import EvaluatorSettings, Settings
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import COUNTS, Budget, CheckResult, Count, ModelResult, RunHistory, Status, _as_budget

if TYPE_CHECKING:
    # Imported for annotations only: SRToolkit.dataset imports this module.
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge, VariableInfo
    from SRToolkit.dataset.sampling import Sampler

logger = logging.getLogger(__name__)


def _metric_function(metric: Any, caller: str) -> Callable[..., float]:
    # The metric function of a built-in name or a callable; ValueError / TypeError otherwise.
    if isinstance(metric, str):
        if metric not in REGRESSION_METRICS:
            raise ValueError(
                f"[{caller}] Unknown metric '{metric}'. Available built-in metrics: "
                f"{sorted(REGRESSION_METRICS)}. Alternatively pass a callable with signature "
                "metric(predict, X, y) -> float."
            )
        return REGRESSION_METRICS[metric]
    if callable(metric):
        return metric
    raise TypeError(f"[{caller}] metric must be a string or a callable, got {type(metric).__name__}.")


def evaluate_metric(
    expr: list[str] | Expression,
    parameters: np.ndarray | None,
    X: np.ndarray,
    y: np.ndarray,
    metric: str | Callable[[Callable[[np.ndarray], np.ndarray], np.ndarray, np.ndarray], float] = "r2",
    symbol_library: SymbolLibrary | None = None,
    backend: str = "stack",
) -> float:
    """Score an expression with already-fitted ``parameters`` on ``(X, y)``, without refitting.

    Args:
        expr: The expression, as an infix token list or an
            [Expression][SRToolkit.utils.expression.Expression].
        parameters: Fitted values of every parameter, fixed values included, as
            ``ModelResult.parameters`` holds them. ``None``: no parameters.
        X: Inputs of shape ``(n_samples, n_features)``.
        y: Targets of shape ``(n_samples,)``.
        metric: A built-in name in [REGRESSION_METRICS][SRToolkit.utils.measures.REGRESSION_METRICS]
            (``"mse"``, ``"rmse"``, ``"mae"``, ``"r2"``, ``"nrmse"``) or a callable
            ``metric(predict, X, y) -> float``, where ``predict(X) -> y_pred`` has the parameters bound in.
        symbol_library: The library to compile ``expr`` in. ``None``: an ``Expression``'s own
            library, otherwise the active or default library.
        backend: Compilation backend of [compile_expr][SRToolkit.utils.expression_compiler.compile_expr].

    Returns:
        The metric value. ``NaN``, with a ``UserWarning``, if the metric raises.

    Raises:
        ValueError: If ``metric`` is an unknown name.
        TypeError: If ``metric`` is neither a string nor a callable, or ``expr`` is neither a
            token list nor an ``Expression``.
        ExpressionParseError: If ``expr`` is not a well-formed expression.

    See Also:
        - [Evaluator.get_metric][SRToolkit.evaluation.evaluator.Evaluator.get_metric]: the same on
          the evaluator's data, for a model it has evaluated.
        - [HoldoutMetric][SRToolkit.evaluation.result_augmentation.HoldoutMetric]: the same on
          held-out data, added to results.
    """
    metric_fn = _metric_function(metric, "evaluate_metric")
    expr = _as_expression(expr, symbol_library)
    raw = compile_expr(expr, symbol_library, backend=backend)
    params = parameters if parameters is not None else np.array([])

    def predict(X_in: np.ndarray) -> np.ndarray:
        return raw(X_in, params)

    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            return float(metric_fn(predict, X, y))
    except Exception as e:
        warnings.warn(f"[evaluate_metric] Error computing metric for '{expr}': {e}")
        return float("nan")


# Entries of Evaluator's stored-form cache (used with simplify_expr); the least recently used is
# evicted first.
_STORED_FORM_CACHE_SIZE = 100_000


def _fingerprint_hash(value: Any, name: str) -> str:
    # Hash of a fingerprint part: arrays by their bytes, objects with to_dict through it.
    def encode(obj: Any) -> Any:
        return obj.to_dict() if hasattr(obj, "to_dict") else to_json_safe(obj, name)

    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        data = f"{array.dtype}|{array.shape}|".encode() + array.tobytes()
    else:
        data = json.dumps(value, sort_keys=True, default=encode).encode()
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _as_constraint_tuple(constraints: Any, name: str) -> tuple[ExpressionConstraint, ...]:
    # The items of a constraint list as a tuple; TypeError naming the offending argument or item.
    try:
        items = tuple(constraints)
    except TypeError:
        raise TypeError(
            f"[Evaluator] {name} must be an iterable of ExpressionConstraint, got {constraints!r}."
        ) from None
    for item in items:
        if not isinstance(item, ExpressionConstraint):
            raise TypeError(f"[Evaluator] {name} must contain ExpressionConstraint instances, got {item!r}.")
    return items


def _add_limit_constraints(
    constraints: tuple[ExpressionConstraint, ...], limits: Mapping[str, Any]
) -> tuple[ExpressionConstraint, ...]:
    # MaxConstants then MaxTreeSize from the max_constants / max_expr_length settings (negative = none),
    # followed by the given constraints. A setting adds nothing when the list already has a
    # constraint of its class; a given non-negative setting with a different limit is a ValueError.
    built: list[ExpressionConstraint] = []
    for key, cls in (("max_constants", MaxConstants), ("max_expr_length", MaxTreeSize)):
        value = _validate_limit(limits.get(key, getattr(EvaluatorSettings(), key)), key, allow_negative=True)
        # cls is MaxConstants or MaxTreeSize, so every listed constraint has a limit.
        listed = cast(list[MaxConstants | MaxTreeSize], [c for c in constraints if isinstance(c, cls)])
        if not listed:
            if value >= 0:
                built.append(cls(value))
        else:
            clash = next((c for c in listed if c.limit != value), None)
            if key in limits and value >= 0 and clash is not None:
                raise ValueError(
                    f"[Evaluator] {key}={value} disagrees with {cls.__name__}({clash.limit}) in "
                    f"required_constraints; remove the setting or the constraint."
                )
    return tuple(built) + constraints


def _failed_checks(
    constraints: Sequence[ExpressionConstraint],
    stage: str,
    subject: Any,
    first_only: bool = False,
    owner: str = "Evaluator",
) -> list[CheckResult]:
    # The failed checks of one stage, in order, with constraint and stage filled in. A check that
    # raises, or returns something other than a CheckResult, counts as failed: it gives
    # passed=False, amount inf and error "<Type>: <message>", and a UserWarning naming owner. Passed and
    # unimplemented checks are left out. With first_only, stops after the first failure.
    failed: list[CheckResult] = []
    for constraint in constraints:
        name = type(constraint).__name__
        try:
            result = constraint.pre_check(subject) if stage == "pre" else constraint.post_check(subject)
            if not isinstance(result, CheckResult):
                raise TypeError(f"{stage}_check returned {type(result).__name__}, expected CheckResult")
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            warnings.warn(f"[{owner}] {name}.{stage}_check raised {error}", UserWarning)
            result = CheckResult(passed=False, message=f"raised {error}", amount=math.inf, error=error)
        if not result.implemented or result.passed:
            continue
        failed.append(dataclasses.replace(result, constraint=name, stage=stage))
        if first_only:
            break
    return failed


def _as_ground_truth(ground_truth: Any, symbol_library: SymbolLibrary, default_constant: Constant) -> Expression | None:
    """Return a ground truth as an ``Expression`` in ``symbol_library``, checked to parse and to fit the default spec.

    Shared by Evaluator, Dataset and Benchmark.add_dataset, which prefix the message.

    Raises:
        TypeError: If ``ground_truth`` is neither a token list nor an ``Expression``.
        ExpressionParseError: If it does not parse.
        ValueError: If it is an ndarray, or a free spec's ``value`` is outside the bounds it takes
            from ``default_constant``.
    """
    if ground_truth is None:
        return None
    if isinstance(ground_truth, np.ndarray):
        raise ValueError(
            "An ndarray ground_truth (a precomputed BED behaviour matrix) is not supported; provide a symbolic "
            "ground truth (a token list or an Expression). Pass a precomputed behaviour matrix to the BED ranking."
        )
    expr = _as_expression(ground_truth, symbol_library, "ground_truth")
    try:
        expr.tree
    except ExpressionParseError as e:
        raise ExpressionParseError(f"'ground_truth' does not parse: {e}") from None
    try:
        expr.resolve(default_constant)
    except ValueError as e:
        # resolve names its own argument, free_constants; the caller passed ground_truth.
        message = str(e).removeprefix("'free_constants': ")
        raise ValueError(f"The specs of 'ground_truth' do not fit the default spec: {message}") from None
    return expr


class Evaluator:
    """Score candidate expressions for an approach, enforce the run's limits and collect the results.

    The evaluator is an approach's view of the task:
    [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr] scores a candidate with
    the ranking function (RMSE by default) and stores it in ``models``. Each distinct model (an
    expression with its free-constant specs) is scored once; repeating it returns the cached model
    but still counts as proposed. Statuses, stopping, constraints and checkpoints are
    described in the [module docs][SRToolkit.evaluation.evaluator]. Usually built by
    [Dataset.create_evaluator][SRToolkit.dataset.dataset.Dataset.create_evaluator].

    Args:
        X: Input data of shape ``(n_samples, n_variables)``, one column per variable of
            ``symbol_library``.
        y: Targets of shape ``(n_samples,)``. RMSE needs ``y``, or a ``ground_truth`` whose free
            constants all have fixed values to generate it from.
        symbol_library: The tokens. ``None``: the active library
            ([get_active][SRToolkit.utils.symbol_library.SymbolLibrary.get_active]), or if none is
            active, [default_symbols(X.shape[1])][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols].
        budget: When the run must end, as a [Budget][SRToolkit.utils.types.Budget]. An ``int`` limits the
            calls to ``evaluate_expr``, repeats included: ``100`` is ``Budget(proposed=100)``. ``None``
            (default): no limit.
        success_threshold: Error strictly below which an expression counts as successful and
            evaluation stops. ``None``: the ranking's default (``1e-7`` for RMSE). Negative: never reached.
        ranking_function: ``"rmse"`` (default), ``"bed"``, a
            [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction] instance, or a
            ``"module.ClassName"`` import path (see [build_ranking][SRToolkit.evaluation.ranking.build_ranking]).
        ground_truth: The target expression, as a token list or an
            [Expression][SRToolkit.utils.expression.Expression] with the specs of its labelled
            constants. BED compares against it; RMSE generates ``y`` from it if ``y`` is not given.
        seed: Seed of the ranking (unless the setting ``evaluator.ranking_seed`` is set), recorded
            with the results. NumPy's global random state is not touched.
        metadata: Information about the run; a ``"dataset_name"`` key is copied to
            [EvalResult.dataset_name][SRToolkit.utils.types.EvalResult].
        required_constraints: [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint]s
            every evaluated expression must satisfy. ``None``: none, apart from the
            ``MaxConstants`` (default 8) and ``MaxTreeSize`` the settings ``evaluator.max_constants``
            and ``evaluator.max_expr_length`` add in front. A listed ``MaxConstants`` or
            ``MaxTreeSize`` replaces the one from its setting, unless that setting is set to another
            value than its default and differs from the listed limit: that raises ``ValueError``.
        advisory_constraints: Constraints whose failed checks are recorded in each model's
            ``advisory_violations`` without changing its error.
        variables: Information per variable, keyed by token (e.g. ``"X_0"``).
        target: Information about the target.
        named_constants: Information per named constant, keyed by token (e.g. ``"c"``).
        description: Free text about the task.
        reference_grammar: A [Grammar][SRToolkit.utils.grammar.grammar.Grammar] an approach may
            start from.
        constant_bounds: ``(lower, upper)`` range of free constants, used to build
            ``default_constant``. ``None``: ``(-5, 5)``.
        default_constant: The default spec of free constants, a
            [Constant][SRToolkit.utils.free_constants.Constant] template; a partial one is
            completed from ``constant_bounds``. ``None``: uniform over ``constant_bounds``.
        samplers: The input distribution, one [Sampler][SRToolkit.dataset.sampling.Sampler] or
            ``(low, high)`` pair per variable (a sequence, or a mapping by token), as for
            [BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge]; BED
            can draw its points from them.
        settings: The run's [Settings][SRToolkit.utils.settings.Settings]. ``None``: the defaults.
        checkpoint: A file to store the models and history in (see
            [Checkpoints][SRToolkit.evaluation.evaluator]). ``None`` (default): in memory.
        resume: Continue the run saved in ``checkpoint``, with the same data and settings (see
            [Checkpoints][SRToolkit.evaluation.evaluator]). If it already meets a limit, the
            evaluator starts stopped.
        snapshot_interval: Seconds between snapshots in a run with a ``checkpoint``. ``None``: a
            snapshot only when the step loop ends.

    Raises:
        ValueError: If ``X`` does not have one column per variable of ``symbol_library``,
            an ``int`` ``budget`` is not positive, the ranking lacks data it needs (e.g. RMSE with neither
            ``y`` nor ``ground_truth``), ``resume=True`` meets a checkpoint of another run or
            one with other settings, or another argument is out of range; the message names it.
        TypeError: If an argument has the wrong type (e.g. a single constraint instead of a
            sequence), or, with a ``checkpoint``, ``metadata``, ``samplers``, the ranking or a
            constraint cannot be saved.
        ExpressionParseError: If ``ground_truth`` does not parse.
        ImportError: If an import-path ``ranking_function`` or estimator cannot be imported.
        FileExistsError: If ``checkpoint`` exists and ``resume`` is ``False``.
        FileNotFoundError: If ``resume=True`` and ``checkpoint`` does not exist.
        sqlite3.OperationalError: If the ``checkpoint`` file cannot be created or opened.

    Attributes:
        X: The input data, read-only (the array you passed stays writable).
        symbol_library: The symbol library.
        ranking: The active [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction].
        settings: The settings.
        ground_truth: The target expression as an ``Expression``, or ``None``. An approach must
            not read it.
        budget: The [Budget][SRToolkit.utils.types.Budget]; without limits if none was given.
        success_threshold: The threshold in use, or ``None`` if there is none.
        seed: The seed.
        metadata: The metadata as passed.
        models: Read-only [view][SRToolkit.evaluation.model_store.ModelsView] of the
            [ModelResult][SRToolkit.utils.types.ModelResult] of every evaluated model, in the
            order they were first evaluated.
        stop_reason: Why evaluation stopped, or ``None`` while it runs.
        checkpoint: The ``checkpoint`` passed.
        snapshot_interval: The ``snapshot_interval`` passed.
        resumed_from: The [Snapshot][SRToolkit.evaluation.model_store.Snapshot] a resumed run
            continues from, or ``None``.
        limits: The run's limit segments (see [Extending runs][SRToolkit.evaluation.evaluator]).
        default_constant: The complete default spec of free constants.

    Examples:
        >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
        >>> y = np.array([3, 0, 3, 11])
        >>> se = Evaluator(X, y)
        >>> rmse = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"]).error
        >>> print(rmse < 1e-6)
        True

    Notes:
        Whether two expressions are equivalent is undecidable, so ``success_threshold`` is only
        a proxy for success. Inspect the best expressions manually.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        symbol_library: SymbolLibrary | None = None,
        budget: Budget | int | None = None,
        success_threshold: float | None = None,
        ranking_function: str | RankingFunction = "rmse",
        ground_truth: list[str] | Expression | None = None,
        seed: int | None = None,
        metadata: dict | None = None,
        required_constraints: Sequence[ExpressionConstraint] | None = None,
        advisory_constraints: Sequence[ExpressionConstraint] | None = None,
        variables: Mapping[str, "VariableInfo"] | None = None,
        target: "VariableInfo | None" = None,
        named_constants: Mapping[str, "VariableInfo"] | None = None,
        description: str = "",
        reference_grammar: Grammar | None = None,
        constant_bounds: tuple[float, float] | None = None,
        default_constant: Constant | None = None,
        samplers: "Mapping[str, Sampler | tuple[float, float]] | Sequence[Sampler | tuple[float, float]] | None" = None,
        settings: Settings | None = None,
        checkpoint: str | os.PathLike | None = None,
        resume: bool = False,
        snapshot_interval: float | None = 300.0,
    ):
        if settings is None:
            settings = Settings()
        if not isinstance(settings, Settings):
            raise TypeError(f"[Evaluator] settings must be a Settings, got {type(settings).__name__}.")
        self.settings = settings
        self.success_threshold = success_threshold
        self.metadata = metadata
        self._experiment_id: str = ""
        self.stop_reason: str | None = None
        self._interrupted = False  # set by a signal caught by stop_on_signals
        self._current_best_error = float("inf")

        if np.ndim(X) != 2:
            raise ValueError(f"[Evaluator] X must be a 2D array (n_samples, n_features), got shape {np.shape(X)}.")
        # Read-only views, so no ranking, approach or callback can change the run's data (the
        # fingerprint hashes it once); the caller's arrays stay writable.
        X = np.asarray(X).view()
        X.flags.writeable = False
        if y is not None:
            y = np.asarray(y).view()
            y.flags.writeable = False
        if symbol_library is None:
            try:
                symbol_library = SymbolLibrary.get_active()
            except RuntimeError:
                symbol_library = SymbolLibrary.default_symbols(X.shape[1])
        variables_in_library = symbol_library.get_symbols_of_type("var")
        if X.shape[1] != len(variables_in_library):
            raise ValueError(
                f"[Evaluator] X has {X.shape[1]} columns but the symbol library has {len(variables_in_library)} "
                f"variables {variables_in_library}; give one column per variable."
            )
        self.symbol_library = symbol_library
        self.budget = _as_budget(budget)
        # The counts a row must raise to use some of the budget (see max_consecutive_skips).
        self._limited = [name for name in COUNTS if getattr(self.budget, name) is not None] or ["proposed"]
        self.seed = seed
        if snapshot_interval is not None and not snapshot_interval > 0:
            raise ValueError(f"[Evaluator] snapshot_interval must be positive or None, got {snapshot_interval!r}.")
        if checkpoint is not None and not os.fspath(checkpoint):
            raise ValueError("[Evaluator] checkpoint must not be empty; pass None for a database in memory.")
        if resume and checkpoint is None:
            raise ValueError("[Evaluator] resume=True needs a checkpoint to resume.")

        # Constraints: types first (both lists), then the limit settings, then set-up copies.
        required = (
            () if required_constraints is None else _as_constraint_tuple(required_constraints, "required_constraints")
        )
        advisory = (
            () if advisory_constraints is None else _as_constraint_tuple(advisory_constraints, "advisory_constraints")
        )
        required = _add_limit_constraints(required, settings.evaluator.changed())
        self._required_constraints = tuple(_set_up_copy(c, symbol_library) for c in required)

        # Background knowledge from the same values the evaluator fits with; it holds the set-up
        # copies of the advisory constraints. Imported here: SRToolkit.dataset imports this module.
        from SRToolkit.dataset.background_knowledge import BackgroundKnowledge

        self._background_knowledge = BackgroundKnowledge(
            symbol_library,
            samplers=samplers,
            constraints=advisory,
            reference_grammar=reference_grammar,
            description=description,
            variables={} if variables is None else variables,
            target=target,
            named_constants={} if named_constants is None else named_constants,
            default_constant=default_constant,
            **({} if constant_bounds is None else {"constant_bounds": constant_bounds}),
        )
        # BackgroundKnowledge stores its constraints as a tuple; the field is typed Iterable.
        self._advisory_constraints = cast(tuple[ExpressionConstraint, ...], self._background_knowledge.constraints)
        self.default_constant = cast(Constant, self._background_knowledge.default_constant)
        try:
            self.ground_truth = _as_ground_truth(ground_truth, symbol_library, self.default_constant)
        except (TypeError, ValueError) as e:
            raise type(e)(f"[Evaluator] {e}") from None

        # The ranking function owns all of its data-derived state (parameter estimator for RMSE,
        # behaviour matrix + evaluation points bed_X for BED); the evaluator just calls score().
        # A ranking_seed (fixed per dataset) replaces the evaluator's seed here, so every ranking,
        # custom ones included, follows it without reading the setting itself.
        self.ranking: RankingFunction = build_ranking(ranking_function)
        ranking_seed = settings.evaluator.ranking_seed
        self.ranking.setup(
            X,
            y,
            self.ground_truth,
            self._background_knowledge,
            seed if ranking_seed is None else ranking_seed,
            settings,
        )

        if self.success_threshold is None:
            self.success_threshold = self.ranking.default_success_threshold()

        self._callbacks = CallbackDispatcher()
        self.X = X
        self._y = y
        self._targets_accessed: bool | None = False  # None: resumed from a checkpoint that does not say
        self._single_pass: bool | None = False  # as above

        # The callbacks' saved state, restored before the first evaluation event after a resume.
        self._callback_states: list[dict] | None = None
        self.resumed_from: Snapshot | None = None
        self._in_step = False  # inside se.step(): a signal takes effect when the step ends
        self.checkpoint = checkpoint
        self.snapshot_interval = snapshot_interval
        # The run's limit segments (see EvalResult.limits); a resume reads them from the checkpoint.
        self.limits: list[dict[str, Any]] = [
            {
                "calls": 0,
                "budget": self.budget.to_dict(),
                "success_threshold": None if self.success_threshold is None else float(self.success_threshold),
                "callbacks": None,  # not known yet: registered after construction, recorded at the first evaluation
                "previous_stop_reason": None,
            }
        ]
        self._callbacks_ready = False  # whether the callbacks' states are restored and recorded in limits
        self._unused_in_a_row = 0  # calls and skips in a row that used none of the budget
        # With simplify_expr: (input tokens, spec key) -> (stored tokens, specs, simplify warning or
        # None). In memory only, so a resumed run starts empty.
        self._stored_forms: dict[
            tuple[tuple[str, ...], str], tuple[tuple[str, ...], tuple[Constant, ...] | None, str | None]
        ] = {}
        # False once any session's ranking was not deterministic (a resume ANDs in the saved flag).
        self._deterministic = self.ranking.deterministic
        if checkpoint is not None:
            # Computed before the store, so that unsaveable values leave no checkpoint file behind.
            fingerprint = self._fingerprint()
            self._results_header()  # raises TypeError for unsaveable metadata

        # Last, so that a failing constructor leaves no checkpoint file behind.
        self._reevaluated: dict[int, ModelResult] = {}  # by index into models; kept in memory only
        self._store = ModelStore(checkpoint, "resume" if resume else "create")
        self.models = self._store.models
        self._started = time.monotonic()
        self._stopped_at: float | None = None  # when evaluation stopped, which ends wall_time
        self._earlier_time = 0.0  # wall_time at the point a resume continues from
        if checkpoint is None:
            return
        if resume:
            saved = self._store.get_header("fingerprint", {})
            changed = _fingerprint_changes(saved, fingerprint)
            if changed:
                self._store.close()
                hint = " Change limits with Dataset.extend_run." if set(changed) <= _LIMIT_KEYS else ""
                if "estimation.estimator_class" in set(changed) - saved.keys():  # so it was "minimize"
                    hint = (
                        ' The saved run used estimation.estimator_class="minimize": choose it, with the '
                        "run's own estimation.num_starts."
                    )
                raise ValueError(
                    f"[Evaluator] Cannot resume {os.fspath(checkpoint)!r}: these parameters differ from the "
                    f"saved run: {', '.join(changed)}.{hint}"
                )
            self.limits = from_json_safe(self._store.get_header("limits"))
            self.resumed_from = self._store.snapshot
            if self.resumed_from is not None:
                self._callback_states = self.resumed_from.callbacks
            self._deterministic = self._deterministic and self._store.get_header("results", {}).get(
                "deterministic", True
            )
            self._targets_accessed = self._store.get_header("results", {}).get("targets_accessed")
            self._single_pass = self._store.get_header("results", {}).get("single_pass")
            saved_reason = self._store.get_header("stop_reason")
            if saved_reason not in (None, "interrupted"):  # finished: kept whole, and stays stopped
                self.stop_reason = saved_reason
                self._stopped_at = self._started
                self._earlier_time = self._store.get_header("wall_time") or 0.0
            else:
                self._store.rewind()
                self._store.set_header("stop_reason", None)
                if self.resumed_from is not None:
                    self._unused_in_a_row = self._store.get_header("snapshot_unused_in_a_row", 0)
                    self._earlier_time = self._store.get_header("snapshot_wall_time", 0.0)
                self._store.set_header("wall_time", self._earlier_time)
            self._current_best_error = self._store.min_error
        else:
            self._store.set_header("fingerprint", fingerprint)
            self._store.set_header("seed", None if seed is None else int(seed))
            self._store.set_header("limits", to_json_safe(self.limits, "limits"))
        self._store.set_header("results", self._results_header())
        if self.stop_reason is None:
            # Limits the run already meets (e.g. after an extension that did not raise them).
            if self.success_threshold is not None and self._current_best_error < self.success_threshold:
                self.stop("success_threshold")
            self._check_limits()
        self._store.commit()

    def _check_limits(self) -> None:
        # Stop if the run has reached a limit; an earlier stop reason is kept.
        counts = self._store.counts
        counts["steps"] -= self._in_step  # a step counts once it has ended
        reached = self.budget.reached(counts, self.wall_time)
        if reached is not None:
            self.stop(f"budget:{reached}")
        elif 0 <= self.settings.evaluator.max_consecutive_skips <= self._unused_in_a_row:
            self.stop("max_consecutive_skips")

    def _row_added(self, before: dict[str, int]) -> None:
        # After each call and skip, with the counts before it.
        counts = self._store.counts
        used = any(counts[name] > before[name] for name in self._limited)
        self._unused_in_a_row = 0 if used else self._unused_in_a_row + 1
        self._check_limits()

    def _fingerprint(self) -> dict[str, str]:
        # One hash per setting a resumed run must share with the saved one (see Checkpoints).
        parts: dict[str, Any] = {
            "X": self.X,
            "y": self._y,
            "ground_truth": None if self.ground_truth is None else list(self.ground_truth.tokens),
            "ranking_function": self.ranking,
            "required_constraints": list(self._required_constraints),
            "advisory_constraints": list(self._advisory_constraints),
            "symbol_library": self.symbol_library,
            "default_constant": self.default_constant,
            "seed": self.seed,
            # Normalised as in limits, so a threshold given as -1 and one read back as -1.0 match.
            "budget": self.budget.to_dict(),
            "success_threshold": None if self.success_threshold is None else float(self.success_threshold),
        }
        bk = self._background_knowledge
        parts["samplers"] = bk.samplers
        parts["constant_bounds"] = bk.constant_bounds
        if self.ground_truth is not None and self.ground_truth.free_constants:  # in any order
            parts["ground_truth_constants"] = sorted(self.ground_truth.free_constants, key=lambda c: c.label or "")
        # One entry per setting that differs from its default; the limits are in required_constraints.
        for section, fields in self.settings.to_dict()["sections"].items():
            if section in ("refit", "holdout"):  # used on the results after the run; the search ignores them
                continue
            for field, value in fields.items():
                if field == "section_class":  # a custom section's class path, not a setting
                    continue
                if section == "evaluator" and field in ("max_constants", "max_expr_length"):
                    continue
                parts[f"{section}.{field}"] = value
        # These two are recorded when they differ from the defaults of 2.0, not from today's. Recording
        # them like the others would block resuming runs saved so far.
        for field, old_default in (("estimator_class", "minimize"), ("num_starts", 1)):
            value = getattr(self.settings.estimation, field)
            parts.pop(f"estimation.{field}", None)
            if value != old_default:
                parts[f"estimation.{field}"] = value
        return {name: _fingerprint_hash(value, name) for name, value in parts.items()}

    def _results_header(self) -> dict[str, Any]:
        # What Results.from_checkpoint needs besides the models and history.
        return {
            "success_threshold": self.success_threshold,
            "metadata": to_json_safe(self.metadata, "metadata"),
            "default_constant": self.default_constant.to_dict(),
            "symbol_library": self.symbol_library.to_dict(),
            "deterministic": self._deterministic,
            "ranking": self.ranking.name,
            "targets_accessed": self._targets_accessed,
            "single_pass": self._single_pass,
        }

    def _mark_single_pass(self) -> None:
        # Called by SinglePassApproach; recorded in the results.
        self._single_pass = True
        if self.checkpoint is not None:
            self._store.set_header("results", self._results_header())  # saved with the next commit

    @property
    def y(self) -> np.ndarray | None:
        """The targets, read-only, or ``None`` if none were given.

        Reading them in an approach is allowed but discouraged: evaluate expressions through
        [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr]. A read before
        evaluation stops is recorded in the results (see
        [Reading the targets][SRToolkit.evaluation.evaluator]).
        """
        # The evaluator itself uses _y, so only outside reads count.
        if self._y is not None and self.stop_reason is None and not self._targets_accessed:
            self._targets_accessed = True
            if self.checkpoint is not None and not self._store.closed:
                self._store.set_header("results", self._results_header())  # saved with the next commit
        return self._y

    @property
    def should_stop(self) -> bool:
        """Whether evaluation has stopped (``stop_reason`` is set); an approach loops while it is ``False``.

        After a signal caught by
        [stop_on_signals][SRToolkit.evaluation.evaluator.Evaluator.stop_on_signals], reading it
        outside a [step][SRToolkit.evaluation.evaluator.Evaluator.step] stops with ``"interrupted"``.

        See Also:
            - [stop][SRToolkit.evaluation.evaluator.Evaluator.stop]: stop with a reason of your own.
        """
        if self._interrupted and not self._in_step and self.stop_reason is None:
            self.stop("interrupted")
        return self.stop_reason is not None

    @contextmanager
    def step(self, size: int | None = None) -> Generator[None, None, None]:
        """Record one step of an approach, and defer an interrupt to its end.

        The calls and skips made in the ``with`` block get the number of the step in the run's
        [history][SRToolkit.utils.types.RunHistory], which also saves the time it ended. The step loop of
        [Approach][SRToolkit.approaches.approach.Approach] wraps each step in it; an approach with its own
        ``search`` can do the same.

        Inside the block a signal caught by
        [stop_on_signals][SRToolkit.evaluation.evaluator.Evaluator.stop_on_signals] stops
        evaluation only when the block ends (also with an exception), so a step is never cut in
        half and a resumed run matches an uninterrupted one. Other stops apply at once, except a
        budget's limit on steps, which is checked when the block ends. If evaluation has already
        stopped, no step is recorded.

        Args:
            size: The number of expressions the step proposes. If fewer calls and skips are made, the
                step was cut short and its end time is ``nan``. ``None`` (default): it was cut short if
                evaluation stopped inside it. A step left by an exception is always cut short.

        Raises:
            RuntimeError: If a step is in progress.

        See Also:
            - [stop_on_signals][SRToolkit.evaluation.evaluator.Evaluator.stop_on_signals]: catch the signals.

        Examples:
            >>> se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 3.0]), budget=Budget(steps=1))
            >>> with se.step():
            ...     _ = se.evaluate_expr(["X_0"])
            >>> se.stop_reason, se.history.step.tolist()
            ('budget:steps', [1])
        """
        if self.stop_reason is not None:
            yield
            return
        self._store.begin_step()
        if self.budget.steps is not None:
            self._unused_in_a_row = 0
        first = self._store.counts["generated"]
        self._in_step = True
        try:
            yield
            if size is None:
                complete = self.stop_reason is None
            else:
                complete = self._store.counts["generated"] - first >= size
            self._store.end_step(self.wall_time if complete else None)
            self._in_step = False
            self._check_limits()
        finally:
            if self._in_step:  # left by an exception
                self._in_step = False
                if not self._store.closed:  # e.g. by a failed commit, which is the exception to report
                    self._store.end_step(None)
            if self._interrupted and self.stop_reason is None:
                self.stop("interrupted")

    @property
    def snapshot_due(self) -> bool:
        """Whether a snapshot is due.

        ``True`` once ``snapshot_interval`` seconds or more have passed since the last snapshot
        (or the start) and a call or skip was counted since. Always ``False`` without a ``checkpoint``
        or with ``snapshot_interval=None``.

        See Also:
            - [save_snapshot][SRToolkit.evaluation.evaluator.Evaluator.save_snapshot]: save one.
        """
        return (
            self.checkpoint is not None
            and self.snapshot_interval is not None
            and self._store.snapshot_due(self.snapshot_interval)
        )

    def save_snapshot(self, state: bytes) -> None:
        """Save a snapshot of the run, replacing the previous one, and commit.

        The snapshot holds ``state``, the global random states (Python's ``random``, NumPy's and,
        if imported, PyTorch's), the callbacks' states and how far the run has come, so a resumed run
        continues exactly from here. Does nothing without a ``checkpoint``. Only the step loop of
        [Approach][SRToolkit.approaches.approach.Approach] should call it, between two steps.

        Args:
            state: The approach's search state, as returned by its
                [dump_search_state][SRToolkit.approaches.approach.Approach.dump_search_state].

        Raises:
            TypeError: If a callback's state cannot be saved.

        See Also:
            - [snapshot_due][SRToolkit.evaluation.evaluator.Evaluator.snapshot_due]: whether one is due.
        """
        if self.checkpoint is None:
            return
        # Callbacks not yet restored from the snapshot this run resumed from keep their saved state.
        callbacks = self._callback_states if self._callback_states is not None else self._callbacks.get_state()
        headers = {
            "wall_time": (now := self.wall_time),
            "snapshot_wall_time": now,  # this and the next are what a resume restores
            "snapshot_unused_in_a_row": self._unused_in_a_row,
        }
        self._store.save_snapshot(state, _capture_rngs(), callbacks, headers)

    @contextmanager
    def stop_on_signals(self) -> Generator[None, None, None]:
        """Stop evaluation on SIGINT (Ctrl-C) or SIGTERM while the ``with`` block runs.

        The first signal stops evaluation with the reason ``"interrupted"`` at the next read of
        ``should_stop`` or call to
        [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr] outside a
        [step][SRToolkit.evaluation.evaluator.Evaluator.step], or at the end of the block, and
        commits the checkpoint. A second signal raises ``KeyboardInterrupt`` at once. So a cluster
        job sent SIGTERM before it is killed can resume without losing work, if the approach
        implements the [step interface][SRToolkit.approaches.approach.Approach.supports_steps].

        The previous handlers are restored at the end of the block. Outside the main thread, where
        Python cannot install signal handlers, the block runs without them.

        Raises:
            KeyboardInterrupt: At a second signal.

        See Also:
            - [step][SRToolkit.evaluation.evaluator.Evaluator.step]: defer the stop to the end of a step.

        Examples:
            >>> se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 3.0]))
            >>> with se.stop_on_signals():
            ...     while not se.should_stop:
            ...         se.stop("done")  # an approach's search loop
        """
        # signal.signal raises ValueError outside the main thread, so run the block unprotected there.
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        # Python runs a handler in the main thread between two bytecodes, so it can interrupt the
        # evaluator anywhere, e.g. halfway through a store insert. It therefore only sets a flag;
        # should_stop, evaluate_expr and the end of the block or of a step turn the flag into a
        # stop at a point where the evaluator is consistent.
        def handler(signum: int, frame: Any) -> None:
            if self._interrupted:  # a second signal: the user insists, abort at once
                raise KeyboardInterrupt
            self._interrupted = True

        # signal.signal returns the handler it replaces, kept to be restored at the end.
        previous = {sig: signal.signal(sig, handler) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            yield
        finally:
            # Runs on a normal end and on an exception (including the KeyboardInterrupt above).
            for sig, old in previous.items():
                # None: the old handler was not installed from Python; fall back to the default.
                signal.signal(sig, signal.SIG_DFL if old is None else old)
            if self._interrupted:
                # A flag not yet turned into a stop (e.g. the search returned right after the
                # signal) still records "interrupted" and commits; an earlier stop reason is kept.
                self.stop("interrupted")
                # Reset, so a later block or should_stop does not see this signal again.
                self._interrupted = False

    def stop(self, reason: str) -> None:
        """Stop evaluation and record why; if it has already stopped, the first reason is kept.

        An approach calls this when it ends its search with budget left, e.g. because its search
        space is exhausted, so the results explain the early end. Commits the checkpoint.

        Args:
            reason: Short free text, saved as
                [EvalResult.stop_reason][SRToolkit.utils.types.EvalResult].

        Raises:
            ValueError: If ``reason`` is not a non-empty ``str``.

        See Also:
            - [should_stop][SRToolkit.evaluation.evaluator.Evaluator.should_stop]: whether evaluation has stopped.

        Examples:
            >>> se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]))
            >>> se.stop("grammar exhausted")
            >>> se.stop("other")
            >>> se.should_stop, se.stop_reason
            (True, 'grammar exhausted')
        """
        if not isinstance(reason, str) or not reason:
            raise ValueError(f"[Evaluator.stop] reason must be a non-empty str, got {reason!r}.")
        if self.stop_reason is None:
            self.stop_reason = reason
            self._stopped_at = time.monotonic()
            if self.checkpoint is not None:
                self._store.set_header("stop_reason", reason)
            self._commit()

    def _setup_callbacks(self) -> None:
        if self._callbacks_ready:
            return
        # Callbacks are registered after construction, so they are set up at the first counted
        # call of evaluate_expr or count_skip: restore their saved states, then record them in the
        # current limit segment, or warn if a plain resume has other ones. A config that cannot be
        # saved raises here, at the start, also without a checkpoint (results are saved with their
        # limits).
        configs = [cb.to_dict() for cb in self._callbacks.get_callbacks()]
        saved = to_json_safe(configs, "callbacks")
        if self._callback_states is not None:
            self._callbacks.set_state(self._callback_states)
            self._callback_states = None
        segment = self.limits[-1]
        if segment["callbacks"] is None:
            if self.checkpoint is not None:
                recorded = [*self.limits[:-1], {**segment, "callbacks": configs}]
                self._store.set_header("limits", to_json_safe(recorded, "limits"))
            segment["callbacks"] = configs
        elif saved != to_json_safe(segment["callbacks"], "callbacks"):
            warnings.warn(
                "[Evaluator] The callbacks differ from those this part of the run started with; "
                "change limits with Dataset.extend_run.",
                UserWarning,
            )
        self._callbacks_ready = True

    def count_skip(self, reason: str, expr: list[str] | Expression | None = None) -> ModelResult | None:
        """Record one expression the approach skipped without evaluating it, by reason.

        Call it for each expression a ``search`` discards without passing it to ``evaluate_expr``, so the
        results show how many it discarded and why (see
        [EvalResult.skips][SRToolkit.utils.types.EvalResult]). Only a budget's ``generated`` limit counts
        it. The built-in approaches use the reasons ``"evaluated"`` (evaluated before), ``"rejected"``
        (breaks a required constraint) and ``"not_expression"`` (e.g. a latent vector that does not
        decode); others are allowed. Step approaches report skips through
        [Candidate][SRToolkit.approaches.approach.Candidate] instead.

        The callbacks' [on_skip][SRToolkit.evaluation.callbacks.Callback.on_skip] or too many skips in a
        row can stop evaluation (see [Stopping][SRToolkit.evaluation.evaluator]). Once it has stopped,
        skips are not recorded.

        Args:
            reason: Why the expression was skipped.
            expr: The skipped expression, if it is one. It is looked up as by
                [get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model], and the history then
                holds the model it repeats.

        Returns:
            The model of ``expr`` if it was evaluated before, otherwise ``None``.

        Raises:
            ValueError: If ``reason`` is not a non-empty ``str``.
            TypeError: If ``expr`` is neither a token list nor an ``Expression``.

        Examples:
            >>> se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 3.0]))
            >>> _ = se.evaluate_expr(["X_0"])
            >>> se.count_skip("evaluated", ["X_0"]).expr
            ['X_0']
            >>> se.count_skip("not_expression")
            >>> se.skips
            {'evaluated': 1, 'not_expression': 1}
        """
        if not isinstance(reason, str) or not reason:
            raise ValueError(f"[Evaluator.count_skip] reason must be a non-empty str, got {reason!r}.")
        index = None if expr is None else self._find(expr)
        if self.stop_reason is None:
            self._setup_callbacks()
            before = self._store.counts
            self._store.add_skip(reason, index)
            self._row_added(before)
            event = ExprSkipped(
                reason=reason,
                skips_in_a_row=self._unused_in_a_row,
                evaluation_number=self.total_evaluations,
                experiment_id=self._experiment_id,
                counts=self.counts,
                wall_time=self.wall_time,
            )
            callback_reason = self._callbacks.on_skip(event)
            if callback_reason is not None:
                self.stop(callback_reason)
            if self._store.commit_due:
                self._commit()
        return None if index is None else self.models[index]

    def close(self) -> None:
        """Commit and close the database of ``models`` and the history.

        Call it when done with the evaluator: a ``checkpoint`` file is then complete on its own.
        Collect the results first: afterwards every method that reads or writes ``models`` or the
        history raises ``sqlite3.ProgrammingError``. Closing again does nothing.

        Raises:
            sqlite3.Error: If the final commit fails; the database is closed anyway, and the
                checkpoint keeps what was committed before.
        """
        if not self._store.closed:
            self._commit()
        self._store.close()

    def _commit(self, wall_time: float | None = None) -> None:
        # Commit with the wall time (now, unless given) so far, so a checkpoint keeps it also after
        # a crash.
        if self.checkpoint is not None:
            self._store.set_header("wall_time", self.wall_time if wall_time is None else wall_time)
        self._store.commit()

    @property
    def wall_time(self) -> float:
        """Seconds the run has taken, from the evaluator's creation until evaluation stopped (or now).

        A resumed run adds the time of its earlier sessions up to the snapshot it continues from; the
        time of the work it lost does not count.
        """
        end = time.monotonic() if self._stopped_at is None else self._stopped_at
        return self._earlier_time + end - self._started

    @property
    def total_evaluations(self) -> int:
        """Number of counted calls to ``evaluate_expr``, cache hits included.

        Calls made after evaluation stopped are not counted.
        """
        return self._store.counts["proposed"]

    @property
    def counts(self) -> dict[str, int]:
        """The length of the run so far, as [EvalResult.counts][SRToolkit.utils.types.EvalResult.counts].

        Compare it with ``budget`` to see how much is left; ``"steps"`` includes the step in
        progress.
        """
        return self._store.counts

    @property
    def skips(self) -> dict[str, int]:
        """How many expressions the approach skipped, by reason.

        See Also:
            - [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip]: count one.
        """
        return self._store.skips

    @property
    def history(self) -> RunHistory:
        """Everything the approach put forward so far, in order, loaded into memory."""
        return self._store.history

    def trace(self, count: Count = "proposed") -> list[int | None]:
        """Return which model each call was for, in order.

        Args:
            count: What to list instead of the calls: one of [COUNTS][SRToolkit.utils.types.COUNTS].

        Returns:
            Indices into ``models``, as [EvalResult.trace][SRToolkit.utils.types.EvalResult.trace].
        """
        return self._store.trace(count)

    @property
    def required_constraints(self) -> tuple[ExpressionConstraint, ...]:
        """The set-up copies of the required constraints, in the order they are checked.

        The ``MaxConstants`` and ``MaxTreeSize`` added by the settings (if any) come first. Passing
        this tuple back as ``required_constraints`` with the same settings gives the same ones.
        """
        return self._required_constraints

    @property
    def advisory_constraints(self) -> tuple[ExpressionConstraint, ...]:
        """The set-up copies of the advisory constraints, in the order given."""
        return self._advisory_constraints

    @property
    def background_knowledge(self) -> "BackgroundKnowledge":
        """What the task tells the approach besides the data (read-only).

        Built from the constructor's arguments; its ``constraints`` are the advisory constraints.
        """
        return self._background_knowledge

    def describe(self) -> str:
        r"""Return the task as text for people and LLM prompts, without the answer.

        [BackgroundKnowledge.describe][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.describe]
        of [background_knowledge][SRToolkit.evaluation.evaluator.Evaluator.background_knowledge]
        with [required_constraints][SRToolkit.evaluation.evaluator.Evaluator.required_constraints]
        listed as enforced. For an evaluator from
        [Dataset.create_evaluator][SRToolkit.dataset.dataset.Dataset.create_evaluator] it equals
        [Dataset.describe][SRToolkit.dataset.dataset.Dataset.describe]. It does not mention the
        ground truth, success threshold, ranking or budget.

        Returns:
            The description, lines separated by ``"\n"``, without a trailing newline.

        See Also:
            - [priors][SRToolkit.evaluation.evaluator.Evaluator.priors]: the constraints as records.

        Examples:
            >>> from SRToolkit.utils.expression_constraints import MaxTreeDepth
            >>> X = np.array([[1.0], [2.0]])
            >>> se = Evaluator(X, X[:, 0], symbol_library=SymbolLibrary.from_symbol_list(["+", "*", "C"], 1),
            ...     advisory_constraints=[MaxTreeDepth(4)])
            >>> print(se.describe())
            Symbols: +, *, C, X_0
            Free constants are fitted in [-5.0, 5.0].
            Enforced constraints (expressions that break them are rejected):
              - at most 8 free constants
            Hints (advisory, may be ignored):
              - expression tree at most 4 levels deep
        """
        return self._background_knowledge.describe(self._required_constraints)

    def priors(self) -> dict[str, list[dict[str, Any]]]:
        """Return the constraints as records, the structured form of ``describe``.

        For an evaluator from ``create_evaluator`` it equals
        [Dataset.priors][SRToolkit.dataset.dataset.Dataset.priors].

        Returns:
            ``{"required": [...], "advisory": [...]}``: the
            [summary][SRToolkit.utils.expression_constraints.ExpressionConstraint.summary] of each of
            ``required_constraints`` and ``advisory_constraints``, in order.

        See Also:
            - [describe][SRToolkit.evaluation.evaluator.Evaluator.describe]: the task as text.
        """
        return {
            "required": [c.summary() for c in self._required_constraints],
            "advisory": [c.summary() for c in self._advisory_constraints],
        }

    def _stored_form(self, expr: Expression, warn: bool = False) -> Expression:
        # The stored form (see the module docs), with its specs sorted by label. Simplified with
        # simplify_expr (as given if that fails, with a warning if warn and the expression parses),
        # folded with fold_constants, then canonicalised with canonicalise_constants if no specs are
        # left. Shared by every lookup so they match. An unchanged input is returned itself, so its
        # tree is parsed once. With simplify_expr the result is cached per input, so repeats are not
        # simplified again and get the same stored form even with simplify_max_time; the cache keeps
        # tokens, not Expressions, so it holds no trees.
        s = self.settings.evaluator
        mode = s.fold_constants
        if s.simplify_expr:
            key = expr._key()
            cached = self._stored_forms.pop(key, None)
            if cached is not None:
                self._stored_forms[key] = cached  # reinserted last: evicted least recently used first
                stored, stored_specs, message = cached
                if warn and message is not None:
                    warnings.warn(message)
                return self._as_stored(expr, stored, stored_specs)
            message = None
        stored_form = expr
        folded = False
        if s.simplify_expr:
            try:
                stored_form = simplify(
                    expr,
                    rules=s.simplify_rules,
                    max_iterations=s.simplify_max_iterations,
                    max_nodes=s.simplify_max_nodes,
                    max_time=s.simplify_max_time,
                    fold=mode,
                    fold_aware=s.simplify_fold_aware,
                )
                folded = True
            except BaseException as e:
                # A panic in egglog's Rust code is a PanicException, which is not an Exception.
                if not isinstance(e, Exception) and type(e).__name__ != "PanicException":
                    raise
                # A malformed expression is scored "invalid" as given; its status says why.
                if not isinstance(e, ExpressionParseError):
                    message = f"Unable to simplify: {expr}, problems with subexpression {e}"
                    if warn:
                        warnings.warn(message)
        if mode != "none" and not folded:
            try:
                stored_form = fold(expr, mode=mode)
            except ExpressionParseError:
                pass  # scored as given, as "invalid"
        specs = stored_form.free_constants
        sorted_specs = tuple(sorted(specs, key=lambda c: c.label or "")) if specs else None
        if s.canonicalise_constants and sorted_specs is None:
            # The ranking gets the canonical tokens, so the fit's seed is that of the canonical form.
            stored_form = canonicalise(stored_form)
        tokens = stored_form.tokens
        if s.simplify_expr:
            if len(self._stored_forms) >= _STORED_FORM_CACHE_SIZE:
                del self._stored_forms[next(iter(self._stored_forms))]
            # Interned, so entries share token strings; an unchanged input shares the key's tuple.
            key = (tuple(map(sys.intern, key[0])), key[1])
            stored = key[0] if tokens == key[0] else tuple(map(sys.intern, tokens))
            self._stored_forms[key] = (stored, sorted_specs, message)
        return self._as_stored(stored_form, tokens, sorted_specs)

    def _as_stored(self, expr: Expression, tokens: Sequence[str], specs: tuple[Constant, ...] | None) -> Expression:
        # The Expression with these tokens and sorted specs: expr itself if they are its own, so an
        # unchanged input (or the simplified form) keeps its parsed tree.
        if tuple(tokens) == expr.tokens and (specs or ()) == expr.free_constants:
            return expr
        return Expression(list(tokens), self.symbol_library, specs)

    def get_model(self, expr: list[str] | Expression) -> ModelResult | None:
        """Return the result of an already evaluated expression, or ``None``.

        Uses no budget and fires no callbacks. The expression is matched in its [stored
        form][SRToolkit.evaluation.evaluator], together with the specs that remain.

        Args:
            expr: The expression, as an infix token list or an
                [Expression][SRToolkit.utils.expression.Expression] with the specs it was evaluated
                with.

        Returns:
            The cached [ModelResult][SRToolkit.utils.types.ModelResult], or ``None`` if ``expr`` has
            not been evaluated.

        Raises:
            TypeError: If ``expr`` is neither a token list nor an ``Expression``.

        See Also:
            - [stored_tokens][SRToolkit.evaluation.evaluator.Evaluator.stored_tokens]: the form ``expr`` is stored in.
            - [check_constraints][SRToolkit.evaluation.evaluator.Evaluator.check_constraints]: pre-check
              a candidate before evaluating it.

        Examples:
            >>> X = np.array([[1.0], [2.0]])
            >>> se = Evaluator(X, X[:, 0], symbol_library=SymbolLibrary.from_symbol_list(["+"], 1))
            >>> se.get_model(["X_0"]) is None
            True
            >>> _ = se.evaluate_expr(["X_0"])
            >>> se.get_model(["X_0"]).status
            'ok'
        """
        index = self._find(expr)
        return None if index is None else self.models[index]

    def _find(self, expr: list[str] | Expression) -> int | None:
        # The index into models of an already evaluated expression.
        stored = self._stored_form(_as_expression(expr, self.symbol_library))
        found = self._store.lookup(list(stored.tokens), _spec_key(stored.free_constants))
        return None if found is None else found[0]

    def stored_tokens(self, expr: list[str] | Expression) -> list[str]:
        """Return the tokens of the stored form of ``expr``.

        These are the tokens
        [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr] stores ``expr``
        under (see [Stored form][SRToolkit.evaluation.evaluator]), so two inputs with the same
        stored tokens and the same remaining specs are one model. Approaches use it to recognise
        repeats among expressions not yet evaluated. Costs no budget and records nothing.

        Args:
            expr: The expression, as an infix token list or an
                [Expression][SRToolkit.utils.expression.Expression] with its specs.

        Returns:
            The stored form as a list of infix tokens.

        Raises:
            TypeError: If ``expr`` is neither a token list nor an ``Expression``.

        See Also:
            - [get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model]: the model of an evaluated expression.
            - [check_constraints][SRToolkit.evaluation.evaluator.Evaluator.check_constraints]: pre-check
              a candidate before evaluating it.

        Examples:
            >>> X = np.array([[1.0], [2.0]])
            >>> se = Evaluator(X, X[:, 0], settings=Settings(evaluator={"canonicalise_constants": True}))
            >>> "".join(se.stored_tokens(["C_3", "*", "X_0", "+", "C_3"]))
            'C_0*X_0+C_0'
        """
        return list(self._stored_form(_as_expression(expr, self.symbol_library)).tokens)

    def check_constraints(self, expr: list[str] | Expression) -> tuple[list[CheckResult], list[CheckResult]]:
        """Run the constraints' pre-checks on an expression without evaluating it.

        The call costs no budget, fires no callbacks and records nothing. An approach can use it to
        skip candidates that would be rejected, or to filter them by the advisory constraints. Only
        pre-checks run, since post-checks need a scored model.

        The pre-checks are the ones
        [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr] runs, on the same
        [stored form][SRToolkit.evaluation.evaluator], so an empty ``required`` list means
        ``evaluate_expr(expr)`` will not reject ``expr`` in a pre-check. Unlike evaluation, every
        failed pre-check is reported, not only the first. A check that raises is reported as
        failed, with ``error`` set, and emits a ``UserWarning``.

        Args:
            expr: The expression, as an infix token list or an
                [Expression][SRToolkit.utils.expression.Expression] with its specs.

        Returns:
            A tuple ``(required, advisory)`` of lists with one
            [CheckResult][SRToolkit.utils.types.CheckResult] per failed pre-check of
            ``required_constraints`` and of ``advisory_constraints``, in order, with
            ``constraint`` and ``stage="pre"`` filled in. A list is empty if all its pre-checks pass.

        Raises:
            TypeError: If ``expr`` is neither a token list nor an ``Expression``.
            ExpressionParseError: If ``expr`` is not a well-formed expression.
            ValueError: If a spec of ``expr`` does not fit the expression or ``default_constant``
                (see [Expression.resolve][SRToolkit.utils.expression.Expression.resolve]).

        See Also:
            - [get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model]: the model of an evaluated expression.
            - [stored_tokens][SRToolkit.evaluation.evaluator.Evaluator.stored_tokens]: the form ``expr`` is stored in.

        Examples:
            >>> from SRToolkit.utils.expression_constraints import MaxConstants, MaxTreeDepth
            >>> X = np.array([[1.0], [2.0], [3.0]])
            >>> se = Evaluator(X, X[:, 0], symbol_library=SymbolLibrary.default_symbols(1),
            ...     required_constraints=[MaxConstants(1)], advisory_constraints=[MaxTreeDepth(2)])
            >>> required, advisory = se.check_constraints(["C", "*", "sin", "(", "X_0", "+", "C", ")"])
            >>> [(r.constraint, r.message) for r in required]
            [('MaxConstants', '2 constants, limit 1')]
            >>> [(r.constraint, r.message) for r in advisory]
            [('MaxTreeDepth', 'depth 4, limit 2')]
            >>> se.check_constraints(["C", "*", "X_0"])
            ([], [])
        """
        expr = _as_expression(expr, self.symbol_library)
        if expr.free_constants:
            expr.resolve(self.default_constant)  # before parsing, as in evaluate_expr
        expr.tree  # raises ExpressionParseError for a malformed expression
        stored = self._stored_form(expr)
        return (
            _failed_checks(self._required_constraints, "pre", stored),
            _failed_checks(self._advisory_constraints, "pre", stored),
        )

    def register_callbacks(self, callbacks: Callback | CallbackDispatcher | None = None) -> None:
        """Add callbacks for monitoring and early stopping to those already registered.

        The evaluator enforces ``success_threshold`` and ``budget`` itself; callbacks add further stop
        conditions.

        Register callbacks before the first counted call of ``evaluate_expr`` or ``count_skip``:
        that call restores their saved states (in a resumed run) and records their configs in
        [limits][SRToolkit.utils.types.EvalResult]. A callback registered later receives events,
        but it is not recorded and its saved state is not restored. A
        [Dataset][SRToolkit.dataset.dataset.Dataset] sends the experiment start and end hooks; on
        an evaluator you built yourself, call them yourself.

        Args:
            callbacks: A single [Callback][SRToolkit.evaluation.callbacks.Callback], or a
                [CallbackDispatcher][SRToolkit.evaluation.callbacks.CallbackDispatcher] whose
                callbacks are added. ``None`` adds nothing.

        Raises:
            TypeError: If ``callbacks`` is of another type (e.g. a list).

        Examples:
            >>> from SRToolkit.evaluation.callbacks import EarlyStoppingCallback
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> y = np.array([3, 0, 3, 11])
            >>> se = Evaluator(X, y)
            >>> se.register_callbacks(EarlyStoppingCallback(threshold=5))
            >>> _ = se.evaluate_expr(["X_1"])
            >>> se.stop_reason
            'early_stopping:success_threshold'
        """
        if isinstance(callbacks, Callback):
            self._callbacks.add(callbacks)
        elif isinstance(callbacks, CallbackDispatcher):
            for cb in callbacks.get_callbacks():
                self._callbacks.add(cb)
        elif callbacks is not None:
            raise TypeError(
                "[Evaluator.register_callbacks] Expected a Callback, a CallbackDispatcher or None, "
                f"got {type(callbacks).__name__}."
            )

    def evaluate_expr(self, expr: list[str] | Expression, *, verbose: int = 0) -> ModelResult | None:
        """Evaluate an expression, or return its cached model.

        A new expression is parsed, checked against the constraints, scored by the ranking function and
        stored in ``models`` (statuses and the order of checks are in the [module
        docs][SRToolkit.evaluation.evaluator]). An expression whose [stored
        form][SRToolkit.evaluation.evaluator] and remaining specs match a stored model is not scored
        again; that model is returned. Either way the call is added to the history and reported to the
        callbacks: ``on_expr_evaluated`` for every call, plus ``on_best_expression`` when the error
        improves on the best so far. Evaluation then stops if the error is below ``success_threshold``, a
        limit is reached, or a callback asks to stop (see [Stopping][SRToolkit.evaluation.evaluator]).

        Args:
            expr: The expression, as an infix token list or an
                [Expression][SRToolkit.utils.expression.Expression], whose specs of labelled
                constants are used (see [Free constants][SRToolkit.evaluation.evaluator]).
                Constants without a spec, and a spec's unset ``prior`` or ``bounds``, use
                ``default_constant``.
            verbose: ``0`` (default): no logging. ``1``: log at DEBUG level (logger
                ``SRToolkit.evaluation.evaluator``) each new expression with its final status,
                error, ``status_detail`` and, if any, fitted parameters, and each cache hit. ``2``:
                also let NumPy floating-point warnings through while scoring.

        Returns:
            The expression's [ModelResult][SRToolkit.utils.types.ModelResult], as ``models``
            stores it: its ``expr`` in the stored form, its ``error`` under the active ranking
            function (``+inf`` if the ``status`` is not ``"ok"``), the fitted ``parameters`` and
            the ``status_detail`` of a failure. A new copy each call: changing it saves nothing.
            ``None`` if evaluation has already stopped: the call then warns and is not counted.

        Raises:
            TypeError: If ``expr`` is neither a token list nor an ``Expression``, or a spec of it
                cannot be saved; nothing is then recorded or counted.
            ValueError: If a spec of ``expr`` does not fit the expression or ``default_constant``
                (see [Expression.resolve][SRToolkit.utils.expression.Expression.resolve]); nothing
                is then recorded or counted.

        See Also:
            - [get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model]: look up an evaluated
              expression without spending budget.

        Examples:
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> y = np.array([3, 0, 3, 11])
            >>> se = Evaluator(X, y, seed=42)
            >>> model = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
            >>> print(model.error < 1e-6, model.status, round(float(model.parameters[0]), 3))
            True ok 2.0
            >>> # A labelled constant with a spec of its own: started from U(0, 10), fitted within (0, 10)
            >>> from SRToolkit.dataset import UniformSampling
            >>> from SRToolkit.utils import Constant, Expression
            >>> spec = Constant(label="C_0", prior=UniformSampling(0, 10), bounds=(0.0, 10.0))
            >>> se = Evaluator(X, y, seed=42)
            >>> model = se.evaluate_expr(Expression(["C_0", "*", "X_1", "-", "X_0"], free_constants=[spec]))
            >>> print(model.error < 1e-6, model.free_constants == (spec,))
            True True
            >>> # With the setting evaluator.simplify_expr, the simplified expression is scored and stored
            >>> X = np.array([[0, 1], [0, 2], [0, 3]])
            >>> settings = Settings(evaluator={"simplify_expr": True})
            >>> se = Evaluator(X, np.array([2, 3, 4]), seed=42, success_threshold=-1, settings=settings)
            >>> model = se.evaluate_expr(["C", "+", "X_0", "*", "X_1", "/", "X_0"])
            >>> "".join(model.expr), bool(0.99 < model.parameters[0] < 1.01)
            ('C+X_1', True)
        """
        if self.should_stop:
            warnings.warn(
                f"[Evaluator] Evaluation has already stopped ({self.stop_reason}); "
                "the call is not evaluated or counted.",
                UserWarning,
            )
            return None
        else:
            expr = _as_expression(expr, self.symbol_library)
            if expr.free_constants:
                # Specs that do not fit raise here, not as a failed simplification or fold.
                expr.resolve(self.default_constant)
            expr = self._stored_form(expr, warn=True)
            expr_list = list(expr.tokens)
            expr_str = str(expr)
            specs = expr.free_constants or None
            spec_key = _spec_key(specs)
            self._setup_callbacks()

            before = self._store.counts
            found = self._store.lookup(expr_list, spec_key)
            if found is not None:
                index, error, status = found
                if verbose > 0:
                    logger.debug("Already evaluated %s", expr_str)
                self._store.add_call(index)
            else:
                model = self._evaluate_new(expr, expr_str, verbose)
                model.free_constants = specs
                try:
                    index = self._store.add(expr_list, spec_key, model)
                except TypeError as e:
                    # The ranking's output cannot be saved: a failure of the evaluation.
                    message = f"the model cannot be saved: {e}"
                    warnings.warn(f"[Evaluator] Error scoring expression {expr_str}: {message}")
                    model.ranking_data = {}
                    model.parameters = None
                    model.advisory_violations = []
                    model.error = np.inf
                    model.status = "error"
                    model.status_detail = message
                    index = self._store.add(expr_list, spec_key, model)
                if verbose > 0:
                    logger.debug(
                        "Evaluated expression %s: status %s, error %s%s%s",
                        expr_str,
                        model.status,
                        model.error,
                        f" ({model.status_detail})" if model.status_detail else "",
                        f", parameters {model.parameters}" if model.parameters is not None else "",
                    )
                error, status = model.error, model.status

            # Threshold before budget, so a call that does both records "success_threshold". A
            # cached model never meets the threshold or is a new best: the run would have stopped.
            if self.success_threshold is not None and error < self.success_threshold:
                self.stop("success_threshold")
            self._row_added(before)

            is_new_best = error < self._current_best_error
            if is_new_best:
                self._current_best_error = error
            event = ExprEvaluated(
                expression=expr_str,
                error=error,
                evaluation_number=self.total_evaluations,
                experiment_id=self._experiment_id,
                is_new_best=is_new_best,
                status=status,
                counts=self.counts,
                wall_time=self.wall_time,
            )
            reason = self._callbacks.on_expr_evaluated(event)
            if reason is not None:
                self.stop(reason)
            if is_new_best:
                best_event = BestExpressionFound(
                    experiment_id=self._experiment_id,
                    expression=expr_str,
                    error=error,
                    evaluation_number=self.total_evaluations,
                    counts=event.counts,
                    wall_time=event.wall_time,
                )
                reason = self._callbacks.on_best_expression(best_event)
                if reason is not None:
                    self.stop(reason)
            if self._store.commit_due:
                self._commit()
            return self.models[index]

    def _evaluate_new(self, expr: Expression, expr_str: str, verbose: int) -> ModelResult:
        # Parse first, so that each failure gets its own status, and the constraints, the ranking
        # and the compiler can assume a tree.
        expr_list = list(expr.tokens)
        if not expr.parses:
            return ModelResult(
                expr=expr_list, error=np.inf, status="invalid", status_detail=str(expr.parse_error), scored=False
            )

        advisory = _failed_checks(self._advisory_constraints, "pre", expr)

        failed = _failed_checks(self._required_constraints, "pre", expr, first_only=True)
        if failed:
            if failed[0].error is not None:
                return self._constraint_error(failed[0], expr_list, advisory)
            return ModelResult(
                expr=expr_list,
                error=np.inf,
                status="rejected",
                status_detail=f"{failed[0].constraint}: {failed[0].message}",
                advisory_violations=advisory,
                scored=False,
            )

        model = self._score(expr, expr_list, expr_str, verbose)
        model.advisory_violations = advisory
        return self._post_checked(model) if model.status == "ok" else model

    def _post_checked(self, model: ModelResult) -> ModelResult:
        # The scored model after the post-checks, rejected if a required one fails.
        failed = _failed_checks(self._required_constraints, "post", model, first_only=True)
        if failed:
            if failed[0].error is not None:
                return self._constraint_error(
                    failed[0], model.expr, model.advisory_violations, model.parameters, model.ranking_data
                )
            model.error = np.inf
            model.status = "rejected"
            model.status_detail = f"{failed[0].constraint}: {failed[0].message}"
            return model

        model.advisory_violations.extend(_failed_checks(self._advisory_constraints, "post", model))
        return model

    def _score(self, expr: Expression, expr_list: list[str], expr_str: str, verbose: int) -> ModelResult:
        try:
            with (
                np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore")
                if verbose < 2
                else nullcontext()
            ):
                result = self.ranking.score(expr)
        except Exception as e:
            # The expression is well-formed, so this is a failure of the evaluation; warn, since it
            # usually points at a bug rather than at the expression.
            message = f"{type(e).__name__}: {e}"
            warnings.warn(f"[Evaluator] Error scoring expression {expr_str}: {message}")
            return ModelResult(expr=expr_list, error=np.inf, status="error", status_detail=message, scored=True)

        score = float(result.score)
        detail = result.status_detail
        if result.status not in (None, "undefined", "rejected"):
            # Only "rejected" and "undefined" may come from a ranking; see RankingResult.status.
            message = f"the {self.ranking.name} ranking returned a status it may not set: {result.status!r}"
            warnings.warn(f"[Evaluator] Error scoring expression {expr_str}: {message}")
            return ModelResult(expr=expr_list, error=np.inf, status="error", status_detail=message, scored=True)
        status: Status
        if result.status == "rejected":
            status = "rejected"
        elif result.status == "undefined" or not np.isfinite(score):
            status = "undefined"
        else:
            status = "ok"

        if status == "ok":
            detail = None
        elif detail is None:
            detail = f"{self.ranking.name} score is {score}" if status == "undefined" else "rejected by the ranking"

        return ModelResult(
            expr=expr_list,
            error=score if status == "ok" else np.inf,
            parameters=result.parameters,
            ranking_data=result.extra,
            status=status,
            status_detail=detail,
            scored=True,
        )

    @staticmethod
    def _constraint_error(
        result: CheckResult,
        expr_list: list[str],
        advisory: list[CheckResult],
        parameters: np.ndarray | None = None,
        ranking_data: dict[str, Any] | None = None,
    ) -> ModelResult:
        # A required check raised: a failure of the evaluation, not of the expression.
        return ModelResult(
            expr=expr_list,
            error=np.inf,
            parameters=parameters,
            ranking_data=ranking_data if ranking_data is not None else {},
            status="error",
            status_detail=f"{result.constraint}.{result.stage}_check raised {result.error}",
            advisory_violations=advisory,
            scored=result.stage == "post",
        )

    def reevaluate(self, expr: list[str] | Expression, parameters: Sequence[float] | np.ndarray) -> ModelResult:
        """Score an already-evaluated expression with other constants, after evaluation has stopped.

        The results get the new constants as ``refitted_parameters`` if they give a lower error than the
        model's ``best_error`` under the run's ranking and pass the required constraints' post-checks. If the ranking or a
        check raises, a ``UserWarning`` is issued and the model stays unchanged. If the ranking does
        not use targets (``needs_targets`` is ``False``, e.g. BED), they are always stored and the
        error stays the same. See [Reevaluation][SRToolkit.evaluation.evaluator].

        Args:
            expr: The expression as the model stores it (``ModelResult.expr``, with its
                ``free_constants``); it is not simplified, folded or canonicalised first.
            parameters: One finite value per parameter of ``expr``, in the order of
                [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels]. They may
                lie outside the bounds of the constants.

        Returns:
            A copy of the model as the results will have it: with the new constants, or unchanged if
            they were not kept or its status is not ``"ok"``.

        Raises:
            RuntimeError: If evaluation has not stopped yet.
            ValueError: If no model is stored for ``expr`` and its specs, or ``parameters`` has
                the wrong length or a value that is not finite.
            TypeError: If ``expr`` is neither a token list nor an ``Expression``.

        See Also:
            - [Refit][SRToolkit.evaluation.result_augmentation.Refit]: finds better constants.
            - [get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model]: the model with the
              search's constants.

        Examples:
            >>> X = np.array([[1.0], [2.0], [3.0]])
            >>> spec = Constant(label="C_0", bounds=(0.0, 1.0))
            >>> expr = Expression(["C_0", "*", "X_0"], free_constants=[spec])
            >>> se = Evaluator(X, 2 * X[:, 0], seed=0)
            >>> print(round(float(se.evaluate_expr(expr).error), 2))
            2.16
            >>> se.stop("done")
            >>> model = se.reevaluate(expr, [2.0])
            >>> print(round(model.error, 2), model.refitted_error, se.get_results()[0].success)
            2.16 0.0 True
        """
        if self.stop_reason is None:
            raise RuntimeError(
                "[Evaluator.reevaluate] Evaluation has not stopped yet; expressions are reevaluated only after the search."
            )
        # Not brought to its stored form: a second simplification can change a stored form again.
        stored = _as_expression(expr, self.symbol_library)
        found = self._store.lookup(list(stored.tokens), _spec_key(stored.free_constants))
        if found is None:
            raise ValueError(
                f"[Evaluator.reevaluate] No model is stored for '{stored}'; pass the expression as a model stores it "
                "(ModelResult.expr, with its free_constants)."
            )
        index = found[0]
        current = self._reevaluated.get(index) or self.models[index]
        if current.status != "ok":
            return current
        parameters = np.array(parameters, dtype=float)
        if parameters.shape != (stored.num_parameters,) or not np.all(np.isfinite(parameters)):
            raise ValueError(
                f"[Evaluator.reevaluate] '{stored}' needs {stored.num_parameters} finite parameters, got {parameters}."
            )

        error = current.error
        if self.ranking.needs_targets:
            model = self._score(_with_fixed_constants(stored, parameters), list(stored.tokens), str(stored), 0)
            model.parameters = parameters
            model.free_constants = current.free_constants
            if model.status == "ok":
                model = self._post_checked(model)
            if model.status != "ok" or not model.error < current.best_error:
                return copy.deepcopy(current)
            error = model.error
        current = dataclasses.replace(current, refitted_error=error, refitted_parameters=parameters)
        self._reevaluated[index] = current
        return copy.deepcopy(current)

    def get_metric(
        self,
        expr: list[str] | Expression,
        metric: str | Callable[[Callable[[np.ndarray], np.ndarray], np.ndarray, np.ndarray], float] = "r2",
    ) -> float:
        """Return another metric of an already-evaluated model, without using the budget.

        Lets an approach steer its search by a measure other than the ranking error (e.g. R² or a
        custom callable) without reading ``y`` itself. The metric is computed with the
        model's fitted parameters on the evaluator's ``X`` and ``y``; nothing is counted or
        recorded. The model must already have been evaluated with the same specs by
        [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr], so that
        un-evaluated expressions cannot be scored for free.

        Args:
            expr: The expression, as in [get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model].
            metric: A built-in name in [REGRESSION_METRICS][SRToolkit.utils.measures.REGRESSION_METRICS]
                (``"mse"``, ``"rmse"``, ``"mae"``, ``"r2"``, ``"nrmse"``), or a callable
                ``metric(predict, X, y) -> float``, where ``predict(X) -> y_pred`` has the fitted
                parameters bound in.

        Returns:
            The metric value. ``NaN`` if the model's status is not ``"ok"``, the metric raises, the
            ranking uses no targets (BED), or ``y`` was not given to the evaluator (RMSE generated
            it from the ground truth).

        Raises:
            ValueError: If ``expr`` has not been evaluated yet with these specs, or ``metric`` is an
                unknown name.
            TypeError: If ``metric`` is neither a string nor a callable, or ``expr`` is neither a
                token list nor an ``Expression``.

        See Also:
            - [evaluate_metric][SRToolkit.evaluation.evaluator.evaluate_metric]: score fitted
              parameters on any data.

        Examples:
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> y = np.array([3, 0, 3, 11])
            >>> se = Evaluator(X, y, seed=42)
            >>> _ = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
            >>> print(se.get_metric(["C", "*", "X_1", "-", "X_0"], "r2") > 0.999)
            True
            >>> # A custom measure: worst-case absolute residual.
            >>> def max_abs_residual(predict, X, y):
            ...     return float(np.max(np.abs(predict(X) - y)))
            >>> print(se.get_metric(["C", "*", "X_1", "-", "X_0"], max_abs_residual) < 1e-6)
            True
        """
        # The metric first, so an unknown one raises even for a model that gives nan.
        _metric_function(metric, "Evaluator.get_metric")
        stored = self._stored_form(_as_expression(expr, self.symbol_library))
        found = self._store.lookup(list(stored.tokens), _spec_key(stored.free_constants))
        if found is None:
            raise ValueError(
                f"[Evaluator.get_metric] Expression '{stored}' has not been evaluated yet. "
                "Call evaluate_expr() on it first so its constants are fitted and cached."
            )

        model = self.models[found[0]]

        # Prediction-based metrics need targets and a fitted model: undefined for rankings
        # without targets (BED) and for models that could not be scored.
        if not self.ranking.needs_targets or self._y is None:
            return float("nan")
        if model.status != "ok":
            return float("nan")

        return evaluate_metric(
            stored,
            model.parameters,
            self.X,
            self._y,
            metric,
            self.symbol_library,
            backend=self.settings.evaluator.backend,
        )

    def get_results(
        self,
        approach_name: str = "",
        top_k: int = 100,
        results: "Results | None" = None,
        keep_all_models: bool = True,
    ) -> "Results":
        """Return the run's results as an [EvalResult][SRToolkit.utils.types.EvalResult] in a ``Results``.

        Models changed by [reevaluate][SRToolkit.evaluation.evaluator.Evaluator.reevaluate] have
        their new ``error`` and ``parameters``. This commits the checkpoint but does not stop
        evaluation, so it can be called during a run; a checkpoint records the run as finished only
        once evaluation stops. [Approach.run][SRToolkit.approaches.approach.Approach.run] stops it when
        the search returns; after calling ``search`` directly, call ``stop`` yourself.

        Args:
            approach_name: The name of the approach that produced the expressions.
            top_k: The number of best models to keep as top models; all if negative or larger than
                the number evaluated, none if ``0``.
            results: A [Results][SRToolkit.evaluation.results.Results] to append this run to, in
                place. ``None``: a new one.
            keep_all_models: If ``True`` (default), the result holds every model and the history
                (with a ``UserWarning`` above 1,000,000 models). If ``False``, it holds only a
                [RunSummary][SRToolkit.utils.types.RunSummary] with the ``top_k`` best models, so
                memory and file size do not grow with the run, and reading its ``all_models``
                raises ``ValueError``.

        Returns:
            ``results`` (or the new ``Results``) with this run appended. Its ``stop_reason`` is
            ``"returned"`` if evaluation has not stopped, and its ``deterministic`` is ``False`` if
            the ranking of any session of the run was not deterministic. Its ``targets_accessed`` is
            ``True`` if ``y`` was read before evaluation stopped, in any session (see
            [Reading the targets][SRToolkit.evaluation.evaluator]), and its ``single_pass`` is
            ``True`` if a [SinglePassApproach][SRToolkit.approaches.approach.SinglePassApproach]
            made the run.

        Raises:
            ValueError: If ``keep_all_models`` is ``False`` and ``top_k <= 0``.

        See Also:
            - [Results.from_checkpoint][SRToolkit.evaluation.results.Results.from_checkpoint]: the
              results from a checkpoint file, with the search's constants.

        Examples:
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> y = np.array([3, 0, 3, 11])
            >>> se = Evaluator(X, y)
            >>> _ = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
            >>> results = se.get_results(top_k=1)
            >>> print(results[0].best_expr, results[0].min_error < 1e-6)
            C*X_1-X_0 True
        """
        if not keep_all_models and top_k <= 0:
            raise ValueError(f"[Evaluator.get_results] keep_all_models=False needs top_k >= 1, got {top_k}.")
        wall_time = self.wall_time  # read once: it still grows if evaluation has not stopped
        self._commit(wall_time)
        if results is None:
            results = Results()

        summary = None
        models: Sequence[ModelResult] = self.models
        if not keep_all_models:
            models, summary = [], self._store.summary(top_k)
        results._add_results(
            models,
            self.history if summary is None else RunHistory(),
            top_k,
            self.success_threshold,
            approach_name,
            self.metadata,
            self.default_constant,
            self.stop_reason or "returned",
            summary,
            self.limits,  # _add_results copies limits
            self.symbol_library,
        )
        results.results[-1].wall_time = wall_time
        results.results[-1].deterministic = self._deterministic
        results.results[-1].ranking = self.ranking.name
        results.results[-1].targets_accessed = self._targets_accessed
        results.results[-1].single_pass = self._single_pass
        results.results[-1].seed = self.seed
        if self._reevaluated:
            # In the order of evaluation, which breaks ties.
            changed = [copy.deepcopy(model) for _, model in sorted(self._reevaluated.items(), key=lambda item: item[0])]
            results.results[-1]._replace_models(changed)
        return results
