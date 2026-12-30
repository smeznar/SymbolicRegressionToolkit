"""Base class and configuration of symbolic regression approaches.

## Lifecycle

One approach object can run many experiments. Each part of it sets up one kind of state:

- ``__init__``: the hyperparameters, stored unchanged on attributes of the same name (see
  Hyperparameters and saving below).
- [adapt][SRToolkit.approaches.approach.Approach.adapt]: what the task alone determines, e.g. a
  grammar for its symbol library or a trained model; how often it runs is set by
  [adaptation_scope][SRToolkit.approaches.approach.Approach.adaptation_scope]. A resumed run
  adapts again or loads the adapted state.
- the search: everything a run learns. The search does not change the approach object, so one
  run cannot leak into the next: a step approach keeps what it learns in the state ``start``
  returns, an approach with its own ``search`` in that call's local variables.

## Hyperparameters and saving

An approach's hyperparameters are its constructor parameters. Store each one on an attribute of the
same name and leave it unchanged. Put anything derived from it, or learned in ``adapt``, on other
attributes:

```python
class MySearch(Approach):
    def __init__(self, population_size: int = 50, grammar: Grammar | None = None, name: str = "MySearch"):
        super().__init__(name)
        self.population_size = population_size
        self.grammar = grammar
```

That is all an approach needs in order to be saved and rebuilt. An
[ExperimentGrid][SRToolkit.experiments.ExperimentGrid] does this for every job, including jobs run
from the command line or on a cluster.

- [to_dict][SRToolkit.approaches.approach.Approach.to_dict] saves ``name``, ``approach_class`` (the
  class's import path) and one entry per constructor parameter. An object with its own
  ``to_dict`` method, such as a [Grammar][SRToolkit.utils.grammar.Grammar], is saved as that dict
  and comes back as a dict unless your ``from_dict`` converts it (see below). Values must
  be ones that can be saved (see [serialization][SRToolkit.utils.serialization]). ``*args`` and
  ``**kwargs`` are not saved.
- [Approach.from_dict][SRToolkit.approaches.approach.Approach.from_dict] imports the class named by
  ``approach_class`` and calls its constructor with the saved values. Keys the constructor doesn't
  take are ignored and missing ones take its defaults, so configs saved before a parameter was
  added or removed still load.

Take ``name`` as a constructor parameter, as above, so users can run two variants in one grid, e.g.
``MySearch(name="MySearch-large", population_size=200)``. The approaches of a grid need different
names.

**Overriding ``from_dict``.** Override it when a saved value must be converted back, such as the
dict a ``Grammar`` was saved as, or to read a renamed key. It receives decoded values. Finish by
calling ``super().from_dict``:

```python
    @classmethod
    def from_dict(cls, d):
        if d.get("grammar") is not None:
            d = {**d, "grammar": Grammar.from_dict(d["grammar"])}
        return super().from_dict(d)
```

**Overriding ``to_dict``.** This is rarely needed. If you do, start from ``super().to_dict()`` and
change its entries, so the result keeps ``name`` and ``approach_class`` and stays JSON-safe.

## Three ways to implement the search

An approach implements one of:

- [search][SRToolkit.approaches.approach.Approach.search]: its own loop that calls
  ``evaluate_expr`` until ``should_stop``;
- the **step interface**: the framework runs the loop and the approach proposes expressions and
  learns from their results;
- [propose][SRToolkit.approaches.approach.SinglePassApproach.propose] of a
  [SinglePassApproach][SRToolkit.approaches.approach.SinglePassApproach]: it computes its
  expressions from the data at once (see Single-pass approaches below).

The step interface consists of:

- [start][SRToolkit.approaches.approach.Approach.start]``(se, seed)`` seeds the random
  generators and returns a new search state (e.g. no population yet);
- [ask][SRToolkit.approaches.approach.Approach.ask]``(se, state)`` proposes the next
  expressions: the first call creates them from scratch (e.g. a random population), later ones
  build on what ``tell`` stored;
- [tell][SRToolkit.approaches.approach.Approach.tell]``(se, state, candidates, results)``
  updates the state in place from their [ModelResult][SRToolkit.utils.types.ModelResult]s (e.g.
  selects the next population); an approach that learns nothing from the results (e.g. random
  sampling) doesn't need to implement it;
- [dump_search_state][SRToolkit.approaches.approach.Approach.dump_search_state] and
  [load_search_state][SRToolkit.approaches.approach.Approach.load_search_state] save and
  restore the state between two steps; they pickle it by default.

The state is any object ``ask`` and ``tell`` can change in place, or ``None`` if the search keeps
nothing. The framework passes the same object to every ``ask``, ``tell`` and
``dump_search_state`` call of a session (one ``run`` call, new or resumed) and never replaces it.
A step approach does not also override ``search``: a resumed run continues the step loop without
calling it.

One **step** is one ``ask``, the evaluation of its candidates and one ``tell``. What it covers (one
sample, a batch, a generation of a genetic algorithm) is the approach's choice; document it. Only
the framework evaluates: ``start``, ``ask`` and ``tell`` never call ``evaluate_expr``, so every
evaluation falls in a step, which an interrupt lets finish and a snapshot never splits.

## Which one to implement

``search`` is the simpler choice: write the loop as you would anyway, or call a library that runs
its own. For a method that reads the targets and returns its answer, such as sparse regression or a
pretrained transformer, use ``SinglePassApproach``. Runs of both write checkpoints like any other,
so their results survive a crash, but a stopped run starts again from the beginning.

The step interface takes more work, since the search state is passed between calls. In return,
a stopped or crashed run continues from its last snapshot and finds the same models as a run
that was never stopped (see [Checkpoints][SRToolkit.evaluation.evaluator]), provided ``ask``
and ``tell`` depend only on the state, the adapted approach object and the global random states
(Python, NumPy, PyTorch), which the framework saves. A random generator of the approach's own
(e.g. a ``numpy.random.Generator``) therefore belongs in the state, not on the object.

Worked examples in the repository: ``examples/custom_approach_random_search.py`` (``search``),
``examples/custom_approach_step_interface.py`` (the step interface, with an extended run) and
``examples/custom_approach_single_pass.py`` (``propose``).

## The step loop

For a step approach, the framework runs this loop (this is what the inherited ``search`` does).
An approach that overrides ``search`` runs its own loop instead, and ``start``, ``ask`` and
``tell`` are never called. ``snapshots`` is true when the evaluator has a checkpoint:

```python
state = approach.start(se, seed)
if snapshots:
    approach.dump_search_state(state)  # fails early if the state cannot be saved
stepped, complete = False, True
while not se.should_stop:
    stepped = True
    if snapshots and se.snapshot_due:
        se.save_snapshot(approach.dump_search_state(state))
    candidates = approach.ask(se, state)
    if not candidates:
        break  # as if search had returned
    with se.step(len(candidates)):
        results = []
        for candidate in candidates:
            if se.should_stop:
                break
            if candidate is None:  # not an expression: neither looked up nor evaluated
                results.append(se.count_skip("not_expression"))
                continue
            if not isinstance(candidate, Candidate):  # a token list or an Expression
                candidate = Candidate(candidate)
            # A candidate with values is evaluated or looked up with them (see Constants an approach fitted).
            if candidate.skip is None:
                results.append(se.evaluate_expr(candidate.expr))
            else:  # a skip: looked up without evaluating it (None if never evaluated) and counted
                results.append(se.count_skip(candidate.skip, candidate.expr))
    approach.tell(se, state, candidates[: len(results)], results)
    complete = len(results) == len(candidates)
if snapshots and stepped and complete:  # when the loop ends normally, unless its last step was cut
    se.save_snapshot(approach.dump_search_state(state))
```

Snapshots fall between steps, where nothing is half done. None is taken after an exception or
after a step that a stop cut short (its ``tell`` saw only part of its results), so that an
[extended run][SRToolkit.dataset.dataset.Dataset.extend_run] redoes that step in full.
[run][SRToolkit.approaches.approach.Approach.run] continues this loop from the evaluator's
snapshot when resuming, with ``state = approach.load_search_state(snapshot.state)`` (followed by
restoring the global random states) in place of ``start``, and calls ``search`` otherwise.

## Skips

A skip is an expression the approach discards without evaluating it. Skips are counted by reason
(see [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip]), and too many in a row stop
the run (see [Stopping][SRToolkit.evaluation.evaluator]).

A step approach reports a skip through its proposals, and the loop above counts them in order:

- a candidate with a ``skip`` reason, e.g. ``Candidate(expr, skip="rejected")`` (see
  [Candidate][SRToolkit.approaches.approach.Candidate]): it is looked up instead of evaluated,
  so ``tell`` still gets its model if it was evaluated before;
- ``None`` for something that is not an expression, counted as ``"not_expression"``.

## Single-pass approaches

A [SinglePassApproach][SRToolkit.approaches.approach.SinglePassApproach] implements only
``propose(X, y, seed)``, which returns its expressions, the most promising first. The framework
submits them to the evaluator until it stops, so the budget caps how many are scored, and the
ranking picks the best. Everything else (results, test scores, grids, bundles) works as for any
other approach. Its results have ``single_pass=True`` and ``targets_accessed=True``.

The budget does not cover what ``propose`` computes from ``y``, so do not compare these runs with
those of ``search`` or step approaches by the number of evaluations. Compare their final error,
success and wall time instead, and state that they are single-pass. An approach that tries many
expressions one after another should implement ``search`` or the step interface, so that its
evaluations are counted.

``propose`` gets only the data. What else it needs of the task (the symbol library, the bounds of
the constants, ...) comes through [adapt][SRToolkit.approaches.approach.Approach.adapt]: store it
there and set ``adaptation_scope`` to ``"experiment"``, or to ``"once"`` if the state is only
shared between identical tasks.

The approach has no step interface, so a stopped run starts again and cannot be extended.
A limit on time is checked only between submissions: it does not interrupt ``propose``.

## Constants an approach fitted

An approach that has values for the constants of an expression passes them along:
``Candidate(["C", "*", "X_0", "+", "C"], values=[2.0, 0.5])``. By default they are where the
evaluator starts its fit, moved into the task's bounds if they lie outside. With ``fixed=True`` the
expression is scored with exactly these values, also outside the bounds, and they are not refitted
after the run. ``ask`` and ``propose`` can return such candidates; an approach with its own
``search`` gives ``evaluate_expr`` an [Expression][SRToolkit.utils.expression.Expression] with
specs instead (see [free_constants][SRToolkit.utils.free_constants]).

Constants with values count toward the limit on constants, fixed ones too. Raise the dataset's
``max_constants`` (default 8) for approaches that return long sums, or these are rejected.

An approach does not need to fit constants itself: the evaluator fits those of a candidate without
values. If it needs the fit to choose what to return, it can use an
[estimator][SRToolkit.evaluation.parameter_estimator] in ``propose``:

```python
from SRToolkit.evaluation import LevenbergMarquardt

error, values = LevenbergMarquardt(X, y, self._library, seed=seed).estimate_parameters(expr)
candidate = Candidate(expr, values=values, fixed=True)
```

This estimator uses the bounds [-5, 5]; pass the task's as ``default_constant`` if they differ.

To fit constants in another way, e.g. with a penalty that pushes the coefficients of unneeded terms
to zero, as in sparse regression, write your own estimator (see *Writing an estimator* in
[parameter_estimator][SRToolkit.evaluation.parameter_estimator]). An estimator only finds values:
removing the terms whose coefficients are close to zero is up to the approach.
"""

import importlib.util
import inspect
import math
import pickle
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np

from SRToolkit.bundle._relocate import _auto_bind, _import_class
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.model_store import _restore_rngs
from SRToolkit.utils.expression import Expression, _as_expression, _label_constants
from SRToolkit.utils.expression_constraints import ExpressionConstraint
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.serialization import from_json_safe, to_json_safe

if TYPE_CHECKING:
    # Imported for annotations only: SRToolkit.dataset imports this module.
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
    from SRToolkit.utils.types import Budget, ModelResult


def check_dependencies(modules: Sequence[str], extra: str = "approaches") -> None:
    """Check that optional modules are installed, with a ``pip install`` hint if not.

    Call it in the constructor of an approach that needs optional dependencies, so a missing
    module fails before any experiment runs. The modules themselves are looked up, not imported.

    Args:
        modules: Import names to check, e.g. ``["torch", "pymoo"]``.
        extra: The package extra that installs them; the hint is
            ``pip install 'symbolic-regression-toolkit[<extra>]'``.

    Raises:
        ImportError: If any module is missing; the message lists every missing one.
    """
    missing = []
    for module in modules:
        try:
            found = importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:  # a dotted name whose parent package is missing
            found = False
        if not found:
            missing.append(module)
    if missing:
        raise ImportError(
            f"Missing optional dependencies: {', '.join(missing)}. Install them manually or with: "
            f"pip install 'symbolic-regression-toolkit[{extra}]'"
        )


_ADAPTATION_SCOPES = ("never", "once", "experiment")


def _check_adaptation_scope(approach: "Approach") -> None:
    """Raise ValueError if ``approach.adaptation_scope`` is not one of the three allowed values."""
    if approach.adaptation_scope not in _ADAPTATION_SCOPES:
        raise ValueError(
            f"[{type(approach).__name__}] adaptation_scope is {approach.adaptation_scope!r}; "
            f"it must be one of {', '.join(repr(v) for v in _ADAPTATION_SCOPES)}."
        )


def _check_step_budget(approach: "Approach", budget: "Budget") -> None:
    """Raise ValueError if ``budget`` limits steps and ``approach`` lacks the step interface."""
    if budget.steps is not None and not approach.supports_steps:
        raise ValueError(
            f"[{type(approach).__name__}] A budget on steps needs an approach with the step interface "
            "(start/ask/tell); limit something else, e.g. Budget(proposed=...)."
        )


def _init_params(cls: type) -> list[str]:
    """Return the named (positional-or-keyword and keyword-only) parameters of ``cls.__init__``."""
    kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return [p.name for p in inspect.signature(cls).parameters.values() if p.kind in kinds]


@dataclass(frozen=True)
class Candidate:
    """An expression an approach proposes from ``ask`` or ``propose``, and how it is handled.

    See [ask][SRToolkit.approaches.approach.Approach.ask],
    [propose][SRToolkit.approaches.approach.SinglePassApproach.propose] and the
    [step loop][SRToolkit.approaches.approach].

    Attributes:
        expr: The expression, as a token list or an
            [Expression][SRToolkit.utils.expression.Expression] carrying the specs of its labelled
            constants.
        skip: ``None`` (default) to evaluate it. A reason (e.g. ``"duplicate"`` or ``"rejected"``)
            marks it as a skip: it is not evaluated, and only a budget's ``generated`` limit counts it;
            ``tell`` gets its earlier model, or ``None`` if it was never evaluated. It is counted as a
            skip under this reason (see
            [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip]).
        values: One value per constant of ``expr``, in the order of
            [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels] (a labelled
            constant that occurs twice has one value). ``None`` (default): the evaluator chooses
            where to start the fit. Stored as a tuple.
        fixed: ``True`` scores ``expr`` with exactly these ``values``; ``False`` (default) starts the
            fit from them. See [Constants an approach fitted][SRToolkit.approaches.approach].

    Raises:
        ValueError: If ``skip`` is neither ``None`` nor a non-empty ``str``, a value is not finite,
            ``values`` are given for an ``Expression`` that has specs, or ``fixed`` is set without
            ``values``. A wrong number of values raises when the candidate is submitted.

    Examples:
        >>> Candidate(["C", "*", "X_0", "+", "C"], values=[2, 0.5], fixed=True).values
        (2.0, 0.5)
    """

    expr: "list[str] | Expression"
    skip: str | None = None
    values: Sequence[float] | None = None
    fixed: bool = False

    def __post_init__(self) -> None:
        """Validate the fields and store ``values`` as a tuple of floats."""
        if self.skip is not None and (not isinstance(self.skip, str) or not self.skip):
            raise ValueError(f"[Candidate] skip must be None or a non-empty str, got {self.skip!r}.")
        if self.values is None:
            if self.fixed:
                raise ValueError("[Candidate] fixed=True needs values.")
            return
        values = tuple(float(value) for value in self.values)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"[Candidate] values must be finite, got {values}.")
        if isinstance(self.expr, Expression) and self.expr.free_constants:
            raise ValueError("[Candidate] give either values or an Expression with free_constants, not both.")
        object.__setattr__(self, "values", values)


def _submit(se: Evaluator, item: "Candidate | list[str] | Expression | None") -> "ModelResult | None":
    # Evaluate one proposal, or count it as a skip.
    if item is None:
        return se.count_skip("not_expression")
    c = item if isinstance(item, Candidate) else Candidate(item)
    expr = c.expr
    if c.values is not None:
        given = _as_expression(expr, se.symbol_library)
        if given.parses:  # a malformed expression is scored "invalid", which says why
            labelled = _label_constants(given)
            labels = labelled.parameter_labels
            if len(labels) != len(c.values):
                raise ValueError(
                    f"[Candidate] {str(given)!r} has {len(labels)} constants, but values has {len(c.values)}."
                )
            values = c.values if c.fixed else np.clip(c.values, *cast(tuple, se.default_constant.bounds))
            specs = [Constant(label=name, value=float(v), fixed=c.fixed) for name, v in zip(labels, values)]
            expr = Expression(labelled.tokens, se.symbol_library, specs)
    return se.evaluate_expr(expr) if c.skip is None else se.count_skip(c.skip, expr)


class Approach(ABC):
    """Base class of symbolic regression approaches.

    Subclass it and implement either [search][SRToolkit.approaches.approach.Approach.search] or the
    step interface ([start][SRToolkit.approaches.approach.Approach.start],
    [ask][SRToolkit.approaches.approach.Approach.ask],
    [tell][SRToolkit.approaches.approach.Approach.tell]). For a method that computes its expressions
    from the data at once, subclass
    [SinglePassApproach][SRToolkit.approaches.approach.SinglePassApproach] instead. Override
    [adapt][SRToolkit.approaches.approach.Approach.adapt] for setup that depends on the task. Store
    each constructor parameter unchanged on an attribute of the same name, so the approach can be
    saved and rebuilt (see the [module docs][SRToolkit.approaches.approach]).

    Args:
        name: Name of the approach. It names the approach in results and progress tables and
            its result folders in an [ExperimentGrid][SRToolkit.experiments.ExperimentGrid],
            so the approaches of one grid need different names.

    Attributes:
        name: Name of the approach.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    def to_dict(self) -> dict:
        """Save the approach's hyperparameters to a JSON-safe dict.

        An object with a ``to_dict`` method (e.g. a [Grammar][SRToolkit.utils.grammar.Grammar]) is
        saved as its ``to_dict()``. See [Hyperparameters and saving][SRToolkit.approaches.approach]
        in the module docs, also for overriding it.

        Returns:
            A dict accepted by ``json.dumps``, with the keys ``name``, ``approach_class`` (the
            class's import path, ``"<module>.<qualname>"``) and one per named constructor
            parameter (``*args`` and ``**kwargs`` are not saved). Values are encoded as in
            [serialization][SRToolkit.utils.serialization].

        Raises:
            AttributeError: If a constructor parameter has no attribute of the same name.
            TypeError: If a value cannot be saved (see
                [serialization][SRToolkit.utils.serialization]); the message names it.

        See Also:
            - [from_dict][SRToolkit.approaches.approach.Approach.from_dict]: rebuild the approach.
        """
        cls = type(self)
        d: dict[str, Any] = {"name": self.name, "approach_class": f"{cls.__module__}.{cls.__qualname__}"}
        for param in _init_params(cls):
            if not hasattr(self, param):
                raise AttributeError(
                    f"[{cls.__name__}] to_dict() reads the constructor parameter {param!r} from the attribute "
                    f"self.{param}, which is not set. Store it there or override to_dict()."
                )
            value = getattr(self, param)
            d[param] = value.to_dict() if hasattr(value, "to_dict") and not isinstance(value, type) else value
        try:
            return to_json_safe(d, cls.__name__)
        except TypeError as e:
            raise TypeError(f"{e} To save such values, override to_dict().") from e

    @property
    def adaptation_scope(self) -> Literal["never", "once", "experiment"]:
        """When the framework calls [adapt][SRToolkit.approaches.approach.Approach.adapt].

        - ``"never"`` (default): never.
        - ``"experiment"``: before every ``search``.
        - ``"once"``: before the first experiment of each
          [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach] call or grid
          job; the adapted state can be saved and reused (see
          [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load]).

        A loaded state is not checked against the dataset: an existing file is used as is. To adapt
        again after the dataset changed, delete the file or call
        [adapt_one][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_one] with ``force=True``.

        Returns:
            ``"never"``, ``"once"`` or ``"experiment"``. Any other value makes
            [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach] raise
            ``ValueError`` before any ``adapt``, and
            [add_approach][SRToolkit.experiments.experiment_grid.ExperimentGrid.add_approach]
            raise it when the approach is added.
        """
        return "never"

    def adapt(
        self,
        X: np.ndarray,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
        seed: int | None = None,
    ) -> None:
        """Adapt the approach to a task before searching, without seeing the targets.

        The framework calls it before ``search()``, as
        [adaptation_scope][SRToolkit.approaches.approach.Approach.adaptation_scope] says. Use
        what you need and ignore the rest. It must not fit or evaluate expressions on data (e.g.
        through an evaluator kept from an earlier run).

        The default does nothing. Override it when ``adaptation_scope`` is ``"once"`` or
        ``"experiment"``. With ``"experiment"``, a resumed run adapts again, so ``adapt`` should
        give the same result for the same inputs and ``seed`` for a resumed run to equal an
        uninterrupted one.

        Args:
            X: Inputs of shape ``(n_samples, n_variables)``, columns in the symbol library's
                variable order.
            background_knowledge: What the task tells the approach besides the data (see
                [BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge]).
            required_constraints: The constraints the evaluator will enforce.
            seed: Random seed for a reproducible adaptation, or ``None`` for an unseeded one. The
                framework passes the run's seed, or the first one if several seeds share the state.
        """

    def search(self, evaluator: Evaluator, seed: int | None = None) -> None:
        """Run the search of one experiment.

        The default runs the step interface: ``start``, then the step loop shown in the
        [module docs][SRToolkit.approaches.approach]. Approaches without the step interface
        override it, keeping the search state in local variables. Evaluate expressions only
        through ``evaluate_expr``, which returns their [ModelResult][SRToolkit.utils.types.ModelResult];
        the framework collects the results.

        Search while ``evaluator.should_stop`` is ``False``; it turns ``True`` when the run must
        end, e.g. the budget or the success threshold is reached. To end the search early (e.g. the
        search space is exhausted), call ``evaluator.stop`` with a reason; returning without it is
        recorded as ``"returned"``.

        The task is in ``evaluator.symbol_library``, ``evaluator.background_knowledge`` and, as
        text, ``evaluator.describe()``. Do not read ``evaluator.ground_truth``: it is the answer.
        Reading the targets ``evaluator.y`` is allowed but discouraged, and recorded in the results
        (see [Reading the targets][SRToolkit.evaluation.evaluator]).
        Report expressions discarded without evaluation with
        [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip]. If the search works in
        iterations, wrap each in ``with evaluator.step():`` (see
        [step][SRToolkit.evaluation.evaluator.Evaluator.step]), so the results record its steps. A
        dataset's budget on steps still needs the step interface.

        Args:
            evaluator: Evaluator used to score expressions.
            seed: Random seed for a reproducible search, or ``None``.

        Raises:
            NotImplementedError: If the approach implements neither ``search`` nor ``ask``, or
                implements ``ask`` without ``start``.

        See Also:
            - [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr]: score an
              expression.
            - [stop][SRToolkit.evaluation.evaluator.Evaluator.stop]: end the run early with a
              reason.
        """
        if not self.supports_steps:
            raise NotImplementedError(
                f"[{type(self).__name__}] implements neither search() nor the step interface (start/ask/tell)."
            )
        self._step_loop(evaluator, self.start(evaluator, seed))

    @property
    def supports_steps(self) -> bool:
        """Whether the approach implements the step interface (it overrides ``ask``).

        If so, its runs can be snapshotted, resumed and extended.
        """
        return type(self).ask is not Approach.ask

    def run(self, evaluator: Evaluator, seed: int | None = None) -> None:
        """Run the approach on ``evaluator``: continue from its snapshot, or search anew.

        If ``evaluator.resumed_from`` holds a
        [Snapshot][SRToolkit.evaluation.model_store.Snapshot], the search state is restored with
        [load_search_state][SRToolkit.approaches.approach.Approach.load_search_state], then the
        global random states, and the step loop continues; neither ``start`` nor ``search`` is
        called. Otherwise it calls [search][SRToolkit.approaches.approach.Approach.search]. If the
        search returns while evaluation goes on, ``run`` stops it with the reason ``"returned"``,
        so the checkpoint records the run as finished.

        Args:
            evaluator: The evaluator, new or resumed.
            seed: The seed passed to ``search`` for a new run; ignored when continuing.

        Raises:
            ValueError: If the evaluator holds a snapshot but the approach lacks the step
                interface.

        See Also:
            - [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach]: run an
              approach over several seeds.
        """
        snapshot = evaluator.resumed_from
        if snapshot is None:
            self.search(evaluator, seed)
        else:
            if not self.supports_steps:
                raise ValueError(
                    f"[{type(self).__name__}] cannot continue from a snapshot: it lacks the step interface "
                    "(start/ask/tell)."
                )
            state = self.load_search_state(snapshot.state)
            _restore_rngs(snapshot.rngs)
            self._step_loop(evaluator, state)
        if not evaluator.should_stop:
            evaluator.stop("returned")

    def _step_loop(self, se: Evaluator, state: Any) -> None:
        # The loop of the step interface, used by search and run. Keep it in sync with the
        # pseudocode in the module docstring.
        snapshots = se.checkpoint is not None
        if snapshots:
            self.dump_search_state(state)  # fails early if the state cannot be saved
        stepped = False  # whether this session ran a step
        complete = True  # whether the last step got all its results
        while not se.should_stop:
            stepped = True
            if snapshots and se.snapshot_due:
                se.save_snapshot(self.dump_search_state(state))
            candidates = self.ask(se, state)
            if not candidates:
                break
            results: list[ModelResult | None] = []
            with se.step(len(candidates)):
                for item in candidates:
                    if se.should_stop:
                        break
                    results.append(_submit(se, item))
            self.tell(se, state, candidates[: len(results)], results)
            complete = len(results) == len(candidates)
        if snapshots and stepped and complete:
            se.save_snapshot(self.dump_search_state(state))

    def start(self, evaluator: Evaluator, seed: int | None = None) -> Any:
        """Seed the random generators and return a new search state (step interface).

        Called once per run before the first ``ask``, but not when a run resumes (see
        [run][SRToolkit.approaches.approach.Approach.run]). Create nothing to evaluate here;
        the first ``ask`` does that. Do not change the approach object: everything the run changes
        belongs in the returned state. Seed the global random generators the search uses, and put
        any generator of the approach's own in the state.

        Args:
            evaluator: The evaluator of the run.
            seed: The run's seed, or ``None`` for an unseeded run.

        Returns:
            The search state: any object ``ask`` and ``tell`` can change in place, or ``None`` if
            the search keeps nothing.

        Raises:
            NotImplementedError: Unless overridden; the message names the approach class and the
                method.
        """
        raise NotImplementedError(
            f"[{type(self).__name__}] implements ask but not start; start must seed the random "
            "generators and return the search state."
        )

    def ask(self, evaluator: Evaluator, state: Any) -> "list[Candidate | list[str] | Expression | None]":
        """Propose the next expressions to evaluate (step interface).

        The first call after ``start`` creates them from scratch (e.g. a random population); later
        calls build on what ``tell`` stored in ``state``. It may change ``state`` (e.g. remember
        what it proposed) but not the approach object, and may use the unbilled ``get_model``,
        ``stored_tokens`` and ``check_constraints`` of ``evaluator``, but not ``evaluate_expr``.
        To discard an expression without evaluating it, propose it with a ``skip`` reason (see
        [Skips][SRToolkit.approaches.approach]).

        Args:
            evaluator: The evaluator of the run.
            state: The search state from ``start`` or ``load_search_state``, as earlier ``ask`` and
                ``tell`` calls left it.

        Returns:
            The expressions, in the order they are to be evaluated: token lists,
            [Expression][SRToolkit.utils.expression.Expression]s (with specs), or
            [Candidate][SRToolkit.approaches.approach.Candidate]s to mark a skip or give values for
            the constants. ``None`` marks a proposal that is not an expression (e.g. a latent
            vector that does not decode): it is counted as the skip ``"not_expression"`` and
            ``tell`` gets ``None`` for it. An empty list ends the search, as if ``search`` had
            returned; to record why, call ``evaluator.stop(reason)`` first.

        Raises:
            NotImplementedError: Unless overridden; the message names the approach class and the
                method.

        See Also:
            - [tell][SRToolkit.approaches.approach.Approach.tell]: receives the results.
            - [Candidate][SRToolkit.approaches.approach.Candidate]: mark a skip or give values for
              the constants.
        """
        raise NotImplementedError(
            f"[{type(self).__name__}] does not implement ask(); override it to use the step interface."
        )

    def tell(
        self,
        evaluator: Evaluator,
        state: Any,
        candidates: "list[Candidate | list[str] | Expression | None]",
        results: "list[ModelResult | None]",
    ) -> None:
        """Update ``state`` from the results of a step's candidates (step interface).

        E.g. select the next population. It changes ``state`` in place but not the approach object
        and, like ``ask``, does not call ``evaluate_expr``. If evaluation stopped in the middle of
        a step, ``candidates`` holds only the first ones ``ask`` returned, those handled before
        it stopped. The default does nothing.

        Args:
            evaluator: The evaluator of the run.
            state: The search state passed to the step's ``ask``.
            candidates: The handled candidates, in order, as ``ask`` returned them, skips and
                ``None`` entries included.
            results: Their models, with the error, status, fitted constants, etc. A model's
                ``expr`` is a token list, in its [stored form][SRToolkit.evaluation.evaluator].
                ``None`` for a ``None`` entry and for a skip that was never evaluated.

        See Also:
            - [ask][SRToolkit.approaches.approach.Approach.ask]: proposes the candidates.
        """

    def dump_search_state(self, state: Any) -> bytes:
        """Serialise the search state for a snapshot (step interface).

        Called between steps when a snapshot is due and when the loop ends after a complete step
        (not after a cut step or an exception). It is also called once
        before the first step, with the result discarded, so a state that cannot be saved fails
        before any budget is spent. It must not change ``state``. The default pickles it; override
        it if the state does not pickle or to leave out what ``load_search_state`` can rebuild. The
        state must include the approach's own random generators and anything the search fine-tunes
        (e.g. model weights); the global random states and the adapted approach object are saved
        and restored by the framework.

        Args:
            state: The search state.

        Returns:
            The serialised state.

        See Also:
            - [load_search_state][SRToolkit.approaches.approach.Approach.load_search_state]: the
              inverse.
        """
        return pickle.dumps(state)

    def load_search_state(self, data: bytes) -> Any:
        """Rebuild a search state from the output of ``dump_search_state`` (step interface).

        Called in place of ``start`` when a run resumes, after adaptation and before the global
        random states are restored. The returned state must continue the search exactly as the
        dumped one would have. The default unpickles it.

        Args:
            data: The serialised state.

        Returns:
            The search state.

        See Also:
            - [dump_search_state][SRToolkit.approaches.approach.Approach.dump_search_state]: the
              inverse.
        """
        return pickle.loads(data)

    def save_adapted_state(self, path: str) -> None:
        """Save the state that ``adapt`` set up to ``path``.

        Needed when [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load] gets a state
        path. Any format works (e.g. ``torch.save``, ``numpy.save``, JSON, pickle), but write to
        exactly ``path`` and do not let the format add an extension (as ``np.save`` and
        ``torch.save`` can): the state is restored only if a file exists at ``path``.

        Args:
            path: File path to save the adapted state to.

        Raises:
            NotImplementedError: Unless overridden; the message names the approach class and the
                method.

        See Also:
            - [load_adapted_state][SRToolkit.approaches.approach.Approach.load_adapted_state]: the
              inverse.
            - [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load]: when it is called.
        """
        raise NotImplementedError(
            f"[{type(self).__name__}] does not implement save_adapted_state(); override it to save the adapted state."
        )

    def load_adapted_state(self, path: str) -> None:
        """Restore the state that ``save_adapted_state`` wrote to ``path``.

        Needed when [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load] gets a state
        path.

        Args:
            path: File path previously passed to ``save_adapted_state``.

        Raises:
            NotImplementedError: Unless overridden; the message names the approach class and the
                method.

        See Also:
            - [save_adapted_state][SRToolkit.approaches.approach.Approach.save_adapted_state]: the
              inverse.
            - [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load]: when it is called.
        """
        raise NotImplementedError(
            f"[{type(self).__name__}] does not implement load_adapted_state(); override it to load the adapted state."
        )

    @classmethod
    def from_dict(cls, d: dict) -> Self:
        """Rebuild an approach from its [to_dict][SRToolkit.approaches.approach.Approach.to_dict] form.

        Call it as ``Approach.from_dict(d)``: it decodes the values, imports the class named by
        ``approach_class`` (from an installed ``.srtk`` bundle if needed) and calls its constructor
        with the saved values. Keys the constructor doesn't take are ignored and missing ones take
        its defaults, so configs saved by older versions still load.

        Calling it on a subclass is for overrides (see
        [Hyperparameters and saving][SRToolkit.approaches.approach] in the module docs): it
        expects already decoded values and builds that subclass, ignoring ``approach_class``.

        Args:
            d: The dict, with an ``approach_class`` key.

        Returns:
            The approach.

        Raises:
            KeyError: If ``d`` has no ``approach_class``.
            ImportError: If ``approach_class`` cannot be imported (e.g. its ``.srtk`` bundle is not
                installed).
            TypeError: If ``approach_class`` is not an Approach subclass, or ``d`` lacks a
                required constructor argument.

        See Also:
            - [to_dict][SRToolkit.approaches.approach.Approach.to_dict]: the dict it reads.

        Examples:
            >>> from SRToolkit.approaches import ProGED
            >>> approach = Approach.from_dict(ProGED(name="mine").to_dict())
            >>> type(approach).__name__, approach.name
            ('ProGED', 'mine')
        """
        if cls is Approach:
            d = from_json_safe(_auto_bind(d))
            # cls is Approach here, so the class it dispatches to is a Self.
            return cast(Self, _import_class(d["approach_class"], "approach", Approach).from_dict(d))
        params = _init_params(cls)
        approach = cls(**{k: v for k, v in d.items() if k in params})
        if "name" in d:
            approach.name = d["name"]
        return approach


class SinglePassApproach(Approach):
    """Base class of approaches that compute their expressions from the data in one pass.

    Subclass it and implement [propose][SRToolkit.approaches.approach.SinglePassApproach.propose];
    see [Single-pass approaches][SRToolkit.approaches.approach]. The rest is as for
    [Approach][SRToolkit.approaches.approach.Approach]: hyperparameters, saving and adaptation.

    Args:
        name: Name of the approach.

    Examples:
        >>> class Line(SinglePassApproach):
        ...     def propose(self, X, y, seed=None):
        ...         slope, intercept = np.polyfit(X[:, 0], y, 1)
        ...         return [Candidate(["C", "*", "X_0", "+", "C"], values=[slope, intercept], fixed=True)]
        >>> X = np.array([[0.0], [1.0], [2.0]])
        >>> evaluator = Evaluator(X, 3 * X[:, 0] + 1)
        >>> Line("line").run(evaluator)
        >>> result = evaluator.get_results("line")[0]
        >>> result.success, result.evaluation_calls, result.single_pass
        (True, 1, True)
    """

    @abstractmethod
    def propose(
        self, X: np.ndarray, y: np.ndarray, seed: int | None = None
    ) -> "list[Candidate | list[str] | Expression | None]":
        """Return the expressions found for the data, the most promising first.

        Called once per run, with copies of the data. Do not change the approach object; what
        depends on the task is set up in [adapt][SRToolkit.approaches.approach.Approach.adapt].

        Args:
            X: Inputs of shape ``(n_samples, n_variables)``, columns in the symbol library's variable
                order.
            y: Targets of shape ``(n_samples,)``.
            seed: The run's seed, or ``None`` for an unseeded run.

        Returns:
            A list, even for a single expression, of token lists in the task's symbols,
            [Expression][SRToolkit.utils.expression.Expression]s, or
            [Candidate][SRToolkit.approaches.approach.Candidate]s to give values for the constants.
            ``None`` marks an output that is not an expression, as in
            [ask][SRToolkit.approaches.approach.Approach.ask].
        """

    def search(self, evaluator: Evaluator, seed: int | None = None) -> None:
        """Call ``propose`` and submit its expressions in order until evaluation stops.

        Marks the run as single-pass. The stop reason is ``"finished"`` unless something else, e.g.
        the budget or the success threshold, stopped evaluation first. Does nothing if evaluation has
        already stopped.

        Args:
            evaluator: Evaluator used to score the expressions.
            seed: Passed to ``propose``.

        Raises:
            ValueError: If the evaluator has no targets ``y`` (e.g. a ranking by BED with only a
                ground truth), or a candidate has a wrong number of ``values``.
        """
        if evaluator.should_stop:
            return
        evaluator._mark_single_pass()
        y = evaluator.y
        if y is None:
            raise ValueError(
                f"[{type(self).__name__}] A single-pass approach needs the targets y, but the task has none. "
                "Give the dataset y."
            )
        candidates = self.propose(evaluator.X.copy(), y.copy(), seed)
        if evaluator.should_stop:  # interrupted during propose; the loop does not see it if the list is empty
            return
        for item in candidates:
            if evaluator.should_stop:
                break
            _submit(evaluator, item)
        evaluator.stop("finished")
