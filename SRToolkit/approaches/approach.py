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

## Two ways to implement the search

An approach implements either [search][SRToolkit.approaches.approach.Approach.search], its own
loop that calls ``evaluate_expr`` until ``should_stop``, or the **step interface**, in which the
framework runs the loop:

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
its own. Its runs write checkpoints like any other, so their results survive a crash, but a
stopped run starts again from the beginning.

The step interface takes more work, since the search state is passed between calls. In return,
a stopped or crashed run continues from its last snapshot and finds the same models as a run
that was never stopped (see [Checkpoints][SRToolkit.evaluation.evaluator]), provided ``ask``
and ``tell`` depend only on the state, the adapted approach object and the global random states
(Python, NumPy, PyTorch), which the framework saves. A random generator of the approach's own
(e.g. a ``numpy.random.Generator``) therefore belongs in the state, not on the object.

Worked examples of both: ``examples/custom_approach_random_search.py`` (``search``) and
``examples/custom_approach_step_interface.py`` (the step interface, with an extended run) in the
repository.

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
    with se.step():
        results = []
        for candidate in candidates:
            if se.should_stop:
                break
            if candidate is None:  # not an expression: neither looked up nor evaluated
                results.append(None)
                se.count_skip("not_expression")
                continue
            if not isinstance(candidate, Candidate):  # a token list or an Expression
                candidate = Candidate(candidate)
            if candidate.skip is None:
                results.append(se.evaluate_expr(candidate.expr))
            else:  # a skip: looked up without spending budget (None if never evaluated) and counted
                results.append(se.get_model(candidate.expr))
                se.count_skip(candidate.skip)
    approach.tell(se, state, candidates[: len(results)], results)
    complete = len(results) == len(candidates)
if snapshots and stepped and complete:  # when the loop ends normally, unless its last step was cut
    se.save_snapshot(approach.dump_search_state(state))
```

Snapshots fall between steps, where nothing is half done. None is taken after an exception; after
a step that a stop cut short (its ``tell`` saw only part of its results), so that an
[extended run][SRToolkit.dataset.dataset.Dataset.extend_run] redoes that step in full; or at
the end of a session in which ``should_stop`` was already true (e.g. a finished run resumed),
which keeps the snapshot it has.
[run][SRToolkit.approaches.approach.Approach.run] continues this loop from the evaluator's
snapshot when resuming, with ``state = approach.load_search_state(snapshot.state)`` (followed by
restoring the global random states) in place of ``start``, and calls ``search`` otherwise.

## Skips

A skip is an expression the approach discards without evaluating it. Skips are counted by reason
(see [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip]), and the run stops
after the setting ``evaluator.max_consecutive_skips`` of them in a row (an ``evaluate_expr`` call
resets the count).

A step approach reports a skip through its proposals, and the loop above counts them in order:

- a candidate with a ``skip`` reason, e.g. ``Candidate(expr, skip="rejected")`` (see
  [Candidate][SRToolkit.approaches.approach.Candidate]): it is looked up instead of evaluated,
  so ``tell`` still gets its model if it was evaluated before;
- ``None`` for something that is not an expression, counted as ``"not_expression"``.

Calling ``count_skip`` from ``ask`` instead counts the skip before the step's candidates run, so it
can stop the run before any of them is evaluated. Prefer proposing the expression as a skip.
"""

import inspect
import pickle
from abc import ABC
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

from SRToolkit.bundle._relocate import _auto_bind, _import_class
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.model_store import _restore_rngs
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_constraints import ExpressionConstraint
from SRToolkit.utils.serialization import from_json_safe, to_json_safe

if TYPE_CHECKING:
    # Imported for annotations only: SRToolkit.dataset imports this module.
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
    from SRToolkit.utils.types import ModelResult


def check_dependencies(packages: list[str]) -> None:
    """Verify that optional heavy dependencies are installed, raising a descriptive error if not.

    Args:
        packages: Names of packages to check. Recognised values: ``"pytorch"``, ``"pymoo"``.

    Raises:
        ImportError: If any requested package cannot be imported.
    """
    if "pytorch" in packages:
        try:
            import torch  # noqa: F401
        except ImportError:
            raise ImportError(
                "This approach requires PyTorch. Install dependencies either manually or with "
                "the command: pip install 'symbolic-regression-toolkit[approaches]'"
            )
    if "pymoo" in packages:
        try:
            import pymoo  # noqa: F401
        except ImportError:
            raise ImportError(
                "This approach requires pymoo. Install dependencies either manually or with "
                "the command: pip install 'symbolic-regression-toolkit[approaches]'"
            )


_A = TypeVar("_A", bound="Approach")


def _init_params(cls: type) -> list[str]:
    """Return the named (positional-or-keyword and keyword-only) parameters of ``cls.__init__``."""
    kinds = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return [p.name for p in inspect.signature(cls).parameters.values() if p.kind in kinds]


@dataclass(frozen=True)
class Candidate:
    """An expression an approach proposes from ``ask``, and how the step loop handles it.

    See [ask][SRToolkit.approaches.approach.Approach.ask] and the
    [step loop][SRToolkit.approaches.approach].

    Attributes:
        expr: The expression, as a token list or an
            [Expression][SRToolkit.utils.expression.Expression] carrying the specs of its labelled
            constants.
        skip: ``None`` (default) to evaluate it. A reason (e.g. ``"evaluated"`` or ``"rejected"``)
            marks it as a skip: it is not evaluated but looked up in its stored form with its specs
            (see [get_model][SRToolkit.evaluation.evaluator.Evaluator.get_model]), spending
            no budget, and counted with
            [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip]; ``tell`` gets
            its stored model, or ``None`` if it was never evaluated.

    Raises:
        ValueError: If ``skip`` is neither ``None`` nor a non-empty ``str``.
    """

    expr: "list[str] | Expression"
    skip: str | None = None

    def __post_init__(self) -> None:
        """Validate ``skip``."""
        if self.skip is not None and (not isinstance(self.skip, str) or not self.skip):
            raise ValueError(f"[Candidate] skip must be None or a non-empty str, got {self.skip!r}.")


class Approach(ABC):
    def __init__(self, name: str) -> None:
        """Abstract base class for all symbolic regression approaches.

        Subclasses implement either [search][SRToolkit.approaches.approach.Approach.search]
        or the step interface (see the [module docs][SRToolkit.approaches.approach]), and
        optionally override
        [adapt][SRToolkit.approaches.approach.Approach.adapt],
        [save_adapted_state][SRToolkit.approaches.approach.Approach.save_adapted_state], and
        [load_adapted_state][SRToolkit.approaches.approach.Approach.load_adapted_state]
        according to their [adaptation_scope][SRToolkit.approaches.approach.Approach.adaptation_scope].

        The hyperparameters are the subclass's constructor parameters, each stored unchanged on an
        attribute of the same name (see [Hyperparameters and saving][SRToolkit.approaches.approach]
        in the module docs).

        Args:
            name: Name of the approach. It names the approach in results and progress tables and
                its result folders in an [ExperimentGrid][SRToolkit.experiments.ExperimentGrid],
                so the approaches of one grid need different names.

        Attributes:
            name: Name of the approach.
        """
        self.name = name

    def to_dict(self) -> dict:
        """Save the approach's hyperparameters to a JSON-safe dict.

        Reads ``self.<param>`` for every named parameter of the subclass's constructor; an object
        with a ``to_dict`` method (e.g. a [Grammar][SRToolkit.utils.grammar.Grammar], not a class)
        is saved as its ``to_dict()``. See [Hyperparameters and saving][SRToolkit.approaches.approach] in the
        module docs, also for overriding it.

        Returns:
            A dict accepted by ``json.dumps``, with the keys ``name``, ``approach_class`` (the
            class's import path, ``"<module>.<qualname>"``) and one per named constructor
            parameter. Values are encoded as in [serialization][SRToolkit.utils.serialization].

        Raises:
            AttributeError: If a constructor parameter has no attribute of the same name.
            TypeError: If a value cannot be saved (see
                [serialization][SRToolkit.utils.serialization]); the message names it.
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
        return to_json_safe(d, cls.__name__)

    @property
    def adaptation_scope(self) -> str:
        """When the framework calls [adapt][SRToolkit.approaches.approach.Approach.adapt].

        - ``"never"`` (default): never.
        - ``"experiment"``: before every ``search``.
        - ``"once"``: before the first experiment of each
          [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach] call or grid
          job, through [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load] with
          the state path (``adaptation_path`` or ``adapted_states``), if any.

        A loaded state is not checked against the dataset: an existing file is used as is. To adapt
        again after the dataset changed, delete the file or call
        [adapt_one][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_one] with ``force=True``.

        Returns:
            ``"never"``, ``"once"`` or ``"experiment"``.
        """
        return "never"

    @property
    def save_adapted_model(self) -> bool:
        """Whether the adapted state should be saved after each adaptation.

        The framework does not read it; an approach may use it in its own code.

        Returns:
            ``False`` by default.
        """
        return False

    def adapt(
        self,
        X: np.ndarray,
        background_knowledge: "BackgroundKnowledge",
        required_constraints: Sequence[ExpressionConstraint],
    ) -> None:
        """Adapt the approach to a task before searching, without seeing the targets.

        The framework calls it before ``search()``, as
        [adaptation_scope][SRToolkit.approaches.approach.Approach.adaptation_scope] says. Use
        what you need and ignore the rest. It must not fit or evaluate expressions on data (e.g.
        through an evaluator kept from an earlier run); calling ``pre_check`` of a constraint is
        allowed, since it only looks at the expression.

        The default does nothing. Override it when ``adaptation_scope`` is ``"once"`` or
        ``"experiment"``. With ``"experiment"``, a resumed run adapts again, so ``adapt`` should
        give the same result for the same inputs (e.g. seed its own random generators) for a
        resumed run to equal an uninterrupted one.

        Args:
            X: Inputs of shape ``(n_samples, n_variables)``, columns in the symbol library's
                variable order.
            background_knowledge: What the task tells the approach besides the data (see
                [BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge]).
            required_constraints: The constraints the evaluator will enforce.
        """
        pass

    def search(self, evaluator: Evaluator, seed: int | None = None) -> None:
        """Run the search of one experiment.

        The default runs the step interface: ``start``, then the step loop shown in the
        [module docs][SRToolkit.approaches.approach]. Approaches without the step interface
        override it, keeping the search state in local variables (see the lifecycle in the module
        docs). Score expressions with ``evaluate_expr``; the framework collects the results.
        ``evaluate_expr`` returns the expression's
        [ModelResult][SRToolkit.utils.types.ModelResult], with its error, fitted ``parameters``
        and ``status``.

        Search while ``evaluator.should_stop`` is ``False``; it turns ``True`` when the success
        threshold or the budget is reached, a callback stops the run, or the run is interrupted
        (Ctrl-C or SIGTERM). To end the search early (e.g. the search space is exhausted), call
        [evaluator.stop][SRToolkit.evaluation.evaluator.Evaluator.stop] with a reason, so
        the results explain why; returning without it is recorded as ``"returned"``.

        The symbol library is available in ``evaluator.symbol_library``. ``evaluator.describe()``
        gives the task as text (e.g. for an LLM prompt) and ``evaluator.background_knowledge`` as
        objects. Do not read ``evaluator.ground_truth``: it is the answer. Report expressions
        discarded without evaluation as skips (see [Skips][SRToolkit.approaches.approach]).

        Args:
            evaluator: Evaluator used to score expressions. All results are
                stored inside this object.
            seed: Optional random seed for reproducible expression generation.

        Raises:
            NotImplementedError: If the approach implements neither ``search`` nor ``ask``, or
                implements ``ask`` without ``start``.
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
        [load_search_state][SRToolkit.approaches.approach.Approach.load_search_state], then
        the global random states, and the step loop continues; neither ``start`` nor ``search`` is
        called, and errors of ``load_search_state`` propagate. Otherwise it calls [search][SRToolkit.approaches.approach.Approach.search]. If the
        search returns while evaluation goes on, ``run`` stops it with the reason ``"returned"``,
        so the checkpoint records the run as finished.
        [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach] and
        [ExperimentJob.run][SRToolkit.experiments.experiment_grid.ExperimentJob.run] call it.

        Args:
            evaluator: The evaluator, new or resumed.
            seed: The seed passed to ``search`` for a new run; ignored when continuing.

        Raises:
            ValueError: If the evaluator holds a snapshot but the approach lacks the step
                interface.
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
        # The loop of the step interface (shown in the module docstring), used by search and run.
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
            with se.step():
                for item in candidates:
                    if se.should_stop:
                        break
                    if item is None:
                        results.append(None)
                        se.count_skip("not_expression")
                        continue
                    c = item if isinstance(item, Candidate) else Candidate(item)
                    if c.skip is None:
                        results.append(se.evaluate_expr(c.expr))
                    else:
                        results.append(se.get_model(c.expr))
                        se.count_skip(c.skip)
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
            The search state, passed as the same object to every ``ask``, ``tell`` and
            ``dump_search_state`` call of the session: any object they can change in place, or ``None`` if the search keeps nothing.

        Raises:
            NotImplementedError: Unless overridden.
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
        An empty list ends the search, as if ``search`` had returned; to record why, call
        ``evaluator.stop(reason)`` first. To discard an
        expression without evaluating it, propose it with a ``skip`` reason (see
        [Skips][SRToolkit.approaches.approach]).

        Args:
            evaluator: The evaluator of the run.
            state: The search state from ``start`` or ``load_search_state``, the same object for
                the whole session, as earlier ``ask`` and ``tell`` calls left it.

        Returns:
            The expressions, in the order they are to be evaluated: token lists or
            [Expression][SRToolkit.utils.expression.Expression]s (with specs), or
            [Candidate][SRToolkit.approaches.approach.Candidate]s to mark a skip. If the approach
            also passes an expression to ``get_model``, ``stored_tokens`` or
            ``check_constraints``, pass the same ``Expression`` object here, so it is parsed once.
            ``None`` marks a proposal that is not an expression (e.g. a latent vector that does not
            decode): it is neither looked up nor evaluated, is counted as the skip
            ``"not_expression"``, and ``tell`` gets ``None`` for it. An empty list ends the search.

        Raises:
            NotImplementedError: Unless overridden.
        """
        raise NotImplementedError

    def tell(
        self,
        evaluator: Evaluator,
        state: Any,
        candidates: "list[Candidate | list[str] | Expression | None]",
        results: "list[ModelResult | None]",
    ) -> None:
        """Update ``state`` from the results of a step's candidates (step interface).

        E.g. select the next population. It changes ``state`` in place but not the approach object
        and, like ``ask``, does not call ``evaluate_expr``.

        If evaluation stopped in the middle of a step, ``candidates`` holds only those evaluated
        before it stopped, the first ones that ``ask`` returned; both lists may be empty. The
        default does nothing.

        Args:
            evaluator: The evaluator of the run.
            state: The search state passed to the step's ``ask``.
            candidates: The evaluated candidates, in order, as ``ask`` returned them.
            results: Their models, with the error, status, fitted constants, etc. A model's
                ``expr`` is a token list, in its [stored form][SRToolkit.evaluation.evaluator].
                ``None`` for a ``None`` entry and for a skip that was never evaluated.
        """
        pass

    def dump_search_state(self, state: Any) -> bytes:
        """Serialise the search state for a snapshot (step interface).

        Called between steps when a snapshot is due, when the loop ends, and, with a checkpoint,
        once before the first step of every session (new or resumed) with the result discarded, so a state that cannot be saved fails
        before any budget is spent. It must not change ``state``: the run continues with it. The
        default pickles it and raises whatever ``pickle`` raises if the state does not pickle;
        override it then, or to leave out what ``load_search_state`` can rebuild. The state must
        include the approach's own random generators and anything the search fine-tunes (e.g.
        model weights). The global random states (Python, NumPy, PyTorch) are saved by the
        framework; what adaptation set up lives in the approach object and is restored before
        ``load_search_state``.

        Args:
            state: The search state.

        Returns:
            The serialised state.
        """
        return pickle.dumps(state)

    def load_search_state(self, data: bytes) -> Any:
        """Rebuild a search state from the output of ``dump_search_state`` (step interface).

        Called in place of ``start`` when a run resumes, after adaptation and before the global
        random states are restored. The returned state must continue the search exactly as the
        dumped one would have (see
        [dump_search_state][SRToolkit.approaches.approach.Approach.dump_search_state]). The
        default unpickles it.

        Args:
            data: The serialised state.

        Returns:
            The search state.
        """
        return pickle.loads(data)

    def save_adapted_state(self, path: str) -> None:
        """Save the adapted model/approach state to ``path``.

        The approach is free to choose any serialization format (e.g. ``torch.save``,
        ``numpy.save``, JSON, pickle), but must write to exactly ``path``: the framework restores
        a state only when a file exists at ``path``.

        Needed whenever [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load] gets a
        state path.

        The default raises ``NotImplementedError``. Override when needed.

        Args:
            path: File path to save the adapted state to.
        """
        raise NotImplementedError

    def load_adapted_state(self, path: str) -> None:
        """Restore the previously saved adapted state from ``path``.

        Needed whenever [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load] gets a
        state path.

        The default raises ``NotImplementedError``. Override when needed.

        Args:
            path: File path previously passed to ``save_adapted_state()``.
        """
        raise NotImplementedError

    @classmethod
    def from_dict(cls: type[_A], d: dict) -> _A:
        """Rebuild an approach from its [to_dict][SRToolkit.approaches.approach.Approach.to_dict] form.

        Called on [Approach][SRToolkit.approaches.approach.Approach], it binds ``d`` to any
        installed ``.srtk`` bundle, decodes its values and calls ``from_dict`` of the class named
        by ``approach_class``. Called on a subclass, it takes decoded values, ignores
        ``approach_class`` and calls the constructor with the keys of ``d`` that are its
        parameters: missing keys take the constructor defaults and other keys are ignored, so
        configs saved by older versions still load. The saved ``name`` is kept even if the
        constructor takes none. See
        [Hyperparameters and saving][SRToolkit.approaches.approach] in the module docs, also for
        overriding it.

        Args:
            d: The dict; on [Approach][SRToolkit.approaches.approach.Approach] it needs an
                ``approach_class`` key. Extra keys are allowed.

        Returns:
            The approach.

        Raises:
            KeyError: Only when called on [Approach][SRToolkit.approaches.approach.Approach]: if
                ``d`` has no ``approach_class``.
            ImportError: Only when called on [Approach][SRToolkit.approaches.approach.Approach]:
                if ``approach_class`` cannot be imported (e.g. its ``.srtk`` bundle is not
                installed, or ``d`` has no ``_bundle`` key and was never bound).
            TypeError: If ``approach_class`` is not a subclass of Approach or is Approach itself,
                or if ``d`` lacks a required constructor argument.

        Examples:
            >>> from SRToolkit.approaches import ProGED
            >>> approach = Approach.from_dict(ProGED(skip_rejected=False).to_dict())
            >>> type(approach).__name__, approach.skip_rejected
            ('ProGED', False)
        """
        if cls is Approach:
            d = from_json_safe(_auto_bind(d))
            # cls is Approach here, so the class it dispatches to is an _A.
            return cast(_A, _import_class(d["approach_class"], "approach", Approach).from_dict(d))
        params = _init_params(cls)
        approach = cls(**{k: v for k, v in d.items() if k in params})
        if "name" in d:
            approach.name = d["name"]
        return approach
