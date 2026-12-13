"""Callbacks that watch or stop an SR run without changing the approach.

Pass callbacks to [Dataset.evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach]
(or [extend_run][SRToolkit.dataset.dataset.Dataset.extend_run]), e.g. a progress bar and a time limit:

```python
dataset.evaluate_approach(approach, callbacks=[ProgressBarCallback(), TimeLimitCallback(timedelta(hours=1))])
```

## Events

In each experiment a callback receives, in order:

- ``on_experiment_start`` with an [ExperimentEvent][SRToolkit.evaluation.callbacks.ExperimentEvent];
- for each counted ``evaluate_expr`` call (one made before evaluation stops), ``on_expr_evaluated`` with an
  [ExprEvaluated][SRToolkit.evaluation.callbacks.ExprEvaluated], then ``on_best_expression`` with a
  [BestExpressionFound][SRToolkit.evaluation.callbacks.BestExpressionFound] if its error is a new best;
- ``on_skip`` with an [ExprSkipped][SRToolkit.evaluation.callbacks.ExprSkipped] for each
  ``count_skip`` call, also after evaluation has stopped;
- ``on_experiment_end`` with the experiment's [EvalResult][SRToolkit.utils.types.EvalResult], once the
  run has ended (also when stopped or interrupted), but not if the approach raises.

The start and end events come from ``Dataset``. With a bare evaluator
([Evaluator.register_callbacks][SRToolkit.evaluation.evaluator.Evaluator.register_callbacks]), call
``on_experiment_start(ExperimentEvent(...))`` yourself, on the callback or a
[CallbackDispatcher][SRToolkit.evaluation.callbacks.CallbackDispatcher], before evaluating; otherwise
[TimeLimitCallback][SRToolkit.evaluation.callbacks.TimeLimitCallback] never starts its timer,
[ProgressBarCallback][SRToolkit.evaluation.callbacks.ProgressBarCallback] shows no bar and the
placeholders of [LoggingCallback][SRToolkit.evaluation.callbacks.LoggingCallback] stay unresolved.

## Stopping

``on_expr_evaluated``, ``on_best_expression`` and ``on_skip`` stop the run by returning a reason (a
``str``), or ``False`` for the reason ``"callback:<ClassName>"``; ``True`` or ``None`` continue. The
evaluator checks its own limits first and keeps the first reason (see
[Stopping][SRToolkit.evaluation.evaluator]).

## Configuration and state

``to_dict``/``from_dict`` serialise a callback's configuration, which is saved with the results and in
bundles. ``get_state``/``set_state`` carry its runtime state (e.g. the time used) through checkpoints,
so a resumed run continues where it stopped (see [Checkpoints][SRToolkit.evaluation.evaluator]).
"""

import math
import numbers
import os
import time
import warnings
from abc import ABC
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from tqdm import tqdm

from SRToolkit.bundle._relocate import _auto_bind, _import_class
from SRToolkit.utils import EvalResult


@dataclass
class ExprEvaluated:
    """Event for each counted [evaluate_expr][SRToolkit.evaluation.evaluator.Evaluator.evaluate_expr] call.

    Attributes:
        expression: The evaluated expression as a string.
        error: The ranking's error (lower is better); ``inf`` when ``status`` is not ``"ok"``.
        evaluation_number: Number of counted ``evaluate_expr`` calls so far, cache hits included.
        experiment_id: ``"<dataset>_<approach>_<seed>"`` for a run started by
            [Dataset][SRToolkit.dataset.dataset.Dataset] or
            [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]; empty for an
            evaluator used directly.
        is_new_best: ``True`` if the error is lower than all earlier ones; never for an ``inf`` error.
        status: How the evaluation ended; see [Status][SRToolkit.utils.types.Status].
    """

    expression: str
    error: float
    evaluation_number: int
    experiment_id: str
    is_new_best: bool
    status: str = "ok"


@dataclass
class ExprSkipped:
    """Event for each skip counted by [count_skip][SRToolkit.evaluation.evaluator.Evaluator.count_skip].

    Attributes:
        reason: The reason passed to ``count_skip``, e.g. ``"rejected"``.
        skips_in_a_row: Skips in a row, this one included.
        evaluation_number: Number of counted ``evaluate_expr`` calls so far, cache hits included.
        experiment_id: ``"<dataset>_<approach>_<seed>"`` for a run started by
            [Dataset][SRToolkit.dataset.dataset.Dataset] or
            [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]; empty for an
            evaluator used directly.
    """

    reason: str
    skips_in_a_row: int
    evaluation_number: int
    experiment_id: str


@dataclass
class BestExpressionFound:
    """Event for a new best expression.

    Attributes:
        experiment_id: ``"<dataset>_<approach>_<seed>"`` for a run started by
            [Dataset][SRToolkit.dataset.dataset.Dataset] or
            [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]; empty for an
            evaluator used directly.
        expression: The new best expression as a string.
        error: Its error.
        evaluation_number: Number of counted ``evaluate_expr`` calls so far, this one included.
    """

    experiment_id: str
    expression: str
    error: float
    evaluation_number: int


@dataclass
class ExperimentEvent:
    """Context of an experiment, given at its start and end.

    Attributes:
        dataset_name: Name of the dataset.
        approach_name: Name of the SR approach.
        max_evaluations: Evaluation budget; negative means no limit.
        success_threshold: The threshold the run stops at: the dataset's, or the ranking's default if
            the dataset sets none.
        seed: Random seed of the experiment, or ``None`` if not set.
    """

    dataset_name: str
    approach_name: str
    max_evaluations: int
    success_threshold: float | None
    seed: int | None


class Callback(ABC):
    """Base class for SR evaluation callbacks.

    Override only the hooks you need; the defaults do nothing. To stop the run, return a reason (a
    ``str``) from [on_expr_evaluated][SRToolkit.evaluation.callbacks.Callback.on_expr_evaluated],
    [on_best_expression][SRToolkit.evaluation.callbacks.Callback.on_best_expression] or
    [on_skip][SRToolkit.evaluation.callbacks.Callback.on_skip], or ``False`` for the reason
    ``"callback:<ClassName>"``; return ``True`` or ``None`` to continue. A callback with constructor
    parameters overrides [to_dict][SRToolkit.evaluation.callbacks.Callback.to_dict] and
    [from_dict][SRToolkit.evaluation.callbacks.Callback.from_dict].

    See Also:
        - [CallbackDispatcher][SRToolkit.evaluation.callbacks.CallbackDispatcher]: run several
          callbacks together.
        - [Evaluator.register_callbacks][SRToolkit.evaluation.evaluator.Evaluator.register_callbacks]:
          attach callbacks to an evaluator.

    Examples:
        >>> class PrintBestCallback(Callback):
        ...     def on_best_expression(self, event):
        ...         print(f"New best: {event.expression} (error={event.error:.4g})")
        >>> cb = PrintBestCallback()
        >>> cb.on_best_expression(BestExpressionFound("", "X_0+C", 0.01, 5))
        New best: X_0+C (error=0.01)
    """

    def on_expr_evaluated(self, event: ExprEvaluated) -> bool | str | None:
        """Called after each counted expression evaluation.

        Args:
            event: Data about the evaluated expression.

        Returns:
            A reason, or ``False``, to stop the search; ``True`` or ``None`` to continue.
        """
        return None

    def on_best_expression(self, event: BestExpressionFound) -> bool | str | None:
        """Called when a new best expression is found.

        Args:
            event: Data about the new best expression.

        Returns:
            A reason, or ``False``, to stop the search; ``True`` or ``None`` to continue.
        """
        return None

    def on_skip(self, event: ExprSkipped) -> bool | str | None:
        """Called after each counted skip, also after evaluation has stopped.

        Args:
            event: Data about the skip.

        Returns:
            A reason, or ``False``, to stop the search; ``True`` or ``None`` to continue.
        """
        return None

    def on_experiment_start(self, event: ExperimentEvent) -> None:
        """Called before an experiment starts.

        Args:
            event: Data about the experiment that is about to begin.
        """
        pass

    def on_experiment_end(self, event: ExperimentEvent, results: EvalResult) -> None:
        """Called after an experiment ends, also when stopped or interrupted, but not if the approach raises.

        Args:
            event: Data about the experiment that just ended.
            results: Final [EvalResult][SRToolkit.utils.types.EvalResult] for this experiment.
        """
        pass

    def get_state(self) -> dict:
        """Return the runtime state to save in a checkpoint.

        In a resumed run it is passed to [set_state][SRToolkit.evaluation.callbacks.Callback.set_state].
        Configuration belongs in [to_dict][SRToolkit.evaluation.callbacks.Callback.to_dict], not here.

        Returns:
            A JSON-serialisable dict; ``{}`` by default.
        """
        return {}

    def set_state(self, state: dict) -> None:
        """Restore the runtime state saved by [get_state][SRToolkit.evaluation.callbacks.Callback.get_state].

        Called in a resumed run after ``on_experiment_start`` and before the first event. The default
        does nothing.

        Args:
            state: The saved state.
        """
        pass

    def to_dict(self) -> dict:
        """Serialise this callback's configuration to a JSON-safe dict.

        The default stores only the import path of the class. Override to include the constructor parameters, so
        that [from_dict][SRToolkit.evaluation.callbacks.Callback.from_dict] rebuilds an equivalent callback.

        Returns:
            A dict with at least a ``"callback_class"`` key.
        """
        return {"callback_class": f"{self.__class__.__module__}.{self.__class__.__qualname__}"}

    @classmethod
    def from_dict(cls, d: dict) -> "Callback":
        """Build a callback from a [to_dict][SRToolkit.evaluation.callbacks.Callback.to_dict] config.

        The default calls ``cls()``. Override if the constructor takes parameters.

        Args:
            d: Config produced by ``to_dict``.

        Returns:
            A new instance of this class.
        """
        return cls()

    @classmethod
    def from_config_dict(cls, config: dict) -> "Callback":
        """Build the callback named by a config's ``callback_class``.

        Use it to rebuild a callback whose class is not known in advance (e.g. from saved results).

        Args:
            config: Config produced by [to_dict][SRToolkit.evaluation.callbacks.Callback.to_dict].

        Returns:
            A new instance of the class named by ``callback_class``.

        Raises:
            ImportError: If ``callback_class`` cannot be imported, e.g. its ``.srtk`` bundle is not
                installed.
            TypeError: If ``callback_class`` is not a ``Callback`` subclass.
        """
        config = _auto_bind(config)
        target_cls = _import_class(config["callback_class"], "callback", Callback)
        return target_cls.from_dict(config)


def _stop_reason(callback: Callback, signal: bool | str | None) -> str | None:
    # A callback's return value as a stop reason: its text, its class for False or "", else None.
    if isinstance(signal, str) or (isinstance(signal, (bool, np.bool_)) and not signal):
        return signal or f"callback:{type(callback).__name__}"
    return None


class CallbackDispatcher:
    """Send each event to several callbacks, in order.

    Every callback receives every event; the event methods return the first stop reason.

    Args:
        callbacks: The callbacks to dispatch to. Defaults to none.

    Examples:
        >>> dispatcher = CallbackDispatcher([ProgressBarCallback(), EarlyStoppingCallback(threshold=1e-6)])
        >>> dispatcher.on_best_expression(BestExpressionFound("", "X_0", 1e-7, 42))
        'early_stopping:success_threshold'
    """

    def __init__(self, callbacks: list[Callback] | None = None):
        if callbacks is None:
            self._callbacks: list[Callback] = []
        else:
            self._callbacks = list(callbacks)

    def get_callbacks(self) -> list[Callback]:
        """Return the callbacks in this dispatcher.

        Returns:
            The [Callback][SRToolkit.evaluation.callbacks.Callback] instances, in dispatch order.
        """
        return list(self._callbacks)

    def add(self, callback: Callback) -> None:
        """Append a callback.

        Args:
            callback: The callback to add.
        """
        self._callbacks.append(callback)

    def remove(self, callback: Callback) -> None:
        """Remove a callback.

        Args:
            callback: The callback to remove.
        """
        self._callbacks.remove(callback)

    def on_expr_evaluated(self, event: ExprEvaluated) -> str | None:
        """Dispatch to all callbacks and return the first stop reason.

        Args:
            event: Data about the evaluated expression.

        Returns:
            The first callback's stop reason (``"callback:<ClassName>"`` for ``False``); ``None`` if
            none asked to stop.
        """
        reasons = [_stop_reason(cb, cb.on_expr_evaluated(event)) for cb in self._callbacks]
        return next((r for r in reasons if r is not None), None)

    def on_best_expression(self, event: BestExpressionFound) -> str | None:
        """Dispatch to all callbacks and return the first stop reason.

        Args:
            event: Data about the new best expression.

        Returns:
            As for [on_expr_evaluated][SRToolkit.evaluation.callbacks.CallbackDispatcher.on_expr_evaluated].
        """
        reasons = [_stop_reason(cb, cb.on_best_expression(event)) for cb in self._callbacks]
        return next((r for r in reasons if r is not None), None)

    def on_skip(self, event: ExprSkipped) -> str | None:
        """Dispatch to all callbacks and return the first stop reason.

        Args:
            event: Data about the skip.

        Returns:
            As for [on_expr_evaluated][SRToolkit.evaluation.callbacks.CallbackDispatcher.on_expr_evaluated].
        """
        reasons = [_stop_reason(cb, cb.on_skip(event)) for cb in self._callbacks]
        return next((r for r in reasons if r is not None), None)

    def get_state(self) -> list[dict]:
        """Return the state of every callback, in order.

        Returns:
            One ``{"callback_class": <import path>, "state": <get_state()>}`` per callback.
        """
        return [{"callback_class": cb.to_dict()["callback_class"], "state": cb.get_state()} for cb in self._callbacks]

    def set_state(self, states: list[dict]) -> None:
        """Restore the states saved by an earlier dispatcher's ``get_state``.

        Each state goes to the callback at the same position if it has the same class. A non-empty
        state whose class has moved to another position is dropped with a ``UserWarning``.

        Args:
            states: The saved states.
        """
        classes = [cb.to_dict()["callback_class"] for cb in self._callbacks]
        for i, saved in enumerate(states):
            if i < len(classes) and saved["callback_class"] == classes[i]:
                self._callbacks[i].set_state(saved["state"])
            elif saved["state"] and saved["callback_class"] in classes:
                warnings.warn(
                    f"[CallbackDispatcher] The saved state of {saved['callback_class']} (position {i}) is "
                    "dropped: that class is now at another position.",
                    UserWarning,
                )

    def on_experiment_start(self, event: ExperimentEvent) -> None:
        """Dispatch to all callbacks.

        Args:
            event: Data about the experiment that is about to begin.
        """
        for cb in self._callbacks:
            cb.on_experiment_start(event)

    def on_experiment_end(self, event: ExperimentEvent, results: EvalResult) -> None:
        """Dispatch to all callbacks.

        Args:
            event: Data about the experiment that just ended.
            results: Final [EvalResult][SRToolkit.utils.types.EvalResult] for this experiment.
        """
        for cb in self._callbacks:
            cb.on_experiment_end(event, results)


class ProgressBarCallback(Callback):
    """Show a tqdm progress bar of the counted evaluations in each experiment.

    A run without a limit gets an unbounded bar. In a resumed run the bar continues from the calls
    made before.

    Args:
        desc: Label of the bar. If ``None``, ``"<approach> on <dataset>"``.
    """

    def __init__(self, desc: str | None = None):
        self.pbar = None
        self.desc = desc

    def on_experiment_start(self, event: ExperimentEvent) -> None:
        """Open a bar sized to the experiment's budget."""
        desc = self.desc or f"{event.approach_name} on {event.dataset_name}"
        total = None if event.max_evaluations < 0 else event.max_evaluations
        self.pbar = tqdm(total=total, desc=desc, unit=" expr")

    def on_expr_evaluated(self, event: ExprEvaluated) -> bool | None:
        """Return ``None`` (continue) after advancing the bar to ``evaluation_number``."""
        if self.pbar is not None:
            self.pbar.update(event.evaluation_number - self.pbar.n)
        return None

    def on_experiment_end(self, event: ExperimentEvent, results: EvalResult) -> None:
        """Close the bar."""
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None

    def to_dict(self) -> dict:
        """Return the base config plus ``desc``."""
        return {**super().to_dict(), "desc": self.desc}

    @classmethod
    def from_dict(cls, d: dict) -> "ProgressBarCallback":
        """Return a new instance built from a ``to_dict`` config."""
        return cls(desc=d.get("desc"))


class EarlyStoppingCallback(Callback):
    """Stop when the best error drops below ``threshold`` or after ``max_evaluations`` counted calls.

    Use it for a tighter threshold or a smaller budget than the evaluator's own. Its stop reasons,
    ``"early_stopping:success_threshold"`` and ``"early_stopping:max_evaluations"``, differ from the
    evaluator's, so a run it stops counts as one that ended with budget left.

    Args:
        threshold: Stop when a new best error is strictly below it. ``None`` for no threshold.
        max_evaluations: Stop once this many calls are counted. ``None`` for no budget.

    Raises:
        ValueError: If ``max_evaluations`` is less than 1 or ``threshold`` is NaN.

    See Also:
        - [TimeLimitCallback][SRToolkit.evaluation.callbacks.TimeLimitCallback]: stop after a
          wall-clock limit.

    Examples:
        >>> cb = EarlyStoppingCallback(threshold=1e-6)
        >>> cb.on_best_expression(BestExpressionFound("", "X_0", 1e-7, 42))
        'early_stopping:success_threshold'
        >>> cb.on_best_expression(BestExpressionFound("", "X_0", 1e-5, 43))
        True
    """

    def __init__(self, threshold: float | None = None, max_evaluations: int | None = None):
        if max_evaluations is not None and max_evaluations < 1:
            raise ValueError(f"max_evaluations must be at least 1 or None, got {max_evaluations}.")
        if threshold is not None and math.isnan(threshold):
            raise ValueError("threshold must not be NaN.")
        self.threshold = threshold
        self.max_evaluations = max_evaluations

    def on_expr_evaluated(self, event: ExprEvaluated) -> bool | str | None:
        """Return ``"early_stopping:max_evaluations"`` once ``max_evaluations`` calls are counted."""
        if self.max_evaluations is not None and event.evaluation_number >= self.max_evaluations:
            return "early_stopping:max_evaluations"
        return True

    def on_best_expression(self, event: BestExpressionFound) -> bool | str | None:
        """Return ``"early_stopping:success_threshold"`` if the error is below ``threshold``."""
        if self.threshold is not None and event.error < self.threshold:
            return "early_stopping:success_threshold"
        return True

    def to_dict(self) -> dict:
        """Return the base config plus ``threshold`` and ``max_evaluations``."""
        return {**super().to_dict(), "threshold": self.threshold, "max_evaluations": self.max_evaluations}

    @classmethod
    def from_dict(cls, d: dict) -> "EarlyStoppingCallback":
        """Return a new instance built from a ``to_dict`` config."""
        return cls(threshold=d.get("threshold"), max_evaluations=d.get("max_evaluations"))


class TimeLimitCallback(Callback):
    """Stop the search once a wall-clock time limit has elapsed.

    The timer starts at ``on_experiment_start``. The stop (reason ``"time_limit"``) comes at the next
    evaluation or skip after the limit, so the search may run slightly past it. In a resumed run the
    limit spans all sessions; time after the last checkpoint snapshot of a crashed session is lost.

    Args:
        time_limit: The limit, in seconds or as a ``datetime.timedelta``.

    Raises:
        ValueError: If ``time_limit`` is not strictly positive (or is NaN).
        TypeError: If ``time_limit`` is neither a number nor a ``timedelta``.

    See Also:
        - [EarlyStoppingCallback][SRToolkit.evaluation.callbacks.EarlyStoppingCallback]: stop on an
          error threshold or a budget.

    Examples:
        >>> from datetime import timedelta
        >>> TimeLimitCallback(time_limit=timedelta(minutes=2)).time_limit
        120.0
    """

    def __init__(self, time_limit: float | timedelta):
        if isinstance(time_limit, timedelta):
            time_limit = time_limit.total_seconds()
        if isinstance(time_limit, bool) or not isinstance(time_limit, numbers.Real):
            raise TypeError(f"time_limit must be a number or a timedelta, got {type(time_limit).__name__}.")
        if not time_limit > 0:
            raise ValueError(f"time_limit must be strictly positive, got {time_limit}.")
        self.time_limit: float = time_limit
        self._start_time: float | None = None

    def on_experiment_start(self, event: ExperimentEvent) -> None:
        """Start the timer."""
        self._start_time = time.monotonic()

    def on_expr_evaluated(self, event: ExprEvaluated | ExprSkipped) -> bool | str | None:
        """Return ``"time_limit"`` once the limit has elapsed."""
        if self._start_time is not None and time.monotonic() - self._start_time >= self.time_limit:
            return "time_limit"
        return True

    def on_skip(self, event: ExprSkipped) -> bool | str | None:
        """Return ``"time_limit"`` once the limit has elapsed."""
        return self.on_expr_evaluated(event)

    def get_state(self) -> dict:
        """Return ``{"elapsed": seconds}``, the time counted so far, or ``{}`` before the timer starts."""
        if self._start_time is None:
            return {}
        return {"elapsed": time.monotonic() - self._start_time}

    def set_state(self, state: dict) -> None:
        """Continue counting from the saved ``"elapsed"`` time."""
        if "elapsed" in state:
            self._start_time = time.monotonic() - state["elapsed"]

    def to_dict(self) -> dict:
        """Return the base config plus ``time_limit`` in seconds."""
        return {**super().to_dict(), "time_limit": self.time_limit}

    @classmethod
    def from_dict(cls, d: dict) -> "TimeLimitCallback":
        """Return a new instance built from a ``to_dict`` config."""
        return cls(time_limit=d["time_limit"])


class LoggingCallback(Callback):
    """Log each new best expression to stdout or a file.

    Args:
        log_file: File to append to; ``None`` prints to stdout. May contain the placeholders
            ``{dataset_name}``, ``{approach_name}`` and ``{seed}``, filled in at experiment start, so
            that each experiment gets its own file. Writes take a file lock on POSIX, so parallel
            jobs can share a file.

    Examples:
        >>> cb = LoggingCallback()
        >>> cb.on_best_expression(BestExpressionFound("Nguyen-1_ProGED_42", "X_0+C", 0.001, 10))
        [Experiment Nguyen-1_ProGED_42] New best: X_0+C (error=1.000000e-03)
    """

    def __init__(self, log_file: str | None = None):
        self.log_file = log_file
        self._resolved_log_file: str | None = log_file

    def on_experiment_start(self, event: ExperimentEvent) -> None:
        """Fill in the placeholders of ``log_file``."""
        if self.log_file is not None:
            self._resolved_log_file = self.log_file.format(
                dataset_name=event.dataset_name,
                approach_name=event.approach_name,
                seed=event.seed,
            )

    def on_best_expression(self, event: BestExpressionFound) -> None:
        """Write one line with the experiment, expression and error."""
        log_msg = f"[Experiment {event.experiment_id}] New best: {event.expression} (error={event.error:.6e})\n"
        if self._resolved_log_file is not None:
            os.makedirs(os.path.dirname(os.path.abspath(self._resolved_log_file)), exist_ok=True)
            with open(self._resolved_log_file, "a") as f:
                try:
                    import fcntl

                    # Released when the file closes, after the write is flushed.
                    fcntl.flock(f, fcntl.LOCK_EX)
                except (ImportError, OSError):
                    pass  # no locking here (Windows, some network filesystems): write unlocked
                f.write(log_msg)
        else:
            print(log_msg, end="")

    def to_dict(self) -> dict:
        """Return the base config plus ``log_file``."""
        return {**super().to_dict(), "log_file": self.log_file}

    @classmethod
    def from_dict(cls, d: dict) -> "LoggingCallback":
        """Return a new instance built from a ``to_dict`` config."""
        return cls(log_file=d.get("log_file"))
