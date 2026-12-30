"""A single symbolic regression task: data, objective and background knowledge.

[Dataset][SRToolkit.dataset.dataset.Dataset] bundles three things.

## Data

The data lives in [DataSplit][SRToolkit.dataset.data_split.DataSplit]s: the train split (``X`` /
``y``, the data the search runs on), an optional held-out ``test`` split (every finished run is
scored on it; see [holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]), and optional
``aux_data`` splits for the user's own measures. A split either holds arrays given directly or regenerates them
from a [DataSource][SRToolkit.dataset.data_source.DataSource]; the
[data cache][SRToolkit.dataset.data_cache] stores them between runs, keyed by the dataset's name.

Only [to_dict][SRToolkit.dataset.dataset.Dataset.to_dict] (and so
[ExperimentGrid.add_dataset][SRToolkit.experiments.experiment_grid.ExperimentGrid.add_dataset] and
[share.save][SRToolkit.share.save]) and [refresh][SRToolkit.dataset.dataset.Dataset.refresh] write
to the cache, and saving never replaces cached data: newly drawn data needs a new name.
[resample_test][SRToolkit.dataset.dataset.Dataset.resample_test] (e.g. for an extrapolation test)
and [Benchmark.create_dataset][SRToolkit.dataset.benchmark.Benchmark.create_dataset] with
``n_samples`` give one derived from the data, and
[with_noise][SRToolkit.dataset.dataset.Dataset.with_noise] one with noisy targets (e.g. for a
noise-level axis in an experiment).

## Background knowledge and objective

What the task tells the approach besides the data (symbol library, samplers, constant bounds and
default spec of free constants, advisory constraints, reference grammar, descriptions) is given as
separate arguments and gathered into one
[BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge], available as
``dataset.background_knowledge``. Advisory constraints only record violations.

The objective is how expressions are scored: the ranking function, the success threshold, the
budget of each run and the ``required_constraints``. An expression that breaks a required constraint
is rejected with error ``+inf``. The ``max_constants`` (8 by default) and ``max_expr_length`` (no
limit by default) arguments are added to ``required_constraints`` as
[MaxConstants][SRToolkit.utils.expression_constraints.MaxConstants] and
[MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize]. The other settings of the evaluator,
the ranking and parameter estimation are one [Settings][SRToolkit.utils.settings.Settings].
[replace][SRToolkit.dataset.dataset.Dataset.replace] gives a copy with another ranking, threshold,
budget or settings, e.g. of a benchmark dataset.

## Running approaches

[evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach] runs seeded experiments
of an approach, refits the best expressions of each run and returns the results, optionally with
checkpoints to resume from;
[extend_run][SRToolkit.dataset.dataset.Dataset.extend_run] continues a checkpointed run with new
limits. For many datasets and approaches, use an
[ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid].

## Text

[describe][SRToolkit.dataset.dataset.Dataset.describe] renders the background knowledge and the
required constraints without the answer, for prompts; an approach gets the same text from
[Evaluator.describe][SRToolkit.evaluation.evaluator.Evaluator.describe]. ``str(dataset)`` adds the
ranking and the answer, [original_equation][SRToolkit.dataset.dataset.Dataset.original_equation].

## File format

[to_dict][SRToolkit.dataset.dataset.Dataset.to_dict] writes format 6.
[from_dict][SRToolkit.dataset.dataset.Dataset.from_dict] also reads formats 2–5 of earlier
releases, with the same objective; saving the result writes format 6.
"""

import copy
import dataclasses
import hashlib
import json
import numbers
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

import numpy as np

from SRToolkit.approaches.approach import Approach, _check_adaptation_scope, _check_step_budget
from SRToolkit.bundle._relocate import _auto_bind
from SRToolkit.evaluation.callbacks import Callback, CallbackDispatcher, ExperimentEvent
from SRToolkit.evaluation.evaluator import (
    Evaluator,
    _add_limit_constraints,
    _as_constraint_tuple,
    _as_ground_truth,
)
from SRToolkit.evaluation.model_store import (
    _LIMIT_KEYS,
    ModelStore,
    _checkpoint_reference,
    _compact_checkpoint,
    _fingerprint_changes,
    _remove_checkpoint,
    _run_finished,
)
from SRToolkit.evaluation.parameter_estimator import estimator_class
from SRToolkit.evaluation.ranking import RankingFunction, RMSERanking, build_ranking
from SRToolkit.evaluation.result_augmentation import HoldoutMetric, Refit
from SRToolkit.evaluation.results import Results
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.expression_constraints import ExpressionConstraint, _set_up_copy
from SRToolkit.utils.free_constants import Constant, _ground_truth_parameters
from SRToolkit.utils.grammar.grammar import Grammar
from SRToolkit.utils.serialization import from_json_safe, to_json_safe
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.types import Budget, EvalResult, _as_budget, _budget_of_2_0

from . import data_cache
from .background_knowledge import BackgroundKnowledge, VariableInfo
from .data_source import DataSource, NoisySource, SampleSource, _add_noise, _check_noise
from .data_split import DataSplit
from .sampling import Sampler, _sample_finite, _sample_inputs

# Format 2-4 "kwargs": the keys that are constructor arguments, and the section of each built-in setting.
_OLD_ARGUMENTS = {"constant_bounds", "max_constants", "max_expr_length", "ranking_resample"}
_OLD_SETTING_SECTIONS = {
    **dict.fromkeys(
        (
            "simplify_expr",
            "canonicalise_constants",
            "fold_constants",
            "simplify_rules",
            "simplify_max_iterations",
            "simplify_max_nodes",
            "simplify_max_time",
            "simplify_fold_aware",
            "max_consecutive_skips",
            "backend",
            "ranking_seed",
        ),
        "evaluator",
    ),
    **dict.fromkeys(("method", "tol", "gtol", "max_iter"), "minimize"),
    **dict.fromkeys(("num_points_sampled", "num_consts_sampled", "bed_gt"), "bed"),
}


_KEEP: Any = object()  # the default of Dataset.replace's arguments, where None has a meaning


def _check_settings(settings: Settings) -> None:
    """Raise if ``settings`` is not a ``Settings``, or sets the limits a dataset takes as arguments."""
    if not isinstance(settings, Settings):
        raise TypeError(f"settings must be a Settings, got {type(settings).__name__}.")
    # A dataset's limits are its max_constants / max_expr_length arguments (saved as required constraints).
    in_settings = sorted({"max_constants", "max_expr_length"} & set(settings.evaluator.changed()))
    if in_settings:
        raise ValueError(
            f"Set the limits with the {', '.join(k + '=' for k in in_settings)} argument(s), not with "
            f"{', '.join('evaluator.' + k for k in in_settings)} in settings."
        )


def _resolve_task(
    flat: dict[str, Any],
    max_constants: int | None,
    max_expr_length: int | None,
    required_constraints: Iterable[ExpressionConstraint] | None,
    settings: Settings | None,
    ranking_resample: bool,
) -> tuple[BackgroundKnowledge, tuple[ExpressionConstraint, ...], Settings]:
    """Return the background knowledge, required constraints and settings of a task."""
    if not isinstance(ranking_resample, bool):
        raise TypeError(f"ranking_resample must be a bool, got {type(ranking_resample).__name__}.")
    if settings is None:
        settings = Settings()
    _check_settings(settings)
    # Background knowledge from its parts; None means not given (the field's default).
    bk = BackgroundKnowledge(**{k: v for k, v in flat.items() if v is not None})
    limits = {
        key: value
        for key, value in (("max_constants", max_constants), ("max_expr_length", max_expr_length))
        if value is not None
    }
    required = _add_limit_constraints(
        _as_constraint_tuple(() if required_constraints is None else required_constraints, "required_constraints"),
        limits,
    )
    return bk, tuple(_set_up_copy(c, bk.symbol_library) for c in required), settings


def _check_xy(
    X: np.ndarray | None, y: np.ndarray | None, n_variables: int, x_name: str, y_name: str, where: str = "Dataset"
) -> None:
    """Raise ``ValueError`` unless ``X`` is ``(n_samples, n_variables)`` and ``y`` is ``(n_samples,)``."""
    if X is not None:
        if X.ndim != 2:
            raise ValueError(f"[{where}] {x_name} must be 2-D (n_samples, n_variables), got shape {X.shape}.")
        if X.shape[1] != n_variables:
            raise ValueError(
                f"[{where}] {x_name} has {X.shape[1]} columns but the symbol library has {n_variables} variables."
            )
    if y is not None:
        if y.ndim != 1:
            raise ValueError(f"[{where}] {y_name} must be 1-D (n_samples,), got shape {y.shape}.")
        if X is not None and len(y) != len(X):
            raise ValueError(f"[{where}] {y_name} has {len(y)} rows but {x_name} has {len(X)}.")


def _as_dispatcher(callbacks: Callback | CallbackDispatcher | list[Callback] | None) -> CallbackDispatcher | None:
    """Return ``callbacks`` as a dispatcher (``None`` stays ``None``)."""
    if isinstance(callbacks, Callback):
        return CallbackDispatcher(callbacks=[callbacks])
    if isinstance(callbacks, list):
        return CallbackDispatcher(callbacks=callbacks)
    return callbacks


def _data_hash(dataset: "Dataset") -> str:
    """Return the first 8 hex digits of the SHA-256 of every split of ``dataset`` (array names, dtypes, shapes, values)."""
    digest = hashlib.sha256()
    splits = [("train", dataset._train)] + ([("test", dataset.test)] if dataset.test is not None else [])
    for role, split in splits + [(f"aux/{key}", split) for key, split in sorted(dataset.aux_data.items())]:
        for name in sorted(split.arrays):
            array = np.ascontiguousarray(split.arrays[name])
            digest.update(f"{role}|{name}|{array.dtype.str}|{array.shape}|".encode())
            digest.update(array.data)
    return digest.hexdigest()[:8]


def _derive_equation(tokens: list[str], variables: Mapping[str, VariableInfo], target: VariableInfo | None) -> str:
    """Return ``"<target name> = "`` plus ``tokens`` joined, variable tokens replaced by their names.

    See [Dataset.original_equation][SRToolkit.dataset.dataset.Dataset.original_equation].
    """
    names = {"u-": "-", **{token: info.name for token, info in variables.items() if info.name}}
    if target is not None and target.name:
        lhs = target.name
    else:
        lhs, i = "y", 0
        while lhs in names.values():
            i += 1
            lhs = f"y_{i}"
    return f"{lhs} = " + "".join(names.get(token, token) for token in tokens)


class Dataset:
    """One symbolic regression task: data splits, objective and background knowledge.

    See the [module docstring][SRToolkit.dataset.dataset] for how the pieces fit together. The
    constructor arguments that are not part of the background knowledge are available as attributes
    of the same name; Attributes lists the data and the derived ones.

    Args:
        X: Inputs of shape ``(n_samples, n_variables)`` that the search runs on.
        symbol_library: Tokens expressions may use.
        ranking_function: ``"rmse"``, ``"bed"`` (see [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking])
            or the import path of a custom [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction].
        y: Targets of shape ``(n_samples,)``. ``None``: computed from ``ground_truth`` if the ranking
            needs targets (e.g. ``"rmse"``), otherwise there are none.
        budget: When each run ends: a [Budget][SRToolkit.utils.types.Budget], or an ``int`` for the most
            calls to ``evaluate_expr``. ``None`` for no limit.
        ground_truth: The answer, as infix tokens or an
            [Expression][SRToolkit.utils.expression.Expression] carrying the specs of its labelled
            constants; constants without a spec use ``default_constant``. ``None`` for none.
        original_equation: Human-readable answer, e.g. ``"F = m*a"``; ``None`` derives it (see
            [original_equation][SRToolkit.dataset.dataset.Dataset.original_equation]).
        success_threshold: Error below which an expression counts as a success. ``None``: the
            ranking's default (``1e-7`` for RMSE, the noise floor for BED). Negative: never reached.
        seed: Default seed of evaluators, experiments and the ranking; ``None`` for none.
        dataset_metadata: Metadata about the dataset artefact (e.g. citation).
        dataset_name: Name of the dataset, also its key in the data cache.
        samplers: Input distribution: one [Sampler][SRToolkit.dataset.sampling.Sampler] per variable,
            as ``{token: sampler}`` or a list in the library's variable order; a ``(low, high)``
            pair stands for ``UniformSampling(low, high)``. Used by
            [resample][SRToolkit.dataset.dataset.Dataset.resample] and passed to the ranking.
        benchmark: Benchmark name, e.g. ``"feynman"``. Required by
            [to_dict][SRToolkit.dataset.dataset.Dataset.to_dict].
        version: Version string, e.g. ``"1.0.0"``. Required by ``to_dict``.
        test_X: Held-out inputs the search never sees. Every finished run is scored on them, with
            its refitted constants, as ``settings.holdout`` says (see
            [holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]).
        test_y: Held-out targets for ``test_X``; ``None``: computed as ``y``.
        aux_data: Extra data for your own measures, as ``{key: {array_name: array}}`` or
            ``{key: DataSplit}``. Saved with the dataset; nothing in the toolkit reads it.
        variables: Information per variable, keyed by token (e.g. ``"X_0"``).
        target: Information about the target.
        named_constants: Information per named constant, keyed by ``"lit"`` token (e.g. ``"c"``).
        description: Free text about the task.
        constant_bounds: ``(lower, upper)`` range of the default spec; ``None``: ``(-5, 5)``.
        default_constant: The default spec of free constants, a
            [Constant][SRToolkit.utils.free_constants.Constant] template; ``None``:
            [uniform_default(constant_bounds)][SRToolkit.utils.free_constants.uniform_default].
        reference_grammar: A [Grammar][SRToolkit.utils.grammar.grammar.Grammar] an approach may
            start from.
        max_constants: Limit on free constants, added as ``MaxConstants`` unless
            ``required_constraints`` lists one. Negative: no limit; ``None``: the default, 8.
        max_expr_length: Limit on symbols, without brackets, added as ``MaxTreeSize`` unless
            ``required_constraints`` lists one. Negative: no limit; ``None``: the default, no limit.
        required_constraints: Further constraints every expression must satisfy; ``None`` for none.
        advisory_constraints: Hints about the search space: violations are recorded, the score is
            not changed; ``None`` for none.
        settings: The [Settings][SRToolkit.utils.settings.Settings] of the evaluator, the ranking
            and parameter estimation; ``None``: ``Settings()``.
        ranking_resample: If ``True``, the ranking's randomness (BED points, the starting point of
            each fit) follows each run's seed instead of the dataset seed (see
            [create_evaluator][SRToolkit.dataset.dataset.Dataset.create_evaluator]).

    Raises:
        ValueError: If ``X`` or ``test_X`` is not 2-D with one column per variable of the symbol
            library; ``y`` or ``test_y`` is not 1-D with one entry per row of its ``X``;
            ``max_constants`` / ``max_expr_length`` disagrees with a listed ``MaxConstants`` /
            ``MaxTreeSize``; ``settings`` sets ``evaluator.max_constants`` or
            ``evaluator.max_expr_length`` (use the arguments); or another argument is invalid (the
            message names it).
        TypeError: If an argument has the wrong type (the message names it).
        ExpressionParseError: If ``ground_truth`` does not parse.

    Attributes:
        X: Inputs the search runs on.
        y: Targets the search runs on, given or computed from ``ground_truth``, or ``None``.
        test: The held-out [DataSplit][SRToolkit.dataset.data_split.DataSplit], or ``None``.
        aux_data: Extra data as ``{key: DataSplit}``; you may add entries.
        data_source: Origin of ``X`` / ``y`` (e.g. a
            [SampleSource][SRToolkit.dataset.data_source.SampleSource]), used to regenerate them;
            ``None`` if they were given directly.
        contains_constants: Whether the symbol library has a free-constant symbol.
        background_knowledge: The background knowledge (read-only); ``symbol_library``,
            ``samplers``, ``constant_bounds`` and ``default_constant`` are shortcuts to its fields.
        required_constraints: The required constraints as a tuple, limits included (read-only).
        ground_truth: The answer as an ``Expression`` in ``symbol_library``, or ``None``.
        ground_truth_constants: The specs of ``ground_truth`` sorted by label index (``C_2``
            before ``C_10``), or ``None`` if it has none (read-only).
        original_equation: The given answer, or one derived from ``ground_truth`` (read-only).

    Examples:
        >>> X = np.array([[1, 2], [3, 4], [5, 6]])
        >>> dataset = Dataset(X, SymbolLibrary.default_symbols(2), y=np.array([3, 7, 11]),
        ...     ground_truth=["X_0", "+", "X_1"], success_threshold=1e-6)
        >>> evaluator = dataset.create_evaluator()
        >>> bool(evaluator.evaluate_expr(["C", "*", "X_1", "+", "X_0"]).error < dataset.success_threshold)
        True
    """

    def __init__(
        self,
        X: np.ndarray,
        symbol_library: SymbolLibrary,
        ranking_function: str = "rmse",
        y: np.ndarray | None = None,
        budget: Budget | int | None = None,
        ground_truth: list[str] | Expression | None = None,
        original_equation: str | None = None,
        success_threshold: float | None = None,
        seed: int | None = None,
        dataset_metadata: dict | None = None,
        dataset_name: str = "unnamed",
        samplers: Sequence[Sampler | tuple[float, float]] | Mapping[str, Sampler | tuple[float, float]] | None = None,
        benchmark: str | None = None,
        version: str | None = None,
        test_X: np.ndarray | None = None,
        test_y: np.ndarray | None = None,
        aux_data: dict[str, dict[str, np.ndarray] | DataSplit] | None = None,
        variables: Mapping[str, VariableInfo] | None = None,
        target: VariableInfo | None = None,
        named_constants: Mapping[str, VariableInfo] | None = None,
        description: str | None = None,
        constant_bounds: tuple[float, float] | None = None,
        default_constant: Constant | None = None,
        reference_grammar: Grammar | None = None,
        max_constants: int | None = None,
        max_expr_length: int | None = None,
        required_constraints: Iterable[ExpressionConstraint] | None = None,
        advisory_constraints: Iterable[ExpressionConstraint] | None = None,
        settings: Settings | None = None,
        ranking_resample: bool = False,
    ) -> None:
        self._background_knowledge, self._required_constraints, self.settings = _resolve_task(
            {
                "symbol_library": symbol_library,
                "samplers": samplers,
                "variables": variables,
                "target": target,
                "named_constants": named_constants,
                "description": description,
                "constant_bounds": constant_bounds,
                "default_constant": default_constant,
                "reference_grammar": reference_grammar,
                "constraints": advisory_constraints,
            },
            max_constants,
            max_expr_length,
            required_constraints,
            settings,
            ranking_resample,
        )
        self.ranking_resample = ranking_resample
        if test_y is not None and test_X is None:
            raise ValueError("[Dataset] test_y needs test_X.")
        _check_xy(X, y, self._n_variables, "X", "y")
        _check_xy(test_X, test_y, self._n_variables, "test_X", "test_y")

        self.budget = budget
        self.success_threshold = success_threshold
        self.ranking_function = ranking_function
        try:
            self.ground_truth = _as_ground_truth(
                ground_truth, self.symbol_library, cast(Constant, self._background_knowledge.default_constant)
            )
        except (TypeError, ValueError) as e:
            raise type(e)(f"[Dataset] {e}") from None
        self._original_equation = original_equation

        self.dataset_name = dataset_name

        # The data lives in DataSplits: the train split (X / y, the data the search runs on), an
        # optional held-out test split, and optional extra splits for the user's own measures.
        train_arrays: dict[str, np.ndarray] = {"X": X}
        if y is not None:
            train_arrays["y"] = y
        self._train = DataSplit(train_arrays)
        self.test: DataSplit | None = None
        if test_X is not None:
            test_arrays: dict[str, np.ndarray] = {"X": test_X}
            if test_y is not None:
                test_arrays["y"] = test_y
            self.test = DataSplit(test_arrays)
        self.aux_data: dict[str, DataSplit] = {}
        for key, value in (aux_data or {}).items():
            self._validate_aux_key(key)
            self.aux_data[key] = value if isinstance(value, DataSplit) else DataSplit(dict(value))

        self.contains_constants = self.symbol_library.constant_symbol is not None

        self.seed = seed
        self.dataset_metadata = dataset_metadata

        # Cache / serialisation metadata
        self.benchmark = benchmark
        self.version = version
        # Origin of the cached data (UrlSource / SampleSource / None). Not a constructor
        # argument: it is set by the factory methods (from_dict, from_samplers) and by
        # Benchmark.add_dataset. End users select an origin through those entry points.
        # data_source is a view over the train split's source (see the property below).
        self.data_source = None

    # ── Background knowledge and objective (read-only) ───────────────────────

    @property
    def background_knowledge(self) -> BackgroundKnowledge:
        """The background knowledge (read-only)."""
        return self._background_knowledge

    @property
    def budget(self) -> Budget:
        """When each run ends, as a [Budget][SRToolkit.utils.types.Budget].

        Assign one, an ``int`` or ``None``, as for the constructor.
        """
        return self._budget

    @budget.setter
    def budget(self, value: Budget | int | None) -> None:
        self._budget = _as_budget(value)

    @property
    def max_evaluations(self) -> int:
        """Replaced by ``budget``; raises ``AttributeError``."""
        raise AttributeError("[Dataset] max_evaluations was replaced by budget, e.g. dataset.budget = 1000.")

    @max_evaluations.setter
    def max_evaluations(self, value: int) -> None:
        raise AttributeError("[Dataset] max_evaluations was replaced by budget, e.g. dataset.budget = 1000.")

    @property
    def symbol_library(self) -> SymbolLibrary:
        """Shortcut to ``background_knowledge.symbol_library`` (read-only)."""
        return self._background_knowledge.symbol_library

    @property
    def _n_variables(self) -> int:
        """Number of variables in the symbol library (the columns ``X`` must have)."""
        return len(self.symbol_library.get_symbols_of_type("var"))

    @property
    def samplers(self) -> tuple[Sampler, ...] | None:
        """Shortcut to ``background_knowledge.samplers`` (read-only)."""
        return self._background_knowledge.samplers  # type: ignore[return-value]

    @property
    def constant_bounds(self) -> tuple[float, float]:
        """Shortcut to ``background_knowledge.constant_bounds`` (read-only)."""
        return self._background_knowledge.constant_bounds

    @property
    def default_constant(self) -> Constant:
        """Shortcut to ``background_knowledge.default_constant``, complete (read-only)."""
        return cast(Constant, self._background_knowledge.default_constant)

    @property
    def required_constraints(self) -> tuple[ExpressionConstraint, ...]:
        """The required constraints (read-only)."""
        return self._required_constraints

    @property
    def ground_truth_constants(self) -> tuple[Constant, ...] | None:
        """The specs of ``ground_truth``, sorted by label index; ``None`` if it has none (read-only)."""
        if self.ground_truth is None or not self.ground_truth.free_constants:
            return None
        return tuple(sorted(self.ground_truth.free_constants, key=lambda c: int(str(c.label).rpartition("_")[2])))

    @property
    def original_equation(self) -> str | None:
        """Human-readable answer, e.g. ``"F = m*a"`` (read-only).

        The given ``original_equation`` if it is not ``None``. Otherwise ``"<target name> = "``
        followed by the tokens of ``ground_truth`` joined without spaces, each variable token
        replaced by its name in ``background_knowledge.variables``. ``None`` if neither is given.

        Examples:
            >>> ds = Dataset(np.zeros((1, 2)), SymbolLibrary.default_symbols(2),
            ...     ground_truth=["X_0", "*", "X_1"], variables={"X_0": VariableInfo("m")},
            ...     target=VariableInfo("F"))
            >>> ds.original_equation
            'F = m*X_1'
        """
        if self._original_equation is not None or self.ground_truth is None:
            return self._original_equation
        bk = self._background_knowledge
        return _derive_equation(list(self.ground_truth.tokens), bk.variables, bk.target)

    # ── Data accessors ───────────────────────────────────────────────────────
    # X / y / test_X / test_y are shortcuts to the splits' arrays, and data_source is the train
    # split's origin, so all `self.X` / `self.data_source` uses work on the splits directly.

    # Characters that are not allowed in file names on at least one supported OS.
    _FORBIDDEN_KEY_CHARS = '/\\:*?"<>|'

    @classmethod
    def _validate_aux_key(cls, key: str) -> None:
        """Raise ``ValueError`` if ``key`` cannot be a file name in the data cache."""
        if (
            not isinstance(key, str)
            or key in ("", ".", "..")
            or any(c in cls._FORBIDDEN_KEY_CHARS for c in key)
            or any(ord(c) < 32 for c in key)
        ):
            raise ValueError(
                f"[Dataset] Invalid aux data key {key!r}: aux keys become file names in the data "
                f"cache, so a key must be a non-empty string other than '.' or '..', without any of "
                f"{' '.join(cls._FORBIDDEN_KEY_CHARS)}."
            )

    def _splits(self) -> list[tuple[str, DataSplit]]:
        """Return every split with its cache key: ``<name>``, ``<name>/test``, ``<name>/aux/<key>``."""
        splits = [(self.dataset_name, self._train)]
        if self.test is not None:
            splits.append((f"{self.dataset_name}/test", self.test))
        for key, split in self.aux_data.items():
            # aux_data is a plain dict the user may add to, so check entries here too.
            self._validate_aux_key(key)
            splits.append((f"{self.dataset_name}/aux/{key}", split))
        return splits

    @property
    def X(self) -> np.ndarray:
        """Input data the search runs on, of shape ``(n_samples, n_variables)``.

        Assigning it sets ``data_source`` to ``None``. It is checked for its shape only, not against
        ``y``, so new data can be assigned one array at a time.
        """
        return self._train.arrays["X"]

    @X.setter
    def X(self, value: np.ndarray) -> None:
        _check_xy(value, None, self._n_variables, "X", "y")
        self._train.arrays["X"] = value
        self._train.data_source = None

    @property
    def y(self) -> np.ndarray | None:
        """Target values the search runs on, of shape ``(n_samples,)``, or ``None``.

        If none were given and the ranking needs targets, they are computed from ``ground_truth`` on
        the current ``X`` (and not saved with the dataset). This raises ``ValueError`` if a constant
        of ``ground_truth`` has no fixed value.

        Assigning it sets ``data_source`` to ``None``; it must be 1-D, but is not checked against ``X``.
        """
        return self._targets(self._train)

    @y.setter
    def y(self, value: np.ndarray | None) -> None:
        if value is None:
            self._train.arrays.pop("y", None)
        else:
            _check_xy(None, value, self._n_variables, "X", "y")
            self._train.arrays["y"] = value
        self._train.data_source = None

    def _targets(self, split: DataSplit) -> np.ndarray | None:
        """Return the split's ``y``, computed from the ground truth if it has none and the ranking needs it."""
        y = split.y
        if y is None and self.ground_truth is not None and build_ranking(self.ranking_function).needs_targets:
            context = f"[Dataset] '{self.dataset_name}':"
            y = compile_expr(self.ground_truth)(split.X, _ground_truth_parameters(self.ground_truth, context))
        return y

    @property
    def test_X(self) -> np.ndarray | None:
        """Inputs of the held-out test split, or ``None`` if there is none."""
        return self.test.X if self.test is not None else None

    @property
    def test_y(self) -> np.ndarray | None:
        """Targets of the held-out test split, or ``None``.

        If the split has none, they are computed from ``ground_truth`` as for ``y``.
        """
        return self._targets(self.test) if self.test is not None else None

    @property
    def data_source(self) -> DataSource | None:
        """Origin of the data the search runs on (``SampleSource`` / ``UrlSource`` / ``None``).

        Assigning it only records where the data comes from, for ``refresh`` and ``to_dict``; the
        data is not regenerated.
        """
        return self._train.data_source

    @data_source.setter
    def data_source(self, value: DataSource | None) -> None:
        self._train.data_source = value

    def evaluate_approach(
        self,
        approach: Approach,
        num_experiments: int = 1,
        top_k: int = 100,
        initial_seed: int | None = None,
        results: Results | None = None,
        callbacks: Callback | CallbackDispatcher | list[Callback] | None = None,
        verbose: bool = True,
        adaptation_path: str | None = None,
        checkpoint_dir: str | os.PathLike | None = None,
        resume: bool = False,
        keep_checkpoint: bool = False,
        snapshot_interval: float | None = 300.0,
        keep_all_models: bool = True,
    ) -> Results:
        """Run an SR approach on this dataset and collect the results.

        Each experiment searches with a new evaluator from
        [create_evaluator][SRToolkit.dataset.dataset.Dataset.create_evaluator]. Experiment ``i``
        (from 0) is seeded with ``seed + i``, where ``seed`` is ``initial_seed`` or the dataset seed
        (unseeded if both are ``None``). Approaches with ``adaptation_scope="once"`` adapt before the
        first experiment and those with ``"experiment"`` before each one, with that experiment's
        seed.

        After each experiment, its best expressions are refitted on the training data and the results
        updated with the better constants (if the dataset has ``y``; see
        [RefitSettings][SRToolkit.utils.settings.RefitSettings]). This takes about 15 s per
        unsuccessful run with 1000 rows; ``Settings(refit={"enabled": False})`` turns it off. The
        result is then scored on the test split, if there is one (see
        [holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]), and passed to the
        callbacks' ``on_experiment_end``. If the refit or the scoring fails, the result is kept,
        with a ``UserWarning``.

        With ``checkpoint_dir``, each experiment writes its models and history to
        ``checkpoint_dir/{dataset_name}/{approach_name}/exp_{seed}.sqlite`` (the layout of an
        [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]; see
        [Checkpoints][SRToolkit.evaluation.evaluator]). When every experiment has finished, the
        checkpoints are deleted, or compacted and kept with ``keep_checkpoint=True``. On Ctrl-C or
        SIGTERM the running experiment stops with stop reason ``"interrupted"``, no further ones
        run, and all checkpoints are kept (with a ``UserWarning``); without ``checkpoint_dir`` the
        signal is not caught and ``KeyboardInterrupt`` propagates. Ctrl-C during the refit always raises
        ``KeyboardInterrupt``, without ``on_experiment_end``; a checkpoint keeps the finished search,
        so resuming only repeats the refit. If a search raises, the checkpoints are kept too and the
        exception propagates.

        All results stay in memory until the call returns; for long runs use
        ``keep_all_models=False`` or an ``ExperimentGrid``.

        Args:
            approach: The approach to run.
            num_experiments: Number of independent runs, at least 1.
            top_k: Number of best expressions kept per run.
            initial_seed: Base seed; ``None`` uses the dataset seed.
            results: [Results][SRToolkit.evaluation.results.Results] to append to in place;
                ``None`` creates a new one.
            callbacks: A [Callback][SRToolkit.evaluation.callbacks.Callback], a list of them, or a
                [CallbackDispatcher][SRToolkit.evaluation.callbacks.CallbackDispatcher].
            verbose: Print a line as each experiment starts.
            adaptation_path: For ``adaptation_scope="once"``: the state file passed to
                [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load]; ``None``
                adapts without saving.
            checkpoint_dir: Directory for the experiments' checkpoints, created if missing;
                ``None`` (default) writes nothing to disk.
            resume: Continue where an earlier call stopped: finished experiments are read from
                their checkpoints (not run again, but refitted and scored again; only scored, with
                a ``UserWarning``, if settings other than the limits differ; a run scored by another
                ranking raises ``ValueError``), an interrupted one
                continues from its last snapshot (or starts anew with a ``UserWarning`` if the
                approach lacks the
                [step interface][SRToolkit.approaches.approach.Approach.supports_steps]), and the
                rest run. Default ``False``: an existing checkpoint raises ``FileExistsError``.
            keep_checkpoint: Keep the checkpoints of finished experiments, e.g. to inspect all their
                models later or to [extend_run][SRToolkit.dataset.dataset.Dataset.extend_run].
                Default ``False``.
            snapshot_interval: Seconds between snapshots in an experiment with a checkpoint;
                ``None``: only when the approach's step loop ends. Default ``300.0``.
            keep_all_models: As for
                [get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results], for every
                experiment. Default ``True``.

        Returns:
            ``results`` (or a new ``Results``) with one entry per experiment run. A result's
            ``checkpoint`` refers to its file if the file remains (kept or interrupted), else ``None``.

        Raises:
            ValueError: If ``num_experiments < 1``; if the budget limits ``steps`` and the approach lacks
                the step interface; if ``checkpoint_dir`` is given but the experiments are unseeded (a
                checkpoint is named by its seed); if ``keep_all_models`` is ``False`` and
                ``top_k <= 0``; or, when an interrupted experiment continues, as for
                [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] with ``resume=True`` (e.g. its
                checkpoint is of a run with other settings).
            FileExistsError: If ``resume`` is ``False`` and an experiment's checkpoint exists.

        See Also:
            - [extend_run][SRToolkit.dataset.dataset.Dataset.extend_run]: continue a checkpointed
              run with new limits.
            - [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]: run many
              datasets and approaches, each experiment saved to its own file.
        """
        _check_adaptation_scope(approach)
        _check_step_budget(approach, self.budget)
        if num_experiments < 1:
            raise ValueError(f"[Dataset.evaluate_approach] num_experiments must be at least 1, got {num_experiments}.")
        base_seed = self.seed if initial_seed is None else initial_seed
        if checkpoint_dir is not None and base_seed is None:
            raise ValueError(
                "[Dataset.evaluate_approach] checkpoint_dir needs seeded experiments: pass initial_seed or "
                "give the dataset a seed."
            )

        if not keep_all_models and top_k <= 0:
            raise ValueError(f"[Dataset.evaluate_approach] keep_all_models=False needs top_k >= 1, got {top_k}.")
        if results is None:
            results = Results()

        callbacks = _as_dispatcher(callbacks)

        dataset_name = self.dataset_name
        checkpoints: list[str] = []
        referring: list[EvalResult] = []  # results of this call that refer to their checkpoint
        adapted = False
        for experiment in range(num_experiments):
            reference = None
            # Experiment i gets base_seed + i, as job i of an ExperimentGrid does.
            seed = None if base_seed is None else base_seed + experiment
            checkpoint = None
            continued = False
            if checkpoint_dir is not None:
                checkpoint = os.path.join(checkpoint_dir, dataset_name, approach.name, f"exp_{seed}.sqlite")
                os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
                checkpoints.append(checkpoint)
                if resume and os.path.exists(checkpoint):
                    if _run_finished(checkpoint):  # from an earlier call: read it, run nothing
                        self._check_ranking_of(checkpoint, seed)
                        if verbose:
                            print(f"Experiment {experiment + 1}/{num_experiments}: read from its checkpoint")
                        results += Results.from_checkpoint(checkpoint, approach.name, top_k, keep_all_models)
                        self._refit_and_score(results, seed, None, checkpoint)
                        referring.append(results.results[-1])
                        continue
                    if approach.supports_steps:
                        continued = True
                    else:
                        warnings.warn(
                            f"[Dataset.evaluate_approach] {approach.name} cannot continue from a snapshot, "
                            f"so experiment {experiment + 1}/{num_experiments} starts afresh and replaces its "
                            f"checkpoint {checkpoint}.",
                            UserWarning,
                        )
                        _remove_checkpoint(checkpoint)
            if verbose:
                print(f"Running experiment {experiment + 1}/{num_experiments}")

            evaluator = self.create_evaluator(
                seed=seed, checkpoint=checkpoint, resume=continued, snapshot_interval=snapshot_interval
            )
            try:
                event = ExperimentEvent(
                    dataset_name=dataset_name,
                    approach_name=approach.name,
                    success_threshold=evaluator.success_threshold,
                    budget=evaluator.budget,
                    seed=seed,
                )
                if callbacks is not None:
                    callbacks.on_experiment_start(event)

                if approach.adaptation_scope == "once" and not adapted:
                    self.adapt_or_load(approach, adaptation_path, seed=base_seed)
                    adapted = True
                elif approach.adaptation_scope == "experiment":
                    approach.adapt(self.X, self.background_knowledge, self.required_constraints, seed=seed)

                evaluator._experiment_id = f"{dataset_name}_{approach.name}_{seed}"
                evaluator.register_callbacks(callbacks)
                with evaluator.stop_on_signals() if checkpoint is not None else nullcontext():
                    approach.run(evaluator, seed)
                results += evaluator.get_results(approach.name, top_k, keep_all_models=keep_all_models)
                if checkpoint is not None:
                    reference = _checkpoint_reference(evaluator._store, checkpoint)
                if evaluator.stop_reason != "interrupted":
                    self._refit_and_score(results, seed, evaluator)
            finally:
                evaluator.close()

            result = results.results[-1]
            # A callback sees the reference only if the file is sure to stay; it is added afterwards otherwise,
            # since the file remains until the call ends (and is deleted then, see below).
            if reference is not None and (keep_checkpoint or evaluator.stop_reason == "interrupted"):
                result.checkpoint = reference
            if callbacks is not None:
                callbacks.on_experiment_end(event, result)
            if reference is not None:
                result.checkpoint = reference
                referring.append(result)
            if evaluator.stop_reason == "interrupted":
                warnings.warn(
                    f"[Dataset.evaluate_approach] Experiment {experiment + 1}/{num_experiments} was interrupted; "
                    f"its checkpoint is kept at {checkpoint}. Call again with resume=True to continue.",
                    UserWarning,
                )
                return results

        for checkpoint in checkpoints:
            if keep_checkpoint:
                _compact_checkpoint(checkpoint)
            else:
                _remove_checkpoint(checkpoint)
        if not keep_checkpoint:
            for result in referring:
                result.checkpoint = None
        return results

    def extend_run(
        self,
        approach: Approach,
        checkpoint: str | os.PathLike,
        *,
        budget: Budget | int | None = None,
        success_threshold: float | None = None,
        callbacks: Callback | CallbackDispatcher | list[Callback] | None = None,
        top_k: int = 100,
        keep_all_models: bool = True,
        snapshot_interval: float | None = 300.0,
        adaptation_path: str | None = None,
        adaptation_seed: int | None = None,
    ) -> Results:
        """Continue the run saved in ``checkpoint`` with new limits.

        Use it to give a finished or interrupted run a larger budget, a lower threshold or other
        callbacks. The run goes back to its last snapshot and continues from there with its seed (see
        [Extending runs][SRToolkit.evaluation.evaluator]). Limits left as ``None`` stay as they were;
        this dataset's own ``budget`` and ``success_threshold`` are not used. As in
        [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach], the approach
        adapts first, the callbacks get ``on_experiment_start`` and ``on_experiment_end``, and
        Ctrl-C during the search stops the run cleanly; call ``extend_run`` again with ``None`` limits to
        continue an interrupted extension. An extension continues from the constants the search
        found, not the refitted ones, so a run that only succeeded through the refit goes on. A
        finished extension is refitted and scored on the test split as in ``evaluate_approach``.
        When the run ends, the checkpoint is compacted into one file.

        The checkpoint must come from this dataset (the same settings apart from the limits). The
        approach is not checked, so pass the run's approach.

        Args:
            approach: The approach of the run, which must implement the step interface (see
                [supports_steps][SRToolkit.approaches.approach.Approach.supports_steps]).
            checkpoint: The run's checkpoint.
            budget: The new budget of the whole run, what it already used included, as for
                [Dataset][SRToolkit.dataset.dataset.Dataset]. It replaces all limits of the last one,
                so an ``int`` also drops e.g. a time limit; ``None`` (default) keeps the last one.
            success_threshold: The new threshold; ``None`` (default) keeps the last one.
            callbacks: A [Callback][SRToolkit.evaluation.callbacks.Callback], a list of them,
                or a [CallbackDispatcher][SRToolkit.evaluation.callbacks.CallbackDispatcher];
                ``None`` for none (the run's earlier callbacks are not reused). Give them in the
                run's order, so they get their saved states.
            top_k: As for [get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results].
            keep_all_models: As for ``get_results``.
            snapshot_interval: As for [Evaluator][SRToolkit.evaluation.evaluator.Evaluator].
                Default ``300.0``.
            adaptation_path: For ``adaptation_scope="once"``: the state file passed to
                [adapt_or_load][SRToolkit.dataset.dataset.Dataset.adapt_or_load].
            adaptation_seed: For ``adaptation_scope="once"``: the seed to adapt with if no state is
                loaded, e.g. that of the first experiment of the run's ``evaluate_approach`` call.
                ``None`` (default): the run's seed.

        Returns:
            A new ``Results`` with one entry, the run's
            [EvalResult][SRToolkit.utils.types.EvalResult], which refers to the checkpoint; its
            ``stop_reason`` is ``"interrupted"`` after Ctrl-C or SIGTERM (with a ``UserWarning``).

        Raises:
            TypeError: If ``budget`` or ``success_threshold`` has the wrong type, or a
                callback's ``to_dict`` holds a value that cannot be saved (see
                [serialization][SRToolkit.utils.serialization]). Nothing is changed.
            ValueError: If an ``int`` ``budget`` is not positive, or a new limit is below what the run
                used; if ``keep_all_models`` is ``False`` and ``top_k <= 0``; if the approach does not
                support snapshots; or if the file is not a checkpoint, or is of a run with other
                settings than this dataset's (the message names them). Nothing is changed.
            FileNotFoundError: If no file exists at ``checkpoint``.

        See Also:
            - [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach]: start the
              run, with ``keep_checkpoint=True``.

        Examples:
            >>> import tempfile
            >>> from SRToolkit.approaches import ProGED
            >>> dataset = Dataset(np.array([[1.0], [2.0], [3.0]]), SymbolLibrary.default_symbols(1),
            ...                      y=np.array([2.0, 4.0, 6.0]), budget=5, success_threshold=-1, seed=0)
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     first = dataset.evaluate_approach(ProGED(), checkpoint_dir=tmpdir, keep_checkpoint=True,
            ...                                       verbose=False)
            ...     extended = dataset.extend_run(ProGED(), first[0].checkpoint["path"], budget=10)
            >>> extended[0].evaluation_calls, extended[0].extended
            (10, True)

        Notes:
            The checkpoint is extended in place, so copy it first if you need the original file.
            The results of the original run do not change.
        """
        _check_adaptation_scope(approach)
        new_budget = None if budget is None else _as_budget(budget)
        if isinstance(success_threshold, bool) or not isinstance(success_threshold, (numbers.Real, type(None))):
            raise TypeError(
                "[Dataset.extend_run] success_threshold must be a real number or None, got "
                f"{type(success_threshold).__name__}."
            )
        if not keep_all_models and top_k <= 0:
            raise ValueError(f"[Dataset.extend_run] keep_all_models=False needs top_k >= 1, got {top_k}.")
        if not approach.supports_steps:
            raise ValueError(
                f"[Dataset.extend_run] {approach.name} cannot continue from a snapshot, so its runs cannot be extended."
            )
        callbacks = _as_dispatcher(callbacks)
        # Raises TypeError for a config that cannot be saved, before anything is changed.
        configs = to_json_safe(
            [cb.to_dict() for cb in (callbacks.get_callbacks() if callbacks is not None else [])], "callbacks"
        )
        store = ModelStore(checkpoint, "read")
        try:
            seed = store.get_header("seed")
            last = from_json_safe(store.get_header("limits"))[-1]
            saved = store.get_header("fingerprint", {})
            used = {**store.counts, "time": store.get_header("wall_time") or 0.0}
        finally:
            store.close()
        last_budget = Budget.from_dict(last["budget"])
        if new_budget is None:
            new_budget = last_budget
        for name, limit in new_budget.to_dict().items():
            # A limit the run already had may be exceeded, e.g. a time limit by the last evaluation.
            if limit is not None and limit < used[name] and limit != getattr(last_budget, name):
                raise ValueError(
                    f"[Dataset.extend_run] budget: {name}={limit:.10g} is below the {used[name]:.10g} the run used; "
                    "an extension does not shorten a run."
                )
        # A copy of this dataset with the new limits builds the run's evaluators.
        dataset = copy.copy(self)
        dataset.budget = new_budget
        dataset.success_threshold = last["success_threshold"] if success_threshold is None else float(success_threshold)
        probe = dataset.create_evaluator(seed=seed)
        fingerprint = probe._fingerprint()
        probe.close()
        changed = _fingerprint_changes(saved, fingerprint, ignore=_LIMIT_KEYS)
        if changed:
            raise ValueError(
                f"[Dataset.extend_run] {os.fspath(checkpoint)!r} is of a run with other settings than this "
                f"dataset's: {', '.join(changed)}."
            )

        if approach.adaptation_scope == "once":
            self.adapt_or_load(approach, adaptation_path, seed=seed if adaptation_seed is None else adaptation_seed)
        elif approach.adaptation_scope == "experiment":
            approach.adapt(self.X, self.background_knowledge, self.required_constraints, seed=seed)

        # An extension that changes nothing is a plain resume: no new segment, and a finished run
        # stays finished. A segment without recorded callbacks (it made no call) matches any.
        unchanged = (last["budget"], last["success_threshold"]) == (
            probe.budget.to_dict(),
            probe.success_threshold,
        ) and (last["callbacks"] is None or to_json_safe(last["callbacks"], "callbacks") == configs)
        if not unchanged:
            # Reopen the run with the new limits: the new fingerprint, a limit segment starting at the
            # snapshot, and no stop reason, so the resume below rewinds it to the snapshot.
            store = ModelStore(checkpoint, "resume")
            try:
                limits = from_json_safe(store.get_header("limits"))
                limits.append(
                    {
                        "calls": 0 if store.snapshot is None else store.snapshot.num_calls,
                        "budget": probe.budget.to_dict(),
                        "success_threshold": probe.success_threshold,
                        "callbacks": None,  # recorded at the first evaluation, as for a new run
                        "previous_stop_reason": store.get_header("stop_reason"),
                    }
                )
                store.set_header("fingerprint", fingerprint)
                store.set_header("limits", to_json_safe(limits, "limits"))
                store.set_header("stop_reason", None)
                store.commit()
            finally:
                store.close()
        evaluator = dataset.create_evaluator(
            seed=seed, checkpoint=checkpoint, resume=True, snapshot_interval=snapshot_interval
        )
        event = ExperimentEvent(
            dataset_name=self.dataset_name,
            approach_name=approach.name,
            success_threshold=evaluator.success_threshold,
            budget=evaluator.budget,
            seed=seed,
        )
        try:
            evaluator._experiment_id = f"{self.dataset_name}_{approach.name}_{seed}"
            evaluator.register_callbacks(callbacks)
            if callbacks is not None:
                callbacks.on_experiment_start(event)
            with evaluator.stop_on_signals():
                approach.run(evaluator, seed)
            results = evaluator.get_results(approach.name, top_k, keep_all_models=keep_all_models)
            reference = _checkpoint_reference(evaluator._store, checkpoint)
            interrupted = evaluator.stop_reason == "interrupted"
            if not interrupted:
                self._refit_and_score(results, seed, evaluator)
        finally:
            evaluator.close()
        if not interrupted:
            _compact_checkpoint(checkpoint)
        result = results.results[-1]
        result.checkpoint = reference
        if callbacks is not None:
            callbacks.on_experiment_end(event, result)
        if interrupted:
            warnings.warn(
                f"[Dataset.extend_run] The run was interrupted; its checkpoint is kept at {checkpoint}. Call "
                "extend_run again to continue it.",
                UserWarning,
            )
        return results

    def adapt_or_load(self, approach: Approach, path: str | None, force: bool = False, seed: int | None = None) -> None:
        """Adapt ``approach`` to this dataset, or load its saved adapted state.

        If ``path`` names an existing file and ``force`` is off, the state is loaded from it with
        [load_adapted_state][SRToolkit.approaches.approach.Approach.load_adapted_state] (it is
        not checked against this dataset). Otherwise the approach runs
        [adapt][SRToolkit.approaches.approach.Approach.adapt] on ``X``, ``background_knowledge``
        and ``required_constraints`` and, if ``path`` is set, saves the state there with
        [save_adapted_state][SRToolkit.approaches.approach.Approach.save_adapted_state],
        creating its parent directories. The file is written atomically, so parallel jobs never
        load a half-written one.

        Args:
            approach: The approach to adapt.
            path: File the adapted state is loaded from or saved to; ``None`` adapts without saving.
            force: Adapt and overwrite the file even if it exists.
            seed: Passed to ``adapt``; not used when the state is loaded.

        Raises:
            NotImplementedError: If ``path`` is set and the approach does not implement
                ``load_adapted_state`` or ``save_adapted_state`` (whichever is needed).
        """
        if path is not None and not force and os.path.exists(path):
            approach.load_adapted_state(path)
            return
        approach.adapt(self.X, self.background_knowledge, self.required_constraints, seed=seed)
        if path is not None:
            dir_name = os.path.dirname(path)
            if dir_name:
                os.makedirs(dir_name, exist_ok=True)
            # The temporary name keeps the extension, since e.g. np.save appends one otherwise.
            root, ext = os.path.splitext(path)
            tmp_path = f"{root}.tmp{os.getpid()}{ext}"
            try:
                approach.save_adapted_state(tmp_path)
                os.replace(tmp_path, path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    def create_evaluator(
        self,
        metadata: dict[str, Any] | None = None,
        seed: int | None = None,
        checkpoint: str | os.PathLike | None = None,
        resume: bool = False,
        snapshot_interval: float | None = 300.0,
    ) -> Evaluator:
        """Create an [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] for this dataset.

        The evaluator gets the data, objective, ``settings`` and background knowledge of this
        dataset, so its ``describe()`` and ``priors()`` equal this dataset's. Its
        ``evaluator.ranking_seed`` is:

        - the one in ``settings``, if set;
        - otherwise unset if ``ranking_resample``, so the ranking uses the evaluator's seed;
        - otherwise the dataset seed (``0`` if ``None``), so every run is scored by the same
          objective (the same BED points and the same starting point for each fit).

        To score the test split as the search did, use
        [holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric].

        Args:
            metadata: Metadata to attach to the evaluator, to which ``dataset_name`` and
                ``dataset_metadata`` are added; the dict passed in is not changed.
            seed: Seed of the evaluator; ``None`` uses the dataset seed.
            checkpoint: The evaluator's checkpoint file; ``None`` (default) keeps its models in
                memory.
            resume: Continue the run saved in ``checkpoint``. Default ``False``.
            snapshot_interval: Seconds between the evaluator's snapshots; ``None``: only when the
                approach's step loop ends. Default ``300.0``.

        Returns:
            The configured evaluator.

        Raises:
            ValueError: If the ranking rejects the dataset (e.g. RMSE with neither ``y`` nor
                ``ground_truth``), ``snapshot_interval`` is not positive, or as for
                [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] with ``resume=True``.
            ImportError: If an import-path ``ranking_function``, or the ``estimator_class`` of a refit
                step, cannot be imported.
            TypeError: If the ``estimator_class`` of a refit step is not a ``ParameterEstimator``.
            FileExistsError: As for ``Evaluator`` with a ``checkpoint``.
            FileNotFoundError: As for ``Evaluator`` with ``resume=True``.

        See Also:
            - [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach]: run an
              approach with a fresh evaluator per experiment.

        Examples:
            >>> X = np.array([[1, 2], [3, 4], [5, 6]])
            >>> dataset = Dataset(X, SymbolLibrary.default_symbols(2), y=np.array([3, 7, 11]))
            >>> float(dataset.create_evaluator().evaluate_expr(["X_1", "+", "X_0"]).error)  # doctest: +ELLIPSIS
            0.0...
        """
        if self.settings.refit.enabled and self.y is not None:
            # Import the refit's estimators now: a wrong path would otherwise show only after the run.
            for step in self.settings.refit._steps():
                estimator_class(step["settings"].estimation.estimator_class)
        metadata = dict(metadata or {})
        if self.dataset_metadata is not None:
            metadata["dataset_metadata"] = self.dataset_metadata
        metadata["dataset_name"] = self.dataset_name

        # The limits are already in required_constraints; -1 adds none of the evaluator's own.
        evaluator = {"max_constants": -1, "max_expr_length": -1, **self._fixed_ranking_seed(self.settings)}
        bk = self.background_knowledge
        return Evaluator(
            X=self.X,
            y=self.y,
            budget=self.budget,
            success_threshold=self.success_threshold,
            ranking_function=self.ranking_function,
            ground_truth=self.ground_truth,
            symbol_library=self.symbol_library,
            seed=self.seed if seed is None else seed,
            metadata=metadata,
            required_constraints=self.required_constraints,
            advisory_constraints=tuple(self.background_knowledge.constraints),
            variables=self.background_knowledge.variables,
            target=self.background_knowledge.target,
            named_constants=self.background_knowledge.named_constants,
            description=self.background_knowledge.description,
            reference_grammar=self.background_knowledge.reference_grammar,
            constant_bounds=bk.constant_bounds,
            default_constant=bk.default_constant,
            samplers=None if self.samplers is None else list(self.samplers),
            settings=self.settings.replace(evaluator=evaluator),
            checkpoint=checkpoint,
            resume=resume,
            snapshot_interval=snapshot_interval,
        )

    def _fixed_ranking_seed(self, settings: Settings) -> dict[str, int]:
        # The ranking_seed every run of this dataset is scored with, as an update of settings'
        # evaluator section: the dataset seed (0 if None), unless the objective is resampled each run
        # or settings set one.
        if self.ranking_resample or settings.evaluator.ranking_seed is not None:
            return {}
        return {"ranking_seed": self.seed if self.seed is not None else 0}

    def holdout_metric(
        self,
        *,
        metric: str | None = None,
        scope: str | Sequence[str] | None = None,
        refit_constants: bool = False,
        settings: Settings | None = None,
        seed: int | None = None,
        name: str | None = None,
    ) -> HoldoutMetric:
        """Return a [HoldoutMetric][SRToolkit.evaluation.result_augmentation.HoldoutMetric] that scores the test split as the search did.

        Runs of this dataset are scored with it automatically (see
        [HoldoutSettings][SRToolkit.utils.settings.HoldoutSettings]); call it to score results
        again, e.g. with another metric or after the test split changed. Called by hand, it fits the
        constants of models that have none (e.g. from BED, not refitted) on the test split, where
        the automatic score is ``nan``. ``metric`` and ``scope`` left ``None`` take their value from
        the dataset's ``settings.holdout``. With no ``metric`` there either, the metric follows the
        dataset's ranking:

        - RMSE: ``"rmse"`` with the constants in the results (refitted after the search).
        - Any other ranking (e.g. BED): the ranking, set up on the test split's rows (so the test
          split needs ``y`` only if the ranking does).

        Args:
            metric: A built-in metric name (``"rmse"``, ``"r2"``, ``"nrmse"``, ``"mae"``,
                ``"mse"``); ``None`` takes ``settings.holdout.metric``.
            scope: ``"best"``, ``"top"``, ``"pareto"``, ``"all"`` or a list of them; ``None`` takes
                ``settings.holdout.scope`` (default ``("top", "pareto")``).
            refit_constants: Fit every model's constants on the test split instead of using
                those in the results; only with a built-in metric. The score then shows how well
                the expression's form fits the test data, not how well the model generalises.
                Default ``False``.
            settings: [Settings][SRToolkit.utils.settings.Settings] for the fits and the ranking
                setup in place of the dataset's, e.g. a larger fitting budget for
                ``refit_constants``; the dataset's ranking seed still applies unless they set one.
                ``None`` uses the dataset's.
            seed: Seed of the fits, and of the ranking setup if the ranking is resampled per run;
                ``None`` uses the dataset seed. Automatic scoring passes the run's seed: pass it
                too to reproduce that score.
            name: Key of the scores in ``augmentations``; ``None`` gives ``test_<metric>``, with
                ``_refit`` appended with ``refit_constants`` (e.g. ``test_rmse``, ``test_bed``).

        Returns:
            A ``HoldoutMetric`` named ``name``, to pass to
            [Results.augment][SRToolkit.evaluation.results.Results.augment].

        Raises:
            ValueError: If the dataset has no test split, an argument is not one of its values,
                the metric needs targets and the test split has none, or ``refit_constants`` is
                set while the metric follows a ranking other than RMSE.

        See Also:
            - [HoldoutSettings][SRToolkit.utils.settings.HoldoutSettings]: the defaults and
              automatic scoring.

        Examples:
            >>> X = np.array([[1.0], [2.0], [3.0]])
            >>> dataset = Dataset(X, SymbolLibrary.default_symbols(1), y=2 * X[:, 0],
            ...     test_X=np.array([[4.0], [5.0]]), test_y=np.array([8.0, 10.0]), budget=1)
            >>> evaluator = dataset.create_evaluator()
            >>> _ = evaluator.evaluate_expr(["C", "*", "X_0"])
            >>> results = evaluator.get_results()
            >>> results.augment(dataset.holdout_metric(metric="r2"))
            >>> round(results[0].augmentations["test_r2"]["best_value"], 6)
            1.0
        """
        if self.test is None:
            raise ValueError(f"[Dataset.holdout_metric] Dataset {self.dataset_name!r} has no test split.")
        given = {"metric": metric, "scope": scope}
        options = self.settings.replace(holdout={k: v for k, v in given.items() if v is not None}).holdout
        background_knowledge = self.background_knowledge
        settings = self.settings if settings is None else settings
        settings = settings.replace(evaluator=self._fixed_ranking_seed(settings))
        ranking = build_ranking(self.ranking_function)
        if options.metric is not None or type(ranking) is RMSERanking:
            scorer: str | RankingFunction = options.metric or "rmse"
            label = scorer
        else:
            # Points from the samplers or a precomputed bed_gt would not be the test split's rows.
            scorer, label = ranking, ranking.name
            background_knowledge = dataclasses.replace(background_knowledge, samplers=None)
            settings = settings.replace(bed={"bed_gt": None})
        test_y = self.test_y
        return HoldoutMetric(
            self.test if test_y is None else DataSplit({**self.test.arrays, "y": test_y}),
            metric=scorer,
            scope=options.scope,
            ground_truth=self.ground_truth,
            background_knowledge=background_knowledge,
            settings=settings,
            seed=self.seed if seed is None else seed,
            refit_constants=refit_constants,
            name=name if name is not None else f"test_{label}" + ("_refit" if refit_constants else ""),
        )

    def _check_ranking_of(self, checkpoint: str, seed: int | None) -> None:
        # Raise if the finished run was scored by another ranking (a copy from replace keeps the name, and
        # so the checkpoint path): its errors would pass for this dataset's.
        store = ModelStore(checkpoint, "read")
        try:
            saved = store.get_header("fingerprint", {})
        finally:
            store.close()
        evaluator = self.create_evaluator(seed=seed)
        current = evaluator._fingerprint()
        evaluator.close()
        if saved.get("ranking_function") != current["ranking_function"]:
            raise ValueError(
                f"[Dataset] {checkpoint!r} is of a run scored by another ranking, or with other ranking settings, than "
                f"this dataset's ({self.ranking_function!r}); use another folder for the checkpoints and results."
            )

    def _refit_and_score(
        self, results: Results, seed: int | None, evaluator: Evaluator | None, checkpoint: str | None = None
    ) -> None:
        # Refit the last result of a finished run as settings.refit says, if there are targets, then
        # score it on the test split, if there is one, as settings.holdout says. A failure of either
        # must not lose the finished run. Without its evaluator, the run is opened from its checkpoint.
        result = results.results[-1]
        if self.settings.refit.enabled and self.y is not None:
            opened = None
            try:
                if evaluator is None:
                    # With the limits of the run, which may differ from the dataset's (e.g. after an extension).
                    dataset = copy.copy(self)
                    limits = result.limits[-1]
                    dataset.budget = Budget.from_dict(limits["budget"])
                    dataset.success_threshold = limits["success_threshold"]
                    evaluator = opened = dataset.create_evaluator(seed=seed, checkpoint=checkpoint, resume=True)
                for step in self.settings.refit._steps():
                    refit = Refit(
                        (self.X, self.y),
                        # Refitting the rest of a successful run would take long and not change the success. Not
                        # for a ranking that fits no constants: a test metric may need those of every model.
                        scope="best"
                        if result.success and evaluator.ranking.needs_targets
                        else self.settings.refit.scope,
                        expressions=step["expressions"],
                        background_knowledge=self.background_knowledge,
                        settings=step["settings"].replace(evaluator={"backend": self.settings.evaluator.backend}),
                    )
                    refitted = refit._refit(result)
                    result._replace_models(
                        [
                            evaluator.reevaluate(
                                Expression(model.expr, self.symbol_library, model.free_constants), entry["parameters"]
                            )
                            for model, entry in refitted
                            if entry["improved"]
                        ]
                    )
                    if refitted and not refit._estimator.deterministic:
                        result.deterministic = False
            except Exception as e:
                warnings.warn(f"[Dataset] The run on {self.dataset_name!r} is not fully refitted: {e}", UserWarning)
            finally:
                if opened is not None:
                    opened.close()
        if self.test is None or not self.settings.holdout.enabled:
            return
        # E.g. a metric that needs targets on a test split without y, or scope "all" on a result that
        # keeps only its top models.
        try:
            metric = self.holdout_metric(seed=seed)
            metric._fits_missing_constants = False
            metric.write_results(result)
        except Exception as e:
            warnings.warn(f"[Dataset] The test split of {self.dataset_name!r} is not scored: {e}", UserWarning)

    def describe(self) -> str:
        """Return the task as text for people and LLM prompts, without the answer.

        An evaluator from ``create_evaluator`` gives the same text with
        [Evaluator.describe][SRToolkit.evaluation.evaluator.Evaluator.describe].

        Returns:
            [BackgroundKnowledge.describe][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.describe]
            with ``required_constraints`` listed as enforced. Unlike ``str(dataset)``, it has no
            answer or success threshold.

        See Also:
            - [priors][SRToolkit.dataset.dataset.Dataset.priors]: the constraints as records.
        """
        return self.background_knowledge.describe(self.required_constraints)

    def priors(self) -> dict[str, list[dict[str, Any]]]:
        """Return the constraints as records, the structured form of ``describe``.

        An evaluator from ``create_evaluator`` gives the same with
        [Evaluator.priors][SRToolkit.evaluation.evaluator.Evaluator.priors].

        Returns:
            ``{"required": [...], "advisory": [...]}``: the
            [summary][SRToolkit.utils.expression_constraints.ExpressionConstraint.summary] of each
            required constraint and
            [BackgroundKnowledge.priors][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.priors],
            each in order.

        See Also:
            - [describe][SRToolkit.dataset.dataset.Dataset.describe]: the same task as text.
        """
        return {
            "required": [c.summary() for c in self.required_constraints],
            "advisory": self.background_knowledge.priors(),
        }

    def __str__(self) -> str:
        """Return a description of the dataset, including the answer.

        It gives [original_equation][SRToolkit.dataset.dataset.Dataset.original_equation], the
        ranking, the success threshold (or that the ranking's default is used), the non-default
        settings, then
        [describe][SRToolkit.dataset.dataset.Dataset.describe], and points to ``dataset_metadata``
        if the dataset has any. Use ``describe`` for prompts.

        Returns:
            The multi-line description.
        """
        equation = self.original_equation
        text = "" if equation is None else f"Dataset for target expression {equation}.\n"
        # Each ranking describes itself (and its success rule); no setup() is needed for that.
        text += build_ranking(self.ranking_function).describe(self.success_threshold)
        if not text.endswith("\n"):
            text += "\n"
        if self.success_threshold is None:
            text += "Success is judged by the default threshold of the ranking.\n"
        changed = [
            f"{section}.{key}={value}"
            for section, fields in self.settings.to_dict()["sections"].items()
            for key, value in fields.items()
            if key != "section_class"
        ]
        if changed:
            text += f"Non-default settings: {', '.join(changed)}.\n"
        text += self.describe()
        if self.dataset_metadata:
            text += "\nSee dataset.dataset_metadata for the citation and other metadata."
        return text

    def _check_samplers(
        self,
        samplers: Sequence[Sampler | tuple[float, float]] | Mapping[str, Sampler | tuple[float, float]],
        context: str,
        argument: str = "samplers",
    ) -> tuple[Sampler, ...]:
        """Return ``samplers`` checked and ordered as the background knowledge stores them.

        Errors name ``context`` and the ``argument`` the samplers were given as.
        """
        try:
            ordered = dataclasses.replace(self._background_knowledge, samplers=samplers).samplers
        except (TypeError, ValueError) as e:
            raise type(e)(f"[{context}] {argument!r} is invalid: {e}") from None
        return cast(tuple[Sampler, ...], ordered)

    def resample(
        self,
        n: int,
        seed: int | None = None,
        samplers: Sequence[Sampler | tuple[float, float]] | Mapping[str, Sampler | tuple[float, float]] | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Draw new data from the samplers without changing the dataset.

        ``y`` is computed from ``ground_truth`` if the ranking needs targets (``"rmse"``, not ``"bed"``);
        rows where it is not finite or ``|y|`` is above 3.4e38 (the ``float32`` maximum) are redrawn.

        Args:
            n: Number of rows, at least 1.
            seed: Seed of a local random generator, so the same seed gives the same data. ``None``
                gives different data each time. NumPy's global random state is never touched.
            samplers: Draw from these instead of the dataset's samplers (e.g. a wider range for
                extrapolation), given as for ``Dataset``; ``None`` uses the dataset's.

        Returns:
            ``(X, y)`` with ``y`` of shape ``(n,)`` if the ranking needs targets, otherwise ``X`` of
            shape ``(n, n_variables)``.

        Raises:
            ValueError: If ``n < 1``, there are no samplers, ``samplers`` is invalid, or ``y`` is
                needed and cannot be computed (no ground truth, a free constant without a fixed
                value, or almost every row would be redrawn).
            TypeError: If ``samplers`` holds something other than samplers or pairs, or as for
                [create_evaluator][SRToolkit.dataset.dataset.Dataset.create_evaluator] with an
                import-path ``ranking_function``.
            ImportError: As for ``create_evaluator``.

        See Also:
            - [resample_test][SRToolkit.dataset.dataset.Dataset.resample_test]: a copy of the
              dataset with a new test split.
            - [resample_inplace][SRToolkit.dataset.dataset.Dataset.resample_inplace]: replace the
              dataset's data instead.
        """
        if n < 1:
            raise ValueError(f"[Dataset.resample] n must be at least 1, got {n}.")
        ordered = self.samplers if samplers is None else self._check_samplers(samplers, "Dataset.resample")
        if ordered is None:
            raise ValueError(
                f"[Dataset.resample] Dataset '{self.dataset_name}' has no samplers defined. "
                "Provide samplers when constructing the dataset, or pass them to this call."
            )
        rng = np.random.default_rng(seed)
        if not build_ranking(self.ranking_function).needs_targets:
            return _sample_inputs(ordered, n, rng)
        if self.ground_truth is None:
            raise ValueError(f"[Dataset.resample] Dataset '{self.dataset_name}' has no ground truth to compute y from.")

        context = f"[Dataset.resample] Dataset '{self.dataset_name}'"
        f, parameters = compile_expr(self.ground_truth), _ground_truth_parameters(self.ground_truth, context)
        return _sample_finite(ordered, n, lambda X: f(X, parameters), context, rng)

    def resample_inplace(self, n: int, seed: int | None = None) -> "Dataset":
        """Replace ``X`` and ``y`` with data from [resample][SRToolkit.dataset.dataset.Dataset.resample].

        ``y`` becomes ``None`` if the ranking does not need targets. ``data_source`` becomes
        ``SampleSource(n, seed)``, or ``None`` if ``seed`` is ``None`` (so ``to_dict`` saves the
        arrays).

        Args:
            n: Number of rows.
            seed: As for ``resample``.

        Returns:
            ``self``.

        Raises:
            ValueError: If the dataset has noise (a copy from
                [with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]): new data would be
                clean, so resample the clean dataset and add noise again. Otherwise as for
                ``resample``.
            TypeError: As for ``resample``.
            ImportError: As for ``resample``.

        See Also:
            - [resample][SRToolkit.dataset.dataset.Dataset.resample]: draw data without changing
              the dataset.
        """
        if "noise" in (self.dataset_metadata or {}):
            raise ValueError(
                f"[Dataset.resample_inplace] Dataset '{self.dataset_name}' has noise, and new data would be clean. "
                "Resample the clean dataset, then call with_noise again."
            )
        result = self.resample(n, seed=seed)
        if isinstance(result, tuple):
            self.X, self.y = result
        else:
            self.X, self.y = result, None
        self.data_source = None if seed is None else SampleSource(n_samples=n, seed=seed)
        return self

    def resample_test(
        self,
        n: int | None = None,
        *,
        samplers: Sequence[Sampler | tuple[float, float]] | Mapping[str, Sampler | tuple[float, float]] | None = None,
        seed: int | None = None,
        dataset_name: str | None = None,
    ) -> "Dataset":
        """Return a copy of the dataset with a new test split drawn from the samplers.

        The test split (replacing the current one, if any) is drawn as by
        [resample][SRToolkit.dataset.dataset.Dataset.resample], so it has ``y`` only if the ranking
        needs targets. This dataset is not changed and nothing is written to disk. Saving the copy
        with ``to_dict`` stores its train (and aux) data under the new name, and its test data too
        unless ``seed`` is set (then it is regenerated on load).

        Args:
            n: Rows of the test split; ``None``: as many as the current test split.
            samplers: Draw from these instead of the dataset's samplers, e.g. a wider range for an
                extrapolation test: one sampler or ``(low, high)`` pair per variable, as for
                ``Dataset``.
            seed: As for ``resample``.
            dataset_name: Name of the copy, also its key in the data cache and in experiment
                results; ``None``: ``"<name>_test_<hash>"``, the hash identifying the copy's data
                (all its splits: the same data gives the same name).

        Returns:
            The copy.

        Raises:
            ValueError: If ``n`` is ``None`` and the dataset has no test split, or as for ``resample``.
            TypeError: As for ``resample``.
            ImportError: As for ``resample``.

        See Also:
            - [resample][SRToolkit.dataset.dataset.Dataset.resample]: draw data without making a
              dataset.
            - [from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers]: build a dataset
              whose test split comes from other samplers (``test_samplers``).

        Examples:
            >>> ds = Dataset.from_samplers(["X_0", "+", "X_1"], [(0, 5), (0, 5)],
            ...     n_samples=100, seed=0, n_test=20, dataset_name="sum")
            >>> wide = ds.resample_test(samplers=[(5, 10), (5, 10)], seed=1)
            >>> wide.test.X.shape, wide.dataset_name.startswith("sum_test_")
            ((20, 2), True)
        """
        if n is None:
            if self.test is None:
                raise ValueError(
                    f"[Dataset.resample_test] Dataset '{self.dataset_name}' has no test split; give the number of rows n."
                )
            n = len(self.test.X)
        own = None if samplers is None else self._check_samplers(samplers, "Dataset.resample_test")
        drawn = self.resample(n, seed=seed, samplers=own)
        arrays = {"X": drawn[0], "y": drawn[1]} if isinstance(drawn, tuple) else {"X": drawn}
        source = None if seed is None else SampleSource(n_samples=n, seed=seed, samplers=own)

        dataset = copy.copy(self)
        # The other splits' sources would regenerate them under this dataset's name (a UrlSource
        # has no file for the copy's name), so the copy keeps their arrays only.
        dataset._train = DataSplit(dict(self._train.arrays))
        dataset.aux_data = {key: DataSplit(dict(split.arrays)) for key, split in self.aux_data.items()}
        dataset.test = DataSplit(arrays, data_source=source)
        dataset.dataset_name = (
            f"{self.dataset_name}_test_{_data_hash(dataset)}" if dataset_name is None else dataset_name
        )
        return dataset

    def replace(
        self,
        *,
        ranking_function: str = _KEEP,
        success_threshold: float | None = _KEEP,
        budget: Budget | int | None = _KEEP,
        settings: Settings = _KEEP,
    ) -> "Dataset":
        """Return a copy with another ranking, success threshold, budget or settings.

        Use it e.g. to rank a benchmark dataset by BED. Arguments left out keep this dataset's
        values, and the copy has the same data and name. This dataset is not changed.

        Args:
            ranking_function: As for ``Dataset``. A different ranking resets ``success_threshold``
                to its default unless you give one, since the errors of two rankings are not
                comparable.
            success_threshold: As for ``Dataset``; ``None`` for the ranking's default.
            budget: As for ``Dataset``; ``None`` for no limit.
            settings: Replaces all settings; to change only some, pass
                ``dataset.settings.replace(...)``.

        Returns:
            The copy.

        Raises:
            ValueError: If ``ranking_function`` is unknown or needs targets or a ground truth this
                dataset does not have, or ``budget`` or ``settings`` is invalid for a ``Dataset``.
            TypeError: If an argument has the wrong type.
            ImportError: If an import-path ``ranking_function`` cannot be imported.

        See Also:
            - [Settings.replace][SRToolkit.utils.settings.Settings.replace]: change some settings.
            - [with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]: a copy with noisy targets.
            - [resample_test][SRToolkit.dataset.dataset.Dataset.resample_test]: a copy with a new
              test split.

        Examples:
            >>> ds = Dataset.from_samplers(["X_0", "+", "X_1"], [(0, 5), (0, 5)], n_samples=100, seed=0,
            ...     success_threshold=1e-9)
            >>> bed = ds.replace(ranking_function="bed", budget=1000)
            >>> bed.ranking_function, bed.success_threshold, ds.success_threshold
            ('bed', None, 1e-09)
        """
        dataset = copy.copy(self)
        # Changes of the copy's splits (setters, refresh) and dicts must not reach this dataset.
        dataset._train = dataclasses.replace(self._train, arrays=dict(self._train.arrays))
        if self.test is not None:
            dataset.test = dataclasses.replace(self.test, arrays=dict(self.test.arrays))
        dataset.aux_data = {
            key: dataclasses.replace(split, arrays=dict(split.arrays)) for key, split in self.aux_data.items()
        }
        dataset.dataset_metadata = copy.copy(self.dataset_metadata)
        try:
            if ranking_function is not _KEEP:
                ranking = build_ranking(ranking_function)
                if ranking.needs_ground_truth and self.ground_truth is None:
                    raise ValueError(f"ranking '{ranking_function}' needs a ground truth.")
                if ranking.needs_targets and self.ground_truth is None and "y" not in self._train.arrays:
                    raise ValueError(f"ranking '{ranking_function}' needs targets y or a ground truth.")
                if type(ranking) is not type(build_ranking(self.ranking_function)):
                    dataset.success_threshold = None
                dataset.ranking_function = ranking_function
            if success_threshold is not _KEEP:
                if isinstance(success_threshold, bool) or not isinstance(success_threshold, (numbers.Real, type(None))):
                    raise TypeError(
                        f"success_threshold must be a real number or None, got {type(success_threshold).__name__}."
                    )
                dataset.success_threshold = None if success_threshold is None else float(success_threshold)
            if budget is not _KEEP:
                dataset.budget = budget
            if settings is not _KEEP:
                _check_settings(settings)
                dataset.settings = settings
        except (TypeError, ValueError) as e:
            raise type(e)(f"[Dataset.replace] {e}") from None
        return dataset

    def with_noise(
        self,
        level: float,
        *,
        kind: str = "gaussian",
        seed: int | None = None,
        dataset_name: str | None = None,
    ) -> "Dataset":
        """Return a copy of the dataset with noise added to the targets ``y`` the search runs on.

        The noise has standard deviation ``level * std(y)``, so a level means the same
        signal-to-noise ratio on every dataset (a constant ``y`` gets none). ``X``, the test split and the aux splits are
        unchanged, so test scores stay on clean data. A dataset with only a ground truth gets ``y``
        computed from it first. This dataset is not changed and nothing is written to disk. The
        copy's ``dataset_metadata`` gets a ``"noise"`` entry ``{"base", "level", "kind", "seed"}``,
        which reaches each run's results. Saving the copy works as for
        [resample_test][SRToolkit.dataset.dataset.Dataset.resample_test]; with a ``seed``, its
        noisy ``y`` is regenerated on load instead of stored.

        The success threshold is not changed: RMSE's default ``1e-7`` is out of reach on noisy
        ``y``, so set one near the noise level, or judge success on the clean test split (scored
        after each run, see [holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]).

        Args:
            level: Noise standard deviation relative to that of ``y``; finite, ``>= 0`` (e.g.
                ``0.01``; ``0`` gives a clean, renamed copy).
            kind: ``"gaussian"``, ``"uniform"`` or ``"laplace"``, each with the same standard
                deviation; or ``"srbench"``: Gaussian with standard deviation
                ``level * sqrt(mean(y**2))``, as SRBench adds target noise, for levels comparable
                with SRBench's.
            seed: Seed of a local random generator, so the same seed gives the same noise.
                ``None`` gives different noise each time.
            dataset_name: Name of the copy, also its key in the data cache and in experiment
                results; ``None``: ``"<name>_noise<level>_<hash>"``, with ``level`` formatted as
                ``:g`` (e.g. ``0.01``) and the hash identifying the copy's data (so two unseeded
                copies get different names).

        Returns:
            The copy; everything but ``y``, the name, the metadata and the splits' sources is as
            in this dataset (ranking, threshold, ground truth, ...).

        Raises:
            ValueError: If ``level`` is negative or not finite, ``kind`` is unknown, the ranking
                does not use ``y`` (e.g. ``"bed"``), or ``y`` is missing and cannot be computed or
                has values that are not finite.
            TypeError: If ``level`` is not a real number, or as for
                [create_evaluator][SRToolkit.dataset.dataset.Dataset.create_evaluator] with an
                import-path ``ranking_function``.
            ImportError: As for ``create_evaluator``.

        See Also:
            - [resample_test][SRToolkit.dataset.dataset.Dataset.resample_test]: a copy with a new
              (clean) test split; the copy's ``resample_inplace`` raises, so resample the clean
              dataset instead.
            - [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]: runs every
              dataset at several noise levels (``noise_levels``).

        Examples:
            >>> ds = Dataset.from_samplers(["X_0", "+", "X_1"], [(0, 5), (0, 5)],
            ...     n_samples=100, seed=0, dataset_name="sum")
            >>> noisy = ds.with_noise(0.01, seed=1)
            >>> noisy.dataset_name.startswith("sum_noise0.01_"), bool((noisy.X == ds.X).all())
            (True, True)
            >>> noisy.dataset_metadata["noise"]
            {'base': 'sum', 'level': 0.01, 'kind': 'gaussian', 'seed': 1}
        """
        _check_noise(level, kind, "Dataset.with_noise")
        context = f"[Dataset.with_noise] Dataset '{self.dataset_name}'"
        if not build_ranking(self.ranking_function).needs_targets:
            raise ValueError(
                f"{context}: ranking '{self.ranking_function}' does not use the targets y, so noise on them changes nothing."
            )
        y = self.y
        if y is None:
            raise ValueError(f"{context} has neither y nor a ground truth to compute y from.")
        if not np.isfinite(y).all():
            raise ValueError(f"{context}: y has values that are not finite, so the noise scale is undefined.")
        source = None
        if seed is not None and self.data_source is not None and "y" in self._train.arrays:
            source = NoisySource(self.data_source, self.dataset_name, level, kind=kind, seed=seed)

        dataset = copy.copy(self)
        dataset._train = DataSplit(
            {**self._train.arrays, "y": _add_noise(y, level, kind, np.random.default_rng(seed))}, data_source=source
        )
        # As in resample_test, the other splits' sources would regenerate them under the copy's name.
        if self.test is not None:
            dataset.test = DataSplit(dict(self.test.arrays))
        dataset.aux_data = {key: DataSplit(dict(split.arrays)) for key, split in self.aux_data.items()}
        noise = {"base": self.dataset_name, "level": float(level), "kind": kind, "seed": seed}
        dataset.dataset_metadata = {**(self.dataset_metadata or {}), "noise": noise}
        dataset.dataset_name = (
            f"{self.dataset_name}_noise{level:g}_{_data_hash(dataset)}" if dataset_name is None else dataset_name
        )
        return dataset

    def _persist_to_cache(self, context: str, include_sourced: bool = True) -> None:
        """Write source-less splits missing from the cache, after checking all (sourced ones if ``include_sourced``).

        Raises:
            ValueError: If the cache holds other data for a checked split (``context`` prefixes the
                message); nothing is written then.
        """
        assert self.benchmark is not None and self.version is not None, (
            "_persist_to_cache requires benchmark/version to be set; the caller must validate this."
        )
        to_write = []
        for key, split in self._splits():
            if split.data_source is not None and not include_sourced:
                continue
            held = data_cache._holds(self.benchmark, self.version, key, split.arrays, context)
            if not held and split.data_source is None:
                to_write.append((key, split))
        for key, split in to_write:
            cache_path = data_cache.dataset_path(self.benchmark, self.version, key)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(str(cache_path), **split.arrays)  # type: ignore[arg-type]

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary of this dataset's configuration (format 6).

        Arrays are not embedded but live in the [data cache][SRToolkit.dataset.data_cache]: this call
        writes there every split without a ``data_source`` that is not cached yet, so the result
        reloads with [from_dict][SRToolkit.dataset.dataset.Dataset.from_dict]. It never replaces
        cached data: every split already in the cache, with or without a source, is compared with
        it first, and if the cache holds other data (other arrays, dtypes or values, e.g. another
        dataset's, or this one's before its data changed), it raises and writes nothing.

        Returns:
            The format 6 dictionary: the arguments, the background knowledge, the required
            constraints (limits included), the settings and where each split's data comes from.

        Raises:
            ValueError: If ``benchmark`` or ``version`` is ``None``, or the data cache holds other
                data for a split (see above); rename the dataset, or delete the cached data with
                [data_cache.remove][SRToolkit.dataset.data_cache.remove] if it may be replaced.

        See Also:
            - [from_dict][SRToolkit.dataset.dataset.Dataset.from_dict]: load it back.
            - [refresh][SRToolkit.dataset.dataset.Dataset.refresh]: regenerate and overwrite
              source-backed data.
            - [share.save][SRToolkit.share.save]: save datasets with their data to one archive.

        Examples:
            >>> X = np.array([[1, 2], [3, 4], [5, 6]])
            >>> dataset = Dataset(X, SymbolLibrary.default_symbols(2), y=np.array([3, 7, 11]),
            ...     benchmark="test", version="1.0.0")
            >>> dataset.to_dict()["format_version"]
            6
        """
        if self.benchmark is None:
            raise ValueError("[Dataset.to_dict] 'benchmark' is None. Set self.benchmark before serialising.")
        if self.version is None:
            raise ValueError("[Dataset.to_dict] 'version' is None. Set self.version before serialising.")
        config = self._config()
        self._persist_to_cache("Dataset.to_dict")
        return config

    def _config(self) -> dict:
        """Return the configuration ``to_dict`` returns, without writing to the data cache."""

        # The test and aux splits: which arrays each holds and where it comes from (the train split's
        # are carried top-level). A SampleSource regenerates y only if arrays lists it, so that a copy
        # with another ranking writes the same files.
        def split_entry(split: DataSplit) -> dict:
            return {
                "arrays": list(split.arrays.keys()),
                "data_source": split.data_source.to_dict() if split.data_source is not None else None,
            }

        return {
            "format_version": 6,
            "dataset_name": self.dataset_name,
            "benchmark": self.benchmark,
            "version": self.version,
            "ranking_function": self.ranking_function,
            "budget": self.budget.to_dict(),
            "success_threshold": self.success_threshold,
            "original_equation": self._original_equation,
            "seed": self.seed,
            "dataset_metadata": self.dataset_metadata,
            "settings": self.settings.to_dict(),
            "ranking_resample": self.ranking_resample,
            "ground_truth": None if self.ground_truth is None else list(self.ground_truth.tokens),
            "ground_truth_constants": (
                None if self.ground_truth_constants is None else [c.to_dict() for c in self.ground_truth_constants]
            ),
            "arrays": list(self._train.arrays.keys()),
            "data_source": self.data_source.to_dict() if self.data_source is not None else None,
            "test": split_entry(self.test) if self.test is not None else None,
            "aux": {key: split_entry(split) for key, split in self.aux_data.items()},
            "background_knowledge": self.background_knowledge.to_dict(),
            "required_constraints": [c.to_dict() for c in self.required_constraints],
        }

    @classmethod
    def from_dict(cls, d: dict | str | Path) -> "Dataset":
        """Load a dataset from its dictionary representation or a JSON file.

        Arrays come from the data cache, or are generated from their ``data_source``. Formats 2–5
        of earlier releases are also read. For ``d = ds.to_dict()``, ``from_dict(d).to_dict() == d``.

        Args:
            d: Output of [to_dict][SRToolkit.dataset.dataset.Dataset.to_dict], or the path of a
                JSON file holding it.

        Returns:
            The dataset.

        Raises:
            ValueError: If ``format_version`` is not 2–6, or the dictionary or the configuration it
                holds is invalid (the message names the problem).
            TypeError: As for the constructor.
            ImportError: If a saved sampler, constraint, ranking or settings section class cannot be
                imported.
            FileNotFoundError: If a split's data is not in the cache and it has no ``data_source``.

        See Also:
            - [to_dict][SRToolkit.dataset.dataset.Dataset.to_dict]: the dictionary read here.
            - [share.load][SRToolkit.share.load]: load ``.zip`` archives written by ``share.save``.

        Examples:
            >>> from SRToolkit.dataset.sampling import UniformSampling
            >>> ds = Dataset.from_samplers(["X_0", "+", "X_1"], [UniformSampling(0, 5), UniformSampling(0, 5)],
            ...     n_samples=3, seed=0, benchmark="test_bench", version="1.0.0")
            >>> Dataset.from_dict(ds.to_dict()).X.shape
            (3, 2)
        """
        if isinstance(d, (str, Path)):
            if str(d).endswith(".zip"):
                raise ValueError(
                    "[Dataset.from_dict] Received a '.zip' path. Load archives with SRToolkit.share.load(path)."
                )
            with open(d) as f:
                dd = json.load(f)
        else:
            dd = dict(d)

        # Apply bundle relocation if needed
        dd = _auto_bind(dd)

        # Accept the current v6 layout and the v2-v5 configs of earlier releases. A v2 dict has no
        # "test" / "aux" entries, so only the train split loads; its cache key is the dataset name in
        # every version, and symbolic ground truth still loads from dd["ground_truth"]. (v2 datasets
        # that stored an ndarray ground truth in a separate _gt.npy are not migrated — ndarray ground
        # truth is no longer supported; provide a symbolic ground truth or rebuild such datasets.)
        fmt = dd.get("format_version")
        if fmt not in (2, 3, 4, 5, 6):
            raise ValueError(f"[Dataset.from_dict] Unsupported format_version: {fmt!r}. Expected 2, 3, 4, 5 or 6.")
        # Read the task part in either layout, validating it before any data is loaded or generated.
        task_args: dict[str, Any] = {}
        if fmt >= 5:
            task_args["settings"] = Settings.from_dict(dd["settings"])
            task_args["ranking_resample"] = dd["ranking_resample"]
        else:  # flat kwargs: sort them into settings sections and task arguments
            sections: dict[str, dict[str, Any]] = {}
            old = dd.get("kwargs") or {}
            for key, value in old.items():
                if key not in _OLD_ARGUMENTS and key not in _OLD_SETTING_SECTIONS:
                    raise ValueError(
                        f"[Dataset.from_dict] {key!r} in 'kwargs' is not a built-in setting; move it to "
                        "a settings section named after its ranking (see Settings)."
                    )
                if value is None:  # None meant the default
                    continue
                if key in _OLD_ARGUMENTS:
                    task_args[key] = value
                else:
                    sections.setdefault(_OLD_SETTING_SECTIONS[key], {})[key] = value
            # An explicit ranking_seed None kept the ranking on the run's seed.
            if "ranking_seed" in old and old["ranking_seed"] is None:
                task_args["ranking_resample"] = True
            task_args["settings"] = Settings.from_dict({"format_version": 1, "sections": sections})
        if "background_knowledge" in dd:  # formats 4 to 6
            required = tuple(ExpressionConstraint.from_dict(c) for c in dd.get("required_constraints") or ())
            bk = BackgroundKnowledge.from_dict(dd["background_knowledge"])
            task_args.update(
                symbol_library=bk.symbol_library,
                samplers=bk.samplers,
                constant_bounds=bk.constant_bounds,
                default_constant=bk.default_constant,
                advisory_constraints=bk.constraints,
                reference_grammar=bk.reference_grammar,
                description=bk.description,
                variables=bk.variables,
                target=bk.target,
                named_constants=bk.named_constants,
                required_constraints=required,
                # The saved list holds the effective limits; -1 adds no default to it.
                max_constants=-1,
                max_expr_length=-1,
            )
        else:  # formats 2 and 3: symbol library and samplers at the top level, the rest in kwargs
            samplers = dd.get("samplers")
            task_args.update(
                symbol_library=SymbolLibrary.from_dict(dd["symbol_library"]),
                samplers=[Sampler.from_dict(s) for s in samplers] if samplers is not None else None,
            )

        benchmark = dd["benchmark"]
        version = dd["version"]
        dataset_name = dd["dataset_name"]

        def load_split(key: str, split: dict) -> DataSplit:
            # Resolve from the cache, materialising from the split's own source if needed. The
            # config slice keeps the dataset's samplers / ground truth, which a SampleSource needs.
            source_dict = split.get("data_source")
            split_config = {**dd, "data_source": source_dict, "arrays": split.get("arrays")}
            path = data_cache.resolve(benchmark, version, key, split_config)
            with np.load(str(path)) as data:
                arrays = {k: data[k] for k in data.files}
            return DataSplit(arrays, data_source=DataSource.from_dict(source_dict))

        # The ground truth with its specs, which are saved next to its tokens.
        specs = [Constant.from_dict(c) for c in dd.get("ground_truth_constants") or ()]
        ground_truth = None
        if dd.get("ground_truth") is not None:
            try:
                ground_truth = Expression(dd["ground_truth"], task_args["symbol_library"], specs)
            except (TypeError, ValueError) as e:
                raise type(e)(f"[Dataset.from_dict] 'ground_truth_constants' do not fit 'ground_truth': {e}") from None
        elif specs:
            raise ValueError("[Dataset.from_dict] 'ground_truth_constants' are given without a 'ground_truth'.")

        train = load_split(dataset_name, dd)
        test_entry = dd.get("test")
        test = load_split(f"{dataset_name}/test", test_entry) if test_entry else None
        aux = {}
        for key, entry in (dd.get("aux") or {}).items():
            cls._validate_aux_key(key)
            aux[key] = load_split(f"{dataset_name}/aux/{key}", entry)

        dataset = cls(
            train.X,
            ranking_function=dd["ranking_function"],
            y=train.y,
            budget=Budget.from_dict(dd["budget"]) if fmt == 6 else _budget_of_2_0(dd["max_evaluations"]),
            ground_truth=ground_truth,
            original_equation=dd["original_equation"],
            success_threshold=dd["success_threshold"],
            seed=dd["seed"],
            dataset_metadata=dd.get("dataset_metadata"),
            dataset_name=dataset_name,
            benchmark=benchmark,
            version=version,
            **task_args,
        )
        # Attach the loaded splits whole, so every array and each split's source is kept.
        dataset._train = train
        dataset.test = test
        dataset.aux_data = aux
        return dataset

    @classmethod
    def from_samplers(
        cls,
        ground_truth: list[str] | Expression,
        samplers: Sequence[Sampler | tuple[float, float]] | Mapping[str, Sampler | tuple[float, float]],
        symbol_library: SymbolLibrary | None = None,
        n_samples: int = 10000,
        seed: int | None = None,
        n_test: int | None = None,
        test_samplers: Sequence[Sampler | tuple[float, float]]
        | Mapping[str, Sampler | tuple[float, float]]
        | None = None,
        ranking_function: str = "rmse",
        original_equation: str | None = None,
        success_threshold: float | None = None,
        budget: Budget | int | None = None,
        dataset_name: str = "unnamed",
        dataset_metadata: dict | None = None,
        benchmark: str | None = None,
        version: str | None = None,
        variables: Mapping[str, VariableInfo] | None = None,
        target: VariableInfo | None = None,
        named_constants: Mapping[str, VariableInfo] | None = None,
        description: str | None = None,
        constant_bounds: tuple[float, float] | None = None,
        default_constant: Constant | None = None,
        reference_grammar: Grammar | None = None,
        max_constants: int | None = None,
        max_expr_length: int | None = None,
        required_constraints: Iterable[ExpressionConstraint] | None = None,
        advisory_constraints: Iterable[ExpressionConstraint] | None = None,
        settings: Settings | None = None,
        ranking_resample: bool = False,
    ) -> "Dataset":
        """Build a dataset by sampling inputs and evaluating a ground truth on them.

        ``X`` is drawn from the samplers and ``y`` is computed as in
        [resample][SRToolkit.dataset.dataset.Dataset.resample]. With a ``seed``, the data (and the
        test split) gets a [SampleSource][SRToolkit.dataset.data_source.SampleSource] as
        ``data_source``, so ``to_dict`` stores no arrays and
        [refresh][SRToolkit.dataset.dataset.Dataset.refresh] regenerates identical data; without
        one, it has no source and ``to_dict`` stores the arrays.

        Args:
            ground_truth: The answer as infix tokens or an
                [Expression][SRToolkit.utils.expression.Expression] with its specs; if the ranking
                needs targets, every free constant in it needs a fixed value in its specs.
            samplers: As for ``Dataset``: one sampler or ``(low, high)`` pair per variable, as a
                list in variable order or ``{token: sampler}``.
            symbol_library: ``None``: the library of an ``Expression`` ground truth, otherwise
                [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols] with
                one variable per sampler.
            n_samples: Number of rows of ``X``.
            seed: Seed of the draw only; ``None`` for an unseeded draw. The dataset's own ``seed``
                stays ``None``: set it, or pass ``initial_seed`` to ``evaluate_approach``, for seeded runs.
            n_test: Rows of a held-out test split drawn the same way with seed ``seed + 1``;
                ``None`` for no test split.
            test_samplers: Draw the test split from these instead of ``samplers``, e.g. a wider
                range for an extrapolation test; given as ``samplers``. Needs ``n_test``.
            ranking_function: As for ``Dataset``; ``y`` is generated only if the ranking needs targets.
            original_equation: As for ``Dataset``.
            success_threshold: As for ``Dataset``.
            budget: As for ``Dataset``.
            dataset_name: As for ``Dataset``.
            dataset_metadata: As for ``Dataset``.
            benchmark: As for ``Dataset``.
            version: As for ``Dataset``.
            variables: As for ``Dataset``.
            target: As for ``Dataset``.
            named_constants: As for ``Dataset``.
            description: As for ``Dataset``.
            constant_bounds: As for ``Dataset``.
            default_constant: As for ``Dataset``.
            reference_grammar: As for ``Dataset``.
            max_constants: As for ``Dataset``.
            max_expr_length: As for ``Dataset``.
            required_constraints: As for ``Dataset``.
            advisory_constraints: As for ``Dataset``.
            settings: As for ``Dataset``.
            ranking_resample: As for ``Dataset``.

        Returns:
            The dataset with freshly generated data.

        Raises:
            ValueError: If ``samplers`` is empty, ``test_samplers`` is given without ``n_test``,
                ``y`` cannot be computed (see ``resample``), or the constructor rejects the
                arguments.
            TypeError: As for the constructor, or as for ``resample``.
            ImportError: As for ``resample``.
            ExpressionParseError: As for the constructor.

        See Also:
            - [resample][SRToolkit.dataset.dataset.Dataset.resample]: draw more data from the same
              samplers.
            - [resample_test][SRToolkit.dataset.dataset.Dataset.resample_test]: a new test split for
              an existing dataset.

        Examples:
            >>> from SRToolkit.dataset.sampling import UniformSampling
            >>> ds = Dataset.from_samplers(["X_0", "+", "X_1"],
            ...     [UniformSampling(0, 5), UniformSampling(0, 5)], n_samples=100, seed=0)
            >>> ds.X.shape
            (100, 2)
            >>> ds.original_equation
            'y = X_0+X_1'
        """
        if not samplers:
            raise ValueError("[Dataset.from_samplers] 'samplers' must be non-empty (one sampler per input variable).")
        if test_samplers is not None and n_test is None:
            raise ValueError("[Dataset.from_samplers] 'test_samplers' needs 'n_test', the rows of the test split.")
        n_vars = len(samplers)
        if symbol_library is None:
            symbol_library = (
                ground_truth.symbol_library
                if isinstance(ground_truth, Expression)
                else SymbolLibrary.default_symbols(n_vars)
            )

        dataset = cls(
            np.empty((0, n_vars)),
            symbol_library,
            ranking_function=ranking_function,
            ground_truth=ground_truth,
            original_equation=original_equation,
            success_threshold=success_threshold,
            budget=budget,
            dataset_name=dataset_name,
            dataset_metadata=dataset_metadata,
            samplers=samplers,
            benchmark=benchmark,
            version=version,
            variables=variables,
            target=target,
            named_constants=named_constants,
            description=description,
            constant_bounds=constant_bounds,
            default_constant=default_constant,
            reference_grammar=reference_grammar,
            max_constants=max_constants,
            max_expr_length=max_expr_length,
            required_constraints=required_constraints,
            advisory_constraints=advisory_constraints,
            settings=settings,
            ranking_resample=ranking_resample,
        )
        # Reuse the canonical generation path (handles rmse/bed and its validation).
        dataset.resample_inplace(n_samples, seed=seed)

        # Optional held-out test split: same samplers + ground truth, its own source/seed.
        if n_test is not None:
            test_seed = None if seed is None else seed + 1
            own = (
                None
                if test_samplers is None
                else dataset._check_samplers(test_samplers, "Dataset.from_samplers", "test_samplers")
            )
            test_result = dataset.resample(n_test, seed=test_seed, samplers=own)
            if isinstance(test_result, tuple):
                test_arrays: dict[str, np.ndarray] = {"X": test_result[0], "y": test_result[1]}
            else:
                test_arrays = {"X": test_result}
            test_source = None if test_seed is None else SampleSource(n_samples=n_test, seed=test_seed, samplers=own)
            dataset.test = DataSplit(test_arrays, data_source=test_source)

        return dataset

    def refresh(self) -> None:
        """Regenerate every split that has a ``data_source`` and reload it.

        A seeded source reproduces the same data. The new arrays overwrite the split's files in the
        data cache. Splits without a ``data_source`` are written there as by
        [to_dict][SRToolkit.dataset.dataset.Dataset.to_dict]: if the cache holds other data for
        one of them, it raises before anything is regenerated or written.

        Raises:
            ValueError: If ``data_source``, ``benchmark`` or ``version`` is ``None``, or as for
                ``to_dict``.
        """
        if self.data_source is None:
            raise ValueError(
                "[Dataset.refresh] Cannot refresh: data_source is null. "
                "Set self.data_source to a valid source config before calling refresh()."
            )
        if self.benchmark is None or self.version is None:
            raise ValueError("[Dataset.refresh] Cannot refresh: 'benchmark' or 'version' is None.")

        config = self._config()
        self._persist_to_cache("Dataset.refresh", include_sourced=False)
        for key, split in self._splits():
            if split.data_source is None:
                continue
            cache_path = data_cache.resolve(
                self.benchmark,
                self.version,
                key,
                {**config, "data_source": split.data_source.to_dict(), "arrays": list(split.arrays)},
                force=True,
            )
            with np.load(str(cache_path)) as data:
                split.arrays = {k: data[k] for k in data.files}
