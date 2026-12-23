"""Pluggable ranking functions for [Evaluator][SRToolkit.evaluation.evaluator.Evaluator].

A [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction] turns an expression into a
single lower-is-better scalar. Built-ins are [RMSERanking][SRToolkit.evaluation.ranking.RMSERanking]
(alias ``"rmse"``) and [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking] (alias ``"bed"``);
custom rankings are referenced by their fully-qualified import path.

A ranking is configured through the run's [Settings][SRToolkit.utils.settings.Settings]: it reads
its own section (``rmse``, ``bed``, or a custom
[SettingsSection][SRToolkit.utils.settings.SettingsSection]) and shared ones such as
``evaluator.backend``. Facts about the task (the default spec of constants, the input samplers)
reach it through the evaluator's
[BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge].

**Seeding.** A ranking's randomness (RMSE's starting points, BED's points and constant draws)
follows the ``evaluator.ranking_seed`` setting when set, otherwise the evaluator's seed; with
neither it is random.
[Dataset.create_evaluator][SRToolkit.dataset.dataset.Dataset.create_evaluator] sets
``ranking_seed`` (when the settings do not) to the dataset's seed, so every run on a dataset is
scored by the same objective, unless the dataset sets
[ranking_resample][SRToolkit.dataset.dataset.Dataset].

**Writing a ranking.** Subclass [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction]
with a constructor that takes no arguments (it is rebuilt from its class path alone). Keep its
options in a [SettingsSection][SRToolkit.utils.settings.SettingsSection] and read it in
[setup][SRToolkit.evaluation.ranking.RankingFunction.setup] with ``settings.get(MySection)``
(the data it gets is read-only); return a
[RankingResult][SRToolkit.evaluation.ranking.RankingResult] from
[score][SRToolkit.evaluation.ranking.RankingFunction.score]. If its scores are not reproducible
for a given seed, override [deterministic][SRToolkit.evaluation.ranking.RankingFunction.deterministic]
to return ``False``. Pass it to the evaluator by its import path (``"my_package.MyRanking"``) or as
an instance.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from SRToolkit.bundle._relocate import _auto_bind, _import_class
from SRToolkit.evaluation.parameter_estimator import ParameterEstimator, estimator_class
from SRToolkit.utils.expression import Expression, _as_expression
from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.free_constants import _ground_truth_parameters
from SRToolkit.utils.measures import bed, create_behavior_matrix
from SRToolkit.utils.settings import Settings

if TYPE_CHECKING:
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge


def _check_finite_targets(y: np.ndarray, source: str) -> None:
    """Check that the targets ``y`` are finite.

    Raises:
        ValueError: If ``y`` has non-finite values; the message counts them.
    """
    n_bad = int(np.count_nonzero(~np.isfinite(np.asarray(y, dtype=float))))
    if n_bad:
        raise ValueError(
            f"y{source} has {n_bad} non-finite values (of {np.size(y)}); every expression would score nan."
        )


@dataclass
class RankingResult:
    """The outcome of scoring one expression with a [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction].

    Attributes:
        score: The lower-is-better scalar. With status ``"ok"`` it becomes the model's error, which
            orders models and is compared with ``success_threshold``; with any other status the
            error is ``+inf``.
        parameters: Fitted values (RMSE), one per parameter in the order of
            [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels], fixed values
            included (empty when it has none); ``None`` when the ranking fits nothing (BED). Stored as
            [ModelResult.parameters][SRToolkit.utils.types.ModelResult].
        extra: Freeform payload beyond ``parameters`` (e.g. fit diagnostics), stored as
            [ModelResult.ranking_data][SRToolkit.utils.types.ModelResult]. Its values must be
            saveable (see [serialization][SRToolkit.utils.serialization]).
        status: Set only when the ranking knows it could not score the expression: ``"rejected"``
            (the expression breaks a rule the ranking enforces) or ``"undefined"`` (no finite
            score). Left ``None``, a finite ``score`` gives ``"ok"`` and anything else
            ``"undefined"``. To report an ``"error"``, raise from ``score``. See
            [Status][SRToolkit.utils.types.Status].
        status_detail: The reason, stored as
            [ModelResult.status_detail][SRToolkit.utils.types.ModelResult]; without it the
            evaluator writes a generic one (e.g. ``"rmse score is nan"``).

    See Also:
        - [ModelResult][SRToolkit.utils.types.ModelResult]: what the evaluator stores from it.

    Examples:
        >>> r = RankingResult(score=0.5, parameters=np.array([1.0, 2.0]))
        >>> r.score
        0.5
        >>> r.parameters.tolist()
        [1.0, 2.0]
    """

    score: float
    parameters: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    status: Literal["rejected", "undefined"] | None = None
    status_detail: str | None = None


class RankingFunction(ABC):
    """Base class of the objective an [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] ranks expressions by.

    A subclass builds its data-dependent state in
    [setup][SRToolkit.evaluation.ranking.RankingFunction.setup], which the evaluator calls once,
    and scores each new expression in [score][SRToolkit.evaluation.ranking.RankingFunction.score].
    To be saved and restored with [to_dict][SRToolkit.evaluation.ranking.RankingFunction.to_dict]
    and [from_dict][SRToolkit.evaluation.ranking.RankingFunction.from_dict], it must be
    constructible with no arguments; its options belong in a settings section (see the module
    description). An instance is set up by the evaluator it is given to: use one instance per
    evaluator.

    Attributes:
        name: Display name, used in [describe][SRToolkit.evaluation.ranking.RankingFunction.describe]
            and generic status messages (``"rmse"``, ``"bed"``).
        needs_targets: Whether the ranking requires ``y``; datasets and benchmarks then load or
            generate it, and constants refitted after the search are scored with it (see
            [Reevaluation][SRToolkit.evaluation.evaluator]).
        needs_ground_truth: Whether the ranking requires a ``ground_truth``; benchmarks reject
            datasets without one.
        deterministic: Whether its scores are reproducible for a given seed, across runs and
            processes, recorded on the run's [EvalResult][SRToolkit.utils.types.EvalResult]. A
            ranking that fits constants with a
            [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator]
            should return the estimator's ``deterministic``, as
            [RMSERanking][SRToolkit.evaluation.ranking.RMSERanking] does.

    See Also:
        - [Evaluator][SRToolkit.evaluation.evaluator.Evaluator]: runs a ranking.
        - [build_ranking][SRToolkit.evaluation.ranking.build_ranking]: how a ranking is referenced.
        - [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator]: where
          a ranking that fits constants gets its ``deterministic``.
    """

    name: str = "ranking"
    needs_targets: bool = False
    needs_ground_truth: bool = False

    @property
    def deterministic(self) -> bool:
        """Whether the scores are reproducible for a given seed, across runs and processes (``True`` by default)."""
        return True

    @abstractmethod
    def setup(
        self,
        X: np.ndarray,
        y: np.ndarray | None,
        ground_truth: Expression | None,
        background_knowledge: "BackgroundKnowledge",
        seed: int | None,
        settings: Settings,
    ) -> None:
        """Validate the inputs and precompute the state ``score`` needs.

        Args:
            X: Input data of shape ``(n_samples, n_features)``, read-only.
            y: Targets of shape ``(n_samples,)``, read-only; required when ``needs_targets``.
            ground_truth: Target expression, with the specs of its labelled constants (see
                [Constant][SRToolkit.utils.free_constants.Constant]), in the library of
                ``background_knowledge``; required when ``needs_ground_truth``. The evaluator
                always passes an ``Expression``, so a custom ranking need not accept token lists.
            background_knowledge: The task, e.g. its ``symbol_library``, ``default_constant``
                (the default spec of free constants) and ``samplers`` (the input distribution,
                or ``None``).
            seed: Seed for the ranking's randomness (see the module description).
            settings: The run's [Settings][SRToolkit.utils.settings.Settings]. Read the ranking's
                own section (``settings.get(MySection)`` gives its defaults when the run did not
                set it) and shared ones such as ``settings.evaluator.backend``.
        """

    @abstractmethod
    def score(self, expr: Expression) -> RankingResult:
        """Score one expression; lower is better.

        Called once per new valid expression. If ``needs_targets``, it is also called to
        [reevaluate][SRToolkit.evaluation.evaluator.Evaluator.reevaluate] an expression with other
        constants, all given as fixed specs: score it with those values, do not fit them. If it
        raises during the search, the model gets the status ``"error"`` and the error ``+inf``; in a
        reevaluation, the model keeps its constants.

        Args:
            expr: The [Expression][SRToolkit.utils.expression.Expression], in the background
                knowledge's symbol library; do not modify it. Its ``free_constants`` are the specs
                of its labelled constants; parameters without a spec use ``default_constant`` (see
                [Expression.resolve][SRToolkit.utils.expression.Expression.resolve]).

        Returns:
            The [RankingResult][SRToolkit.evaluation.ranking.RankingResult].
        """

    def default_success_threshold(self) -> float | None:
        """Return the success threshold used when the evaluator is given none.

        Returns:
            The threshold, or ``None`` for no default (the base class).
        """
        return None

    def describe(self, success_threshold: float | None) -> str:
        """Return a human-readable description of the ranking, as shown by ``print(dataset)``.

        Args:
            success_threshold: The active success threshold, mentioned in the text.

        Returns:
            The description.
        """
        text = f"Expressions are ranked based on the {self.name.upper()} ranking function.\n"
        if success_threshold is not None:
            text += (
                f"Expressions are deemed successful if the {self.name.upper()} score is less than "
                f"{success_threshold}. However, we advise that you check the best performing "
                "expressions manually to ensure they are correct."
            )
        return text

    def to_dict(self) -> dict:
        """Return the ranking's JSON-safe config: its class import path under ``"ranking_class"``.

        Returns:
            A dictionary that [from_dict][SRToolkit.evaluation.ranking.RankingFunction.from_dict]
            rebuilds the ranking from.
        """
        return {"ranking_class": f"{type(self).__module__}.{type(self).__qualname__}"}

    @classmethod
    def from_dict(cls, data: dict) -> "RankingFunction":
        """Rebuild a ranking from its [to_dict][SRToolkit.evaluation.ranking.RankingFunction.to_dict] form.

        The class is constructed with no arguments. An import path from an installed ``.srtk``
        bundle also resolves. Raises as [build_ranking][SRToolkit.evaluation.ranking.build_ranking].

        Args:
            data: A dict with a ``"ranking_class"`` import path or built-in alias.

        Returns:
            The ranking, not yet set up.

        See Also:
            - [build_ranking][SRToolkit.evaluation.ranking.build_ranking]: the same resolution
              from a string.
        """
        data = _auto_bind(data)
        return build_ranking(data["ranking_class"])


class RMSERanking(RankingFunction):
    """Rank expressions by the root-mean-square error of their best constant fit to ``y`` (alias ``"rmse"``).

    The default ranking. Constants are fitted by the estimator the ``estimation`` settings name;
    ``score`` returns the RMSE with the fitted ``parameters``, and in ``extra`` how the fit went
    (see
    [estimate_parameters_with_info][SRToolkit.evaluation.parameter_estimator.ParameterEstimator.estimate_parameters_with_info];
    empty when nothing was fitted). Without ``y``, targets are generated by evaluating
    ``ground_truth`` on ``X`` with the fixed values of its constants. The fits' random starting
    points follow the seed: for a given seed, the same expression always gets the same ones (see
    the module description).

    See Also:
        - [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator]: the
          constant fit and the built-in estimators.
        - [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking]: ranking without fitting.
    """

    name = "rmse"
    needs_targets = True
    needs_ground_truth = False

    def setup(
        self,
        X: np.ndarray,
        y: np.ndarray | None,
        ground_truth: list[str] | Expression | None,
        background_knowledge: "BackgroundKnowledge",
        seed: int | None,
        settings: Settings,
    ) -> None:
        """Build the parameter estimator that fits each expression's constants to ``y``.

        Args:
            X: Input data of shape ``(n_samples, n_features)``.
            y: Targets of shape ``(n_samples,)``. If ``None``, they are generated by evaluating
                ``ground_truth`` on ``X``; each of its free constants then needs a fixed value.
            ground_truth: Target expression, as a token list or an
                [Expression][SRToolkit.utils.expression.Expression] with its specs, in the library
                of ``background_knowledge``; used only to generate a missing ``y``.
            background_knowledge: Its ``symbol_library`` and ``default_constant`` are used.
            seed: Seed for the random starting values of the constants.
            settings: The ``estimation`` section, the estimator's own section and
                ``evaluator.backend`` are used.

        Raises:
            ValueError: If neither ``y`` nor ``ground_truth`` is given, ``y`` (given or generated)
                does not have one finite value per row of ``X``, or ``y`` must be generated and a
                free constant of ``ground_truth`` has no fixed value.
            TypeError: If ``y`` must be generated and ``ground_truth`` is neither a token list nor
                an ``Expression``, or ``settings.estimation.estimator_class`` names something that is not
                a ``ParameterEstimator`` subclass.
            ExpressionParseError: If ``y`` must be generated and ``ground_truth`` does not parse.
            ImportError: If ``settings.estimation.estimator_class`` is an import path that cannot be
                imported.
        """
        symbol_library = background_knowledge.symbol_library
        if y is None:
            if ground_truth is None:
                raise ValueError(
                    "RMSE ranking requires either target values y or a ground truth expression to generate them from."
                )
            ground_truth = _as_expression(ground_truth, symbol_library, "ground_truth")
            y = compile_expr(ground_truth)(X, _ground_truth_parameters(ground_truth, "[RMSERanking]"))
            _check_finite_targets(y, " (generated from the ground truth)")
        else:
            _check_finite_targets(y, "")
        estimator = estimator_class(settings.estimation.estimator_class)
        self.parameter_estimator: ParameterEstimator = estimator(
            X, y, symbol_library, seed, settings, background_knowledge.default_constant, "rmse"
        )

    @property
    def deterministic(self) -> bool:
        """Whether the estimator's fits are reproducible; valid after ``setup``."""
        return self.parameter_estimator.deterministic

    def score(self, expr: Expression) -> RankingResult:
        """Return the RMSE of the best fit of ``expr`` under its specs, with the fitted parameters."""
        error, parameters, info = self.parameter_estimator.estimate_parameters_with_info(expr)
        return RankingResult(score=error, parameters=parameters, extra=info)

    def default_success_threshold(self) -> float | None:
        """Return ``1e-7``, an absolute RMSE: exact recovery up to numerical noise, whatever the scale of ``y``."""
        return 1e-7

    def describe(self, success_threshold: float | None) -> str:
        """Return a description of RMSE ranking and, if given, of ``success_threshold``."""
        text = "Expressions are ranked based on the RMSE ranking function.\n"
        if success_threshold is not None:
            text += (
                f"Expressions are deemed successful if the root mean squared error is less than "
                f"{success_threshold}. However, we advise that you check the best performing "
                "expressions manually to ensure they are correct."
            )
        return text


class BEDRanking(RankingFunction):
    """Rank expressions by their Behavior-aware Expression Dissimilarity (BED) to a target behavior (alias ``"bed"``).

    BED compares what expressions do rather than how they are written: each expression is
    evaluated at fixed points under ``num_consts_sampled`` draws of its free parameters (from
    their specs' priors; fixed values are kept), and its output distribution at each point is
    compared with the target behavior there. Nothing is fitted, so ``parameters`` is ``None``.
    Settings: the ``bed`` section and ``evaluator.backend``.

    The target behavior comes from the first available of:

    1. **A precomputed ``bed_gt`` matrix** of shape ``(n_samples, num_consts_sampled)``, one row
       per row of ``X``.
    2. **The ``ground_truth`` expression**, its free parameters drawn like an expression's. The
       points are ``num_points_sampled`` fresh draws from the background knowledge's
       ``samplers`` when it has them and ``num_points_sampled > 0``, otherwise rows of ``X``.
    3. **The observed targets ``y``**, repeated in every column as a deterministic behavior: BED
       on measured data, which for a candidate without free parameters is its mean absolute error.

    When the points are rows of ``X``, at most ``num_points_sampled`` of them are drawn without
    replacement; a negative ``num_points_sampled`` uses all rows. All randomness follows the seed
    (see the module description): with a given seed, the points, and the score of each
    expression, are the same on every ``setup``.

    The default success threshold is the ground truth's noise floor: its largest BED to the
    target behavior over 100 resamplings of its unfixed parameters, times 1.1, and at least
    ``1e-7``. Without a ground-truth expression there is no default; set one.

    See Also:
        - [bed][SRToolkit.utils.measures.bed]: the distance.
        - [create_behavior_matrix][SRToolkit.utils.measures.create_behavior_matrix]: how
          behaviors are sampled.
        - [RMSERanking][SRToolkit.evaluation.ranking.RMSERanking]: ranking by a constant fit.
    """

    name = "bed"
    needs_targets = False
    needs_ground_truth = False

    def setup(
        self,
        X: np.ndarray,
        y: np.ndarray | None,
        ground_truth: list[str] | Expression | None,
        background_knowledge: "BackgroundKnowledge",
        seed: int | None,
        settings: Settings,
    ) -> None:
        """Fix the evaluation points and the target behavior that expressions are compared against.

        The class description gives how the target behavior and the points are chosen.

        Args:
            X: Input data of shape ``(n_samples, n_features)``, one column per variable of the
                library (the [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] checks this).
            y: Observed targets of shape ``(n_samples,)``, used when neither ``bed_gt`` nor
                ``ground_truth`` is given.
            ground_truth: Target expression, possibly with free parameters, as a token list or an
                [Expression][SRToolkit.utils.expression.Expression] with its specs, in the library
                of ``background_knowledge``.
            background_knowledge: Its ``symbol_library``, ``samplers`` and ``default_constant``
                are used.
            seed: Seed for all of BED's randomness; NumPy's global random state is left untouched.
            settings: The ``bed`` section and ``evaluator.backend`` are used.

        Raises:
            ValueError: If no target behavior can be built, ``bed_gt`` or ``y`` does not have one
                row per row of ``X``, ``y`` has non-finite values, or a spec of ``ground_truth``
                does not fit the default spec; the message names it.
            TypeError: If ``ground_truth`` is neither a token list nor an ``Expression``.
            ExpressionParseError: If ``ground_truth`` does not parse.
        """
        self.symbol_library = background_knowledge.symbol_library
        if ground_truth is not None:
            ground_truth = _as_expression(ground_truth, self.symbol_library, "ground_truth")
        self.ground_truth = ground_truth
        # All of BED's randomness (points, behaviour matrices, threshold) follows this one seed.
        self.seed = seed
        self.num_consts_sampled = settings.bed.num_consts_sampled
        self.num_points_sampled = settings.bed.num_points_sampled
        self.default_constant = background_knowledge.default_constant
        self.backend = settings.evaluator.backend
        samplers = background_knowledge.samplers

        # The behaviour to compare against, in order: a precomputed bed_gt matrix, the ground-truth
        # expression, or the observed targets y (a deterministic behaviour).
        bed_gt = settings.bed.bed_gt
        row_behavior: np.ndarray | None = None
        if bed_gt is not None:
            if bed_gt.shape[0] != X.shape[0]:
                raise ValueError(
                    f"bed_gt has {bed_gt.shape[0]} rows but X has {X.shape[0]} points; a precomputed "
                    "behaviour matrix must be passed with the X it was computed on."
                )
            row_behavior = bed_gt
        elif ground_truth is not None:
            pass  # behaviour is computed from the expression below
        elif y is not None:
            y = np.asarray(y)
            if y.ndim != 1 or y.shape[0] != X.shape[0]:
                raise ValueError(
                    f"Targets y must be 1-D with one value per row of X ({X.shape[0]}), got shape {y.shape}."
                )
            _check_finite_targets(y, "")
            row_behavior = np.repeat(y[:, None], self.num_consts_sampled, axis=1)
        else:
            raise ValueError(
                "The bed ranking function requires a ground truth expression, a precomputed bed_gt behaviour "
                "matrix, or target values y."
            )

        if row_behavior is not None:
            # A matrix or y describes behaviour at the rows of X, so the points are rows of X, and
            # any subsampling applies the same rows to both. Samplers would need behaviour at fresh
            # points, which neither has, so they are not used.
            indices = self._subsample_rows(X.shape[0])
            self.bed_X = X[indices, :]
            self.gt_behavior = row_behavior[indices, :]
            return

        # Ground-truth expression: points drawn from the samplers, or rows of X when there are none
        # or a negative num_points_sampled asks for all of X; the behaviour is computed over them.
        if samplers is not None and self.num_points_sampled > 0:
            # Imported here: SRToolkit.dataset imports this module.
            from SRToolkit.dataset.sampling import _sample_inputs

            self.bed_X = _sample_inputs(samplers, self.num_points_sampled, np.random.default_rng(self.seed))
        else:
            self.bed_X = X[self._subsample_rows(X.shape[0]), :]

        # row_behavior is None only when the ground-truth branch above was taken.
        assert ground_truth is not None
        self.gt_behavior = create_behavior_matrix(
            ground_truth,
            self.bed_X,
            num_consts_sampled=self.num_consts_sampled,
            seed=self.seed,
            backend=self.backend,
            default_constant=self.default_constant,
        )

    def _subsample_rows(self, n_rows: int) -> np.ndarray:
        # Subsample rows without replacement: each point contributes its own output distribution,
        # so duplicate rows would add no information. A negative count (or one that meets/exceeds the data)
        # uses all rows.
        if self.num_points_sampled < 0 or self.num_points_sampled >= n_rows:
            return np.arange(n_rows)
        rng = np.random.default_rng(self.seed)
        return rng.choice(n_rows, size=self.num_points_sampled, replace=False)

    def score(self, expr: Expression) -> RankingResult:
        """Return the BED of ``expr``, its constants sampled under its specs, to the target behavior."""
        error = bed(
            expr,
            self.gt_behavior,
            self.bed_X,
            num_consts_sampled=self.num_consts_sampled,
            symbol_library=self.symbol_library,
            seed=self.seed,
            backend=self.backend,
            default_constant=self.default_constant,
        )
        return RankingResult(score=error)

    def default_success_threshold(self) -> float | None:
        """Return the ground truth's noise floor (see the class description), or ``None`` without one."""
        # Estimating the noise floor relies on resampling the ground truth's constants; with only a
        # precomputed bed_gt matrix or targets y there is nothing to resample, so no default exists.
        # (With both bed_gt and a ground truth, the matrix is scored and the expression sets this.)
        if self.ground_truth is None:
            return None
        # Each resampling needs its own constant draws; derive them from the ranking seed so the
        # threshold is reproducible whenever the seed is set.
        seeds = (
            np.random.default_rng(self.seed).integers(0, 2**31 - 1, size=100) if self.seed is not None else [None] * 100
        )
        distances = [
            bed(
                self.ground_truth,
                self.gt_behavior,
                self.bed_X,
                num_consts_sampled=self.num_consts_sampled,
                symbol_library=self.symbol_library,
                seed=None if s is None else int(s),
                backend=self.backend,
                default_constant=self.default_constant,
            )
            for s in seeds
        ]
        # Floor: a ground truth without unfixed parameters has a noise floor of 0, which no error is below.
        return float(max(np.max(distances) * 1.1, 1e-7))

    def describe(self, success_threshold: float | None) -> str:
        """Return a description of BED ranking and, if given, of ``success_threshold``."""
        text = "Expressions are ranked based on the BED ranking function.\n"
        if success_threshold is not None:
            text += (
                f"Expressions are deemed successful if the behavioral expression distance is less "
                f"than {success_threshold}. However, we advise that you check the best performing "
                "expressions manually to ensure they are correct."
            )
        return text


# Friendly short-name aliases for built-in rankings. Anything else resolves by import path.
_RANKING_ALIASES: dict[str, type] = {
    "rmse": RMSERanking,
    "bed": BEDRanking,
}


def build_ranking(spec: str | RankingFunction) -> RankingFunction:
    """Return the ranking named by ``spec``, not yet set up.

    Args:
        spec: A built-in alias (``"rmse"``, ``"bed"``), the ``"module.ClassName"`` import path of
            a [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction] subclass
            (constructed with no arguments), or an instance, returned as-is. The evaluator that
            receives an instance sets it up: use one instance per evaluator.

    Returns:
        The ranking.

    Raises:
        ValueError: If ``spec`` is a name without a dot that is not an alias.
        TypeError: If ``spec`` is neither a string nor a ``RankingFunction``, or its import path
            names something that is not a ``RankingFunction`` subclass.
        ImportError: If the import path cannot be imported (e.g. its ``.srtk`` bundle is not
            installed).

    See Also:
        - [RankingFunction.from_dict][SRToolkit.evaluation.ranking.RankingFunction.from_dict]:
          rebuild a saved ranking.

    Examples:
        >>> build_ranking("bed").name
        'bed'
    """
    if isinstance(spec, RankingFunction):
        return spec
    if not isinstance(spec, str):
        raise TypeError(
            f"[build_ranking] ranking_function must be a string or a RankingFunction, got {type(spec).__name__}."
        )

    key = spec.lower()
    if key in _RANKING_ALIASES:
        return _RANKING_ALIASES[key]()

    if "." in spec:
        return _import_class(spec, "ranking", RankingFunction)()

    raise ValueError(
        f"ranking_function '{spec}' is not supported: use one of {sorted(_RANKING_ALIASES)} "
        "or the import path of a RankingFunction."
    )
