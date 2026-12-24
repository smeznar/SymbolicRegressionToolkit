"""Classes and functions for evaluating symbolic regression approaches.

Modules:
    parameter_estimator: [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator] — the
        base class of constant fitting, with the built-in estimators
        [LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt] (the default),
        [ThoroughLevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.ThoroughLevenbergMarquardt],
        [ScipyMinimize][SRToolkit.evaluation.parameter_estimator.ScipyMinimize] and
        [ScipyLeastSquares][SRToolkit.evaluation.parameter_estimator.ScipyLeastSquares].
    evaluator: [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] — scores candidate
        expressions on a dataset and keeps the results.
    ranking: [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction] and the built-in
        [RMSERanking][SRToolkit.evaluation.ranking.RMSERanking] and
        [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking], which score expressions.
    model_store: [ModelStore][SRToolkit.evaluation.model_store.ModelStore] — the SQLite storage
        behind an evaluator's ``models`` and ``history``, optionally a checkpoint file.
    results: [Results][SRToolkit.evaluation.results.Results] — experiment results.
    result_augmentation: [ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter] implementations
        that post-process results with LaTeX, simplified forms, refitted constants, held-out metrics, and
        constraint checks.
    callbacks: [Callback][SRToolkit.evaluation.callbacks.Callback] and
        [CallbackDispatcher][SRToolkit.evaluation.callbacks.CallbackDispatcher] — event-driven hooks
        for monitoring and early stopping during evaluation.
"""

from .callbacks import (
    BestExpressionFound,
    Callback,
    CallbackDispatcher,
    EarlyStoppingCallback,
    ExperimentEvent,
    ExprEvaluated,
    ExprSkipped,
    LoggingCallback,
    ProgressBarCallback,
)
from .evaluator import Evaluator, evaluate_metric
from .parameter_estimator import (
    BestPoint,
    FitProblem,
    LevenbergMarquardt,
    ParameterEstimator,
    ScipyLeastSquares,
    ScipyMinimize,
    StartResult,
    ThoroughLevenbergMarquardt,
    estimator_class,
)
from .ranking import BEDRanking, RankingFunction, RankingResult, RMSERanking
from .result_augmentation import (
    ConstraintFilter,
    ExpressionSimplifier,
    ExpressionToLatex,
    HoldoutMetric,
    Refit,
)
from .results import ResultAugmenter, Results

__all__ = [
    "ParameterEstimator",
    "LevenbergMarquardt",
    "ThoroughLevenbergMarquardt",
    "ScipyMinimize",
    "ScipyLeastSquares",
    "FitProblem",
    "StartResult",
    "BestPoint",
    "estimator_class",
    "Evaluator",
    "Results",
    "ResultAugmenter",
    "evaluate_metric",
    "RankingFunction",
    "RankingResult",
    "RMSERanking",
    "BEDRanking",
    "ConstraintFilter",
    "ExpressionSimplifier",
    "HoldoutMetric",
    "Refit",
    "ExpressionToLatex",
    "Callback",
    "CallbackDispatcher",
    "EarlyStoppingCallback",
    "ProgressBarCallback",
    "LoggingCallback",
    "ExperimentEvent",
    "BestExpressionFound",
    "ExprEvaluated",
    "ExprSkipped",
]
