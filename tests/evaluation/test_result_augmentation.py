import copy
import dataclasses
import functools
import json
import re
import warnings
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pytest

from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
from SRToolkit.dataset.data_split import DataSplit
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.evaluation.parameter_estimator import (
    ParameterEstimator,
    ScipyMinimize,
    StartResult,
    ThoroughLevenbergMarquardt,
)
from SRToolkit.evaluation.ranking import RankingFunction, RankingResult, RMSERanking
from SRToolkit.evaluation.result_augmentation import (
    ConstraintFilter,
    ExpressionSimplifier,
    ExpressionToLatex,
    HoldoutMetric,
    Refit,
)
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_constraints import ExpressionConstraint, MaxTreeSize, OutputBounds
from SRToolkit.utils.expression_simplifier import DefaultRules, simplify
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import CheckResult, EvalResult, ModelResult, RunHistory, RunSummary

# ── Shared data ────────────────────────────────────────────────────────────────

_X = np.array([[1.0, 2.0], [8.0, 4.0], [5.0, 4.0], [7.0, 9.0]])
_y = np.array([3.0, 0.0, 3.0, 11.0])  # 2*X_1 - X_0

_sl = SymbolLibrary.default_symbols(num_variables=2)
_sl1 = SymbolLibrary.default_symbols(1)

_BEST_EXPR = ["C", "*", "X_1", "-", "X_0"]
_OTHER_EXPR = ["X_0", "+", "X_1"]
_E = ["C_0", "*", "X_0"]
_LIB_WITH_U = SymbolLibrary.from_symbol_list(["+", "*"], 1)  # "u": a literal the default library lacks
_LIB_WITH_U.add_symbol("u", "lit", 5, "10.0")
_X3 = np.array([[1.0], [2.0], [3.0]])


# ── Helpers ────────────────────────────────────────────────────────────────────


def _two_model_result():
    """Two expressions evaluated by an Evaluator; top_models=[best], all_models=[best, other]."""
    se = Evaluator(_X, _y, seed=42, success_threshold=-1)
    se.evaluate_expr(_BEST_EXPR)
    se.evaluate_expr(_OTHER_EXPR)
    return se.get_results(top_k=1)[0]


def _compact_result():
    """The two-model result as a compact one: its top model and a summary of the run."""
    full = _two_model_result()
    top = full.top_models(1)
    summary = RunSummary(
        counts=full.counts,
        skips={},
        incumbents=[(dict.fromkeys(full.counts, 1), 0, top[0])],
        status_counts={count: full.status_counts(count) for count in ("proposed", "unique")},
        top_models=top,
        pareto_front=top,
    )
    return dataclasses.replace(full, all_models=[], history=RunHistory(), summary=summary)


def _fix(label, value):
    return Constant(label=label, value=value, fixed=True)


def _result_of(*models):
    return EvalResult(
        all_models=list(models), history=RunHistory.from_calls(list(range(len(models)))), approach_name=""
    )


def _values(result, name="HoldoutMetric"):
    return [m.augmentations[name]["value"] for m in result.all_models]


class _RecordingRanking(RankingFunction):
    name = "recording"

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        self.received = []

    def score(self, expr):
        self.received.append(expr.free_constants)
        return RankingResult(score=7.0)


# ══ Spec tests ═════════════════════════════════════════════════════════════════
# Held-out data: X_1 = [3, 1, 5], so mean(X_1^2) = 35/3. The "truth" is 2*X_1 - X_0 = [4, -2, 10];
# _Y_OFF adds the residuals [1, -1, 2] to it.

_XH = np.array([[2.0, 3.0], [4.0, 1.0], [0.0, 5.0]])
_TRUTH = np.array([4.0, -2.0, 10.0])
_Y_OFF = np.array([5.0, -3.0, 12.0])
_THREE = np.array([7.0, -1.0, 15.0])  # 3*X_1 - X_0
_SIMPLIFY_TOKENS = ["C", "*", "X_0", "+", "X_1", "*", "X_0", "/", "X_1", "*", "C"]


def _best_fit():
    """C*X_1 - X_0 with the search's constant C = 2: predicts _TRUTH."""
    return ModelResult(["C", "*", "X_1", "-", "X_0"], 0.1, parameters=np.array([2.0]))


def _three_models():
    """Errors 0.1/0.2/0.3 with top_k=2: the top models are the first two."""
    return EvalResult(
        all_models=[_best_fit(), ModelResult(["X_0", "*", "X_0"], 0.2), ModelResult(["X_1", "+", "X_0"], 0.3)],
        history=RunHistory.from_calls([0, 1, 2]),
        approach_name="",
        top_k=2,
    )


def _scoped_models():
    """Top models: the first two. Front, shortest first: C (0.5), then the best (0.1)."""
    return EvalResult(
        all_models=[_best_fit(), ModelResult(["C", "*", "X_0", "+", "X_1"], 0.2), ModelResult(["C"], 0.5)],
        history=RunHistory.from_calls([0, 1, 2]),
        approach_name="",
        top_k=2,
    )


def _settings(augmenter):
    """The public attributes of an augmenter, nested objects as dicts."""
    return {k: v.to_dict() if hasattr(v, "to_dict") else v for k, v in vars(augmenter).items() if k[0] != "_"}


def _holdout(models, **kwargs):
    """Score *models* (scope "all") on (_XH, _Y_OFF) unless overridden; return the result."""
    result = _result_of(*models)
    defaults = {"data": (_XH, _Y_OFF), "scope": "all", "background_knowledge": BackgroundKnowledge(_sl)}
    HoldoutMetric(**{**defaults, **kwargs}).write_results(result)
    return result


def max_abs_error(predict, X, y):
    return float(np.max(np.abs(y - predict(X))))


# One start of scipy.optimize.minimize, whose calls the tests can record.
_MINIMIZE = Settings(estimation={"estimator_class": "minimize", "num_starts": 1})


class _FixedEstimator(ParameterEstimator):
    """Puts every free parameter at 2 and reports an own loss that is not the objective."""

    def fit_one(self, problem, x0, rng):
        return StartResult(np.full(problem.n_free, 2.0), loss=-1.0)


class _FixedAtFour(ParameterEstimator):
    """Puts every free parameter at 4."""

    def fit_one(self, problem, x0, rng):
        return StartResult(np.full(problem.n_free, 4.0), loss=-1.0)


class _FixedByMAE(_FixedEstimator):
    """_FixedEstimator that reports the MAE instead of the RMSE."""

    def prepare(self):
        self.metric = "mae"


class _NonDeterministicFixed(_FixedEstimator):
    deterministic = False


class _FailsOnTwoConstants(_FixedEstimator):
    def fit_one(self, problem, x0, rng):
        if problem.n_free == 2:
            raise RuntimeError("two constants")
        return super().fit_one(problem, x0, rng)


class _NonDeterministicMinimize(ScipyMinimize):
    """ScipyMinimize declared not deterministic, as a GPU estimator would be."""

    deterministic = False


class _NonDeterministicRanking(_RecordingRanking):
    name = "non_deterministic"

    @property
    def deterministic(self):
        return False


def _estimator(spec):
    return Settings(
        estimation={"estimator_class": spec if isinstance(spec, str) else f"{__name__}.{spec.__qualname__}"}
    )


def _fails_on_negative(predict, X, y):
    if np.any(predict(X) < 0):
        raise ValueError("negative prediction")
    return 1.0


class _SetupRecorder(RankingFunction):
    """Records its last setup's arguments on the class (the augmenter may set up a copy)."""

    name = "setup_recorder"
    setup_args: dict = {}

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        type(self).setup_args = dict(
            X=X, y=y, ground_truth=ground_truth, bk=background_knowledge, seed=seed, settings=settings
        )

    def score(self, expr):
        return RankingResult(score=7.0)


class _NeedsTargetsRecorder(_SetupRecorder):
    needs_targets = True


_AUGMENTERS = {
    "latex": lambda **kw: ExpressionToLatex(_sl, **kw),
    "simplifier": lambda **kw: ExpressionSimplifier(_sl, **kw),
    "holdout": lambda **kw: HoldoutMetric((_XH, _Y_OFF), **{"background_knowledge": BackgroundKnowledge(_sl), **kw}),
    "refit": lambda **kw: Refit(
        (_XH, _Y_OFF),
        **{"background_knowledge": BackgroundKnowledge(_sl), "settings": _estimator(_FixedEstimator), **kw},
    ),
    "filter": lambda **kw: ConstraintFilter([MaxTreeSize(9)], **{"symbol_library": _sl, **kw}),
}
_DEFAULT_AUGMENTERS = {
    "latex": lambda: ExpressionToLatex(_sl),
    "simplifier": lambda: ExpressionSimplifier(_sl),
    "holdout": lambda: HoldoutMetric((_XH, _Y_OFF)),
    "refit": lambda: Refit((_XH, _Y_OFF), settings=_estimator(_FixedEstimator)),
}
_BEST_KEY = {"latex": "best_expr_latex", "simplifier": "simplified_best_expr", "holdout": "best_value"}
_RESULT_KEY = {**_BEST_KEY, "refit": "num_refitted", "filter": "num_checked"}
_MODEL_KEY = {"latex": "expr_latex", "simplifier": "simplified_expr", "holdout": "value"}


class TestAllAugmenters:
    @pytest.mark.parametrize("aug", list(_AUGMENTERS))
    @pytest.mark.parametrize("scope", ["all", ["best", "all"]], ids=["all", "list-with-all"])
    def test_scope_all_on_compact_result_raises(self, aug, scope):
        """Scope "all", also in a list, raises on a compact result. (clause)"""
        result = _compact_result()
        augmenter = _AUGMENTERS[aug](scope=scope)
        with pytest.raises(ValueError, match=rf"\[{type(augmenter).__name__}\].*all"):
            augmenter.write_results(result)
        assert result.augmentations == {}
        assert result.top_models(1)[0].augmentations == {}

    @pytest.mark.parametrize("aug", list(_AUGMENTERS))
    @pytest.mark.parametrize(
        "scope, top_annotated, front_annotated",
        [("top", [True, True], [False, True]), ("pareto", [True, False], [True, True])],
        ids=["top", "pareto"],
    )
    def test_compact_result_annotates_copies_in_scope(self, aug, scope, top_annotated, front_annotated):
        """Compact result: both copies of a scoped model get data, others none. (clause)"""
        full = _scoped_models()
        top = full.top_models()
        summary = RunSummary(
            counts=full.counts,
            skips={},
            incumbents=[(dict.fromkeys(full.counts, 1), 0, top[0])],
            status_counts={count: full.status_counts(count) for count in ("proposed", "unique")},
            top_models=top,
            # As after saving and loading: the front holds its own copies.
            pareto_front=copy.deepcopy(full.pareto_front()),
        )
        result = dataclasses.replace(full, all_models=[], history=RunHistory(), summary=summary)
        augmenter = _AUGMENTERS[aug](scope=scope)
        augmenter.write_results(result)
        kept, front = result.top_models(), result.pareto_front()
        assert kept[0] is not front[1]
        assert [augmenter.name in m.augmentations for m in kept] == top_annotated
        assert [augmenter.name in m.augmentations for m in front] == front_annotated
        assert kept[0].augmentations[augmenter.name] == front[1].augmentations[augmenter.name]

    @pytest.mark.parametrize("aug", list(_BEST_KEY))
    @pytest.mark.parametrize(
        "scope, annotated",
        [("best", [False, False, False]), ("top", [True, True, False]), ("all", [True, True, True])],
        ids=["best", "top", "all"],
    )
    def test_scope_selects_annotated_models(self, aug, scope, annotated):
        """The result always gets data, the models only in scope. (clause)"""
        result = _three_models()
        augmenter = _AUGMENTERS[aug](scope=scope)
        augmenter.write_results(result)
        assert _BEST_KEY[aug] in result.augmentations[augmenter.name]
        assert [augmenter.name in m.augmentations for m in result.all_models] == annotated

    @pytest.mark.parametrize(
        "aug, name, annotated",
        [
            ("latex", "ExpressionToLatex", [True, True, False]),
            ("simplifier", "ExpressionSimplifier", [True, True, False]),
            ("holdout", "HoldoutMetric", [True, True, True]),
            ("refit", "refit", [True, True, True]),
        ],
        ids=["latex", "simplifier", "holdout", "refit"],
    )
    def test_default_scope_and_name(self, aug, name, annotated):
        """Default names and scopes: top; holdout and refit also pareto. (clause)"""
        result = _scoped_models()
        _DEFAULT_AUGMENTERS[aug]().write_results(result)
        assert set(result.augmentations) == {name}
        assert [name in m.augmentations for m in result.all_models] == annotated

    @pytest.mark.parametrize("aug", list(_BEST_KEY))
    def test_data_stored_under_name(self, aug):
        """Data is stored under the given name, tagged with its class. (clause)"""
        result = _three_models()
        augmenter = _AUGMENTERS[aug](scope="top", name="custom")
        augmenter.write_results(result)
        assert set(result.augmentations) == {"custom"}
        assert set(result.all_models[0].augmentations) == {"custom"}
        assert result.augmentations["custom"]["_type"].endswith(type(augmenter).__name__)
        assert result.all_models[0].augmentations["custom"]["_type"].endswith(type(augmenter).__name__)
        assert _MODEL_KEY[aug] in result.all_models[0].augmentations["custom"]

    @pytest.mark.parametrize("aug", list(_AUGMENTERS))
    @pytest.mark.parametrize(
        "scope, annotated",
        [
            ("pareto", [True, False, True]),
            (["best", "pareto"], [True, False, True]),
            (("top", "pareto"), [True, True, True]),
        ],
        ids=["pareto", "best-pareto", "top-pareto"],
    )
    def test_pareto_and_list_scopes(self, aug, scope, annotated):
        """Scope "pareto" covers the front, a list the models of each. (clause)"""
        result = _scoped_models()
        augmenter = _AUGMENTERS[aug](scope=scope)
        augmenter.write_results(result)
        assert _RESULT_KEY[aug] in result.augmentations[augmenter.name]
        assert [augmenter.name in m.augmentations for m in result.all_models] == annotated

    @pytest.mark.parametrize("aug", [*_BEST_KEY, "filter"])
    def test_reapplying_uses_next_free_name(self, aug):
        """Applying again adds name_1, name_2 and keeps earlier entries. (clause)"""
        result = _three_models()
        _AUGMENTERS[aug](scope="top", name="n").write_results(result)
        first = copy.deepcopy((result.augmentations["n"], result.all_models[0].augmentations["n"]))
        _AUGMENTERS[aug](scope="top", name="n").write_results(result)
        _AUGMENTERS[aug](scope="top", name="n").write_results(result)
        assert set(result.augmentations) == {"n", "n_1", "n_2"}
        assert [set(m.augmentations) for m in result.all_models] == [{"n", "n_1", "n_2"}] * 2 + [set()]
        assert (result.augmentations["n"], result.all_models[0].augmentations["n"]) == first

    @pytest.mark.parametrize("aug", list(_BEST_KEY))
    @pytest.mark.parametrize(
        "taken_on, scope, result_keys, model_keys",
        [
            ("result", "top", {"X", "X_1"}, [{"X_1"}, {"X_1"}, set()]),
            (1, "top", {"X_1"}, [{"X_1"}, {"X", "X_1"}, set()]),
            (0, "best", {"X"}, [{"X"}, set(), set()]),
        ],
        ids=["taken-on-result", "taken-on-in-scope-model", "taken-on-model-with-scope-best"],
    )
    def test_free_name_shared_by_result_and_models(self, aug, taken_on, scope, result_keys, model_keys):
        """One name free on the result and in-scope models is used by all. (clause)"""
        result = _three_models()
        owner = result if taken_on == "result" else result.all_models[taken_on]
        owner.augmentations["X"] = {"old": 1}
        _AUGMENTERS[aug](scope=scope, name="X").write_results(result)
        assert set(result.augmentations) == result_keys
        assert [set(m.augmentations) for m in result.all_models] == model_keys
        assert owner.augmentations["X"] == {"old": 1}

    @pytest.mark.parametrize(
        "aug, kwargs",
        [
            pytest.param("latex", {"verbose": True}, id="latex"),
            pytest.param("simplifier", {"verbose": True}, id="simplifier"),
            pytest.param("holdout", {}, id="holdout"),
        ],
    )
    def test_result_without_models_gets_entry_without_best_key(self, aug, kwargs):
        """A result without models gets an entry without the best key. (clause)"""
        # Even with verbose=True there is nothing to warn about: no conversion failed.
        result = EvalResult(all_models=[], history=RunHistory(), approach_name="")
        augmenter = _AUGMENTERS[aug](**kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            augmenter.write_results(result)
        assert augmenter.name in result.augmentations
        assert _BEST_KEY[aug] not in result.augmentations[augmenter.name]
        assert result.augmentations[augmenter.name]["_type"].endswith(type(augmenter).__name__)

    @pytest.mark.parametrize("aug, file", [("holdout", "r_holdout.npz"), ("refit", "r_refit.npz")])
    def test_to_dict_writes_data_file(self, aug, file, tmp_path, monkeypatch):
        """to_dict writes the data file and refers to it absolutely. (clause)"""
        monkeypatch.chdir(tmp_path)  # a relative directory: the stored path must still be absolute
        saved = _AUGMENTERS[aug]().to_dict("new", "r")
        path = tmp_path / "new" / file
        assert path.is_file()
        assert saved["data"] == str(path)

    @pytest.mark.parametrize(
        "aug, kwargs",
        [
            pytest.param("latex", {"scope": "all", "name": "mine", "verbose": True}, id="latex"),
            pytest.param(
                "simplifier",
                {
                    "scope": "all",
                    "name": "mine",
                    "verbose": True,
                    "rules": DefaultRules(exclude=["powers"]),
                    "fold": "keep",
                    "max_iterations": 5,
                    "max_time": 0.5,
                },
                id="simplifier",
            ),
            pytest.param(
                "holdout",
                {
                    "scope": "all",
                    "name": "mine",
                    "metric": "mae",
                    "refit_constants": True,
                    "seed": 3,
                    # No iterations: the refit stays at its start, which depends on the seed.
                    "settings": _MINIMIZE.replace(minimize={"max_iter": 0}),
                    "background_knowledge": BackgroundKnowledge(_sl, constant_bounds=(-4.0, 4.0)),
                },
                id="holdout",
            ),
            pytest.param(
                "refit",
                {
                    "scope": ["best", "all"],
                    "expressions": 2,
                    "name": "mine",
                    "seed": 3,
                    "settings": _MINIMIZE.replace(minimize={"max_iter": 0}),
                    "background_knowledge": BackgroundKnowledge(_sl, constant_bounds=(-4.0, 4.0)),
                },
                id="refit",
            ),
        ],
    )
    def test_round_trip_writes_same_data(self, aug, kwargs, tmp_path):
        """A JSON round trip keeps every setting and the written data. (implied)"""
        original = _AUGMENTERS[aug](**kwargs)
        restored = type(original).from_dict(json.loads(json.dumps(original.to_dict(str(tmp_path), "r"))))
        # Public settings (name, library, seed, settings, ...) are compared directly: a setting lost in the
        # saved form would otherwise only show in data that happens to depend on it.
        assert _settings(restored) == _settings(original)
        expected, actual = _three_models(), _three_models()
        original.write_results(expected)
        restored.write_results(actual)
        assert actual.augmentations == expected.augmentations
        assert [m.augmentations for m in actual.all_models] == [m.augmentations for m in expected.all_models]

    @pytest.mark.parametrize("cls", [ExpressionToLatex, ExpressionSimplifier])
    def test_round_trip_keeps_missing_library(self, cls, tmp_path):
        """symbol_library=None survives a JSON round trip. (implied)"""
        restored = cls.from_dict(json.loads(json.dumps(cls().to_dict(str(tmp_path), "r"))))
        assert restored.symbol_library is None

    @pytest.mark.parametrize(
        "cls, tokens, expected",
        [
            (ExpressionToLatex, ["X_0", "+", "X_1"], r"$\alpha + X_{1}$"),
            (ExpressionSimplifier, ["u", "+", "X_0"], "(u)+X_0"),
        ],
        ids=["latex", "simplifier"],
    )
    def test_without_any_library_uses_active(self, cls, tokens, expected):
        """No library on augmenter or result: the active one is used. (boundary)"""
        active = SymbolLibrary.default_symbols(2)
        active.add_symbol("X_0", "var", 1000, "X[:, 0]", r"\alpha")
        active.add_symbol("u", "lit", 5, "10.0")
        result = _result_of(ModelResult(tokens, 0.1))
        assert result.symbol_library is None
        with active:
            cls().write_results(result)
        assert list(result.augmentations[cls.__name__].values())[0] == expected

    @pytest.mark.parametrize("aug, version", [("latex", 2), ("simplifier", 3), ("holdout", 2), ("refit", 2)])
    def test_from_dict_unknown_format_version_raises(self, aug, version, tmp_path):
        """from_dict rejects an unknown format_version. (clause)"""
        augmenter = _AUGMENTERS[aug]()
        data = {**augmenter.to_dict(str(tmp_path), "r"), "format_version": version}
        with pytest.raises(ValueError, match="format"):
            type(augmenter).from_dict(data)

    @pytest.mark.parametrize("aug", list(_AUGMENTERS))
    @pytest.mark.parametrize(
        "scope, error",
        [
            ("every", ValueError),
            (["top", "every"], ValueError),
            ([], ValueError),
            (5, TypeError),
            (["top", 5], TypeError),
        ],
        ids=["unknown", "unknown-in-list", "empty-list", "int", "int-in-list"],
    )
    def test_invalid_scope_raises(self, aug, scope, error):
        """An invalid scope raises an error naming it. (clause; empty list: detail)"""
        with pytest.raises(error, match="scope"):
            _AUGMENTERS[aug](scope=scope)

    @pytest.mark.parametrize(
        "fmt, data, shown",
        [
            (ExpressionToLatex.format_eval_result, {"best_expr_latex": "$x$"}, ("$x$",)),
            (ExpressionToLatex.format_model_result, {"expr_latex": "$x$"}, ("$x$",)),
            (ExpressionSimplifier.format_eval_result, {"simplified_best_expr": "C*X_0"}, ("C*X_0",)),
            (ExpressionSimplifier.format_model_result, {"simplified_expr": "C*X_0"}, ("C*X_0",)),
            (
                HoldoutMetric.format_eval_result,
                {"best_value": 1.5, "metric": "rmse", "refit_constants": False},
                ("1.5", "rmse"),
            ),
            (
                HoldoutMetric.format_model_result,
                {"value": 1.5, "metric": "rmse", "refit_constants": False},
                ("1.5", "rmse"),
            ),
            (Refit.format_eval_result, {"num_refitted": 3}, ("3",)),
            (
                Refit.format_model_result,
                {"error": 0.25, "parameters": np.array([1.5]), "improved": True},
                ("error", "0.25", "1.5"),
            ),
        ],
        ids=[
            "latex-eval",
            "latex-model",
            "simplifier-eval",
            "simplifier-model",
            "holdout-eval",
            "holdout-model",
            "refit-eval",
            "refit-model",
        ],
    )
    def test_format_shows_value(self, fmt, data, shown):
        """format_* shows the stored values (and the metric). (clause)"""
        text = fmt(data)
        assert all(part in text for part in shown)

    @pytest.mark.parametrize(
        "fmt, data",
        [
            (ExpressionToLatex.format_eval_result, {}),
            (ExpressionToLatex.format_model_result, {}),
            (ExpressionSimplifier.format_eval_result, {}),
            (ExpressionSimplifier.format_model_result, {}),
            (HoldoutMetric.format_eval_result, {}),
            (HoldoutMetric.format_model_result, {}),
            (ExpressionToLatex.format_eval_result, {"best_expr_latex": ""}),
            (ExpressionToLatex.format_model_result, {"expr_latex": ""}),
            (ExpressionSimplifier.format_eval_result, {"simplified_best_expr": ""}),
            (ExpressionSimplifier.format_model_result, {"simplified_expr": ""}),
            (Refit.format_model_result, {"error": 0.25, "parameters": np.array([1.5]), "improved": False}),
        ],
        ids=[
            "latex-eval",
            "latex-model",
            "simplifier-eval",
            "simplifier-model",
            "holdout-eval",
            "holdout-model",
            "latex-eval-empty-string",
            "latex-model-empty-string",
            "simplifier-eval-empty-string",
            "simplifier-model-empty-string",
            "refit-model-not-improved",
        ],
    )
    def test_format_empty_without_value(self, fmt, data):
        """format_* returns "" without a value or an improvement. (clause)"""
        assert fmt(data) == ""

    @pytest.mark.parametrize("aug", ["latex", "simplifier"])
    def test_failed_conversion_leaves_key_out_silently(self, aug):
        """A failed conversion leaves its key out, silently. (clause)"""
        result = _result_of(ModelResult(["X_0", "+"], 0.1), ModelResult(["X_0", "*", "X_0"], 0.2))
        augmenter = _AUGMENTERS[aug](scope="all")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            augmenter.write_results(result)
        assert _BEST_KEY[aug] not in result.augmentations[augmenter.name]
        assert _MODEL_KEY[aug] not in result.all_models[0].augmentations.get(augmenter.name, {})
        assert _MODEL_KEY[aug] in result.all_models[1].augmentations[augmenter.name]

    @pytest.mark.parametrize("aug", ["latex", "simplifier"])
    @pytest.mark.parametrize(
        "tokens_by_rank",
        [(["X_0", "+"], ["X_0", "*", "X_0"]), (["X_0", "*", "X_0"], ["X_0", "+"])],
        ids=["best-fails", "model-fails"],
    )
    def test_failed_conversion_warns_when_verbose(self, aug, tokens_by_rank):
        """With verbose=True a failed conversion warns. (clause)"""
        # Errors 0.1 / 0.2: the first list is the best model.
        result = _result_of(ModelResult(tokens_by_rank[0], 0.1), ModelResult(tokens_by_rank[1], 0.2))
        with pytest.warns(UserWarning):
            _AUGMENTERS[aug](scope="all", verbose=True).write_results(result)

    @pytest.mark.parametrize("aug", ["latex", pytest.param("simplifier")])
    def test_failed_conversion_writes_no_model_entry(self, aug):
        """A model that failed conversion gets no entry at all. (detail)"""
        # Decided: no empty {"_type": ...} entry, the same in both augmenters.
        result = _result_of(ModelResult(["X_0", "*", "X_0"], 0.1), ModelResult(["X_0", "+"], 0.2))
        augmenter = _AUGMENTERS[aug](scope="all")
        augmenter.write_results(result)
        assert augmenter.name not in result.all_models[1].augmentations


class TestExpressionToLatex:
    def test_writes_latex_of_best_and_models(self):
        """best_expr_latex and expr_latex hold the expressions' LaTeX. (clause)"""
        result = _three_models()
        ExpressionToLatex(_sl, scope="top").write_results(result)
        assert result.augmentations["ExpressionToLatex"]["best_expr_latex"] == r"$C_{0} \cdot X_{1} - X_{0}$"
        assert result.all_models[1].augmentations["ExpressionToLatex"]["expr_latex"] == (
            Expression(["X_0", "*", "X_0"], symbol_library=_sl).to_latex()
        )

    @pytest.mark.parametrize(
        "own, on_result", [(True, False), (True, True), (False, True)], ids=["own", "own-over-result", "result"]
    )
    def test_uses_its_or_the_results_symbol_library(self, own, on_result):
        """The augmenter's library supplies the LaTeX templates, else the result's. (clause)"""
        custom = SymbolLibrary.default_symbols(2)
        custom.add_symbol("X_0", "var", 1000, "X[:, 0]", r"\alpha")
        result = _result_of(ModelResult(["X_0", "+", "X_1"], 0.1))
        result.symbol_library = custom if not own else (_sl if on_result else None)
        ExpressionToLatex(custom if own else None, scope="all").write_results(result)
        assert result.augmentations["ExpressionToLatex"]["best_expr_latex"] == r"$\alpha + X_{1}$"
        assert result.all_models[0].augmentations["ExpressionToLatex"]["expr_latex"] == r"$\alpha + X_{1}$"

    def test_one_augmenter_uses_each_results_library(self):
        """Without a library, each result's own library is used. (clause)"""
        custom = SymbolLibrary.default_symbols(2)
        custom.add_symbol("X_0", "var", 1000, "X[:, 0]", r"\alpha")
        first, second = (
            _result_of(ModelResult(["X_0", "+", "X_1"], 0.1)),
            _result_of(ModelResult(["X_0", "+", "X_1"], 0.1)),
        )
        first.symbol_library, second.symbol_library = custom, _sl
        augmenter = ExpressionToLatex()
        augmenter.write_results(first)
        augmenter.write_results(second)
        assert first.augmentations["ExpressionToLatex"]["best_expr_latex"] == r"$\alpha + X_{1}$"
        assert second.augmentations["ExpressionToLatex"]["best_expr_latex"] == (
            Expression(["X_0", "+", "X_1"], symbol_library=_sl).to_latex()
        )


class TestExpressionSimplifier:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, {"simplified_expr": "(C+C)*X_0"}),
            ({"fold": "keep"}, {"simplified_expr": "C*X_0", "folded": True}),
            ({"fold": "none"}, {"simplified_expr": "(C+C)*X_0"}),
            ({"max_iterations": 0}, {"simplified_expr": "C*X_0+X_1*X_0/X_1*C"}),
        ],
        ids=["default", "fold-keep", "fold-none", "no-iterations"],
    )
    def test_value_follows_simplify_settings(self, kwargs, expected):
        """Value is simplify's result joined; folded only with folding. (clause)"""
        result = _result_of(ModelResult(_SIMPLIFY_TOKENS, 0.1))
        ExpressionSimplifier(_sl, scope="all", **kwargs).write_results(result)
        model_data = result.all_models[0].augmentations["ExpressionSimplifier"]
        assert {k: v for k, v in model_data.items() if k != "_type"} == expected
        assert result.augmentations["ExpressionSimplifier"]["simplified_best_expr"] == expected["simplified_expr"]

    @pytest.mark.parametrize(
        "model, library, kwargs, expected",
        [
            (
                ModelResult(
                    ["sin", "(", "C_1", "*", "X_0", ")", "+", "C_1", "*", "3"],
                    0.1,
                    free_constants=(_fix("C_1", 2.0),),
                ),
                _sl,
                {},
                "sin(C_1*X_0)+6",
            ),
            (ModelResult(["u", "+", "X_0"], 0.1), _LIB_WITH_U, {}, "(u)+X_0"),  # simplify parenthesises a literal
            (ModelResult(["X_0", "*", "X_0"], 0.1), _sl, {"rules": DefaultRules(exclude=["powers"])}, "X_0*X_0"),
        ],
        ids=["model-specs", "own-library", "rules"],
    )
    def test_simplifies_with_model_specs_library_and_rules(self, model, library, kwargs, expected):
        """Uses the model's free_constants, its own library and rules. (clause)"""
        result = _result_of(copy.deepcopy(model))  # parameters are shared by every run of the test
        ExpressionSimplifier(library, scope="all", **kwargs).write_results(result)
        assert result.all_models[0].augmentations["ExpressionSimplifier"]["simplified_expr"] == expected

    @pytest.mark.parametrize(
        "own, on_result",
        [(_LIB_WITH_U, None), (_LIB_WITH_U, _sl), (None, _LIB_WITH_U)],
        ids=["own", "own-over-result", "result"],
    )
    def test_simplifies_with_its_or_the_results_symbol_library(self, own, on_result):
        """The augmenter's library parses the models, else the result's. (clause)"""
        result = _result_of(ModelResult(["u", "+", "X_0"], 0.1))  # "u" is unknown to _sl
        result.symbol_library = on_result
        ExpressionSimplifier(own, scope="all").write_results(result)
        assert result.augmentations["ExpressionSimplifier"]["simplified_best_expr"] == "(u)+X_0"
        assert result.all_models[0].augmentations["ExpressionSimplifier"]["simplified_expr"] == "(u)+X_0"

    @pytest.mark.parametrize(
        "fmt, data, marked",
        [
            (ExpressionSimplifier.format_eval_result, {"simplified_best_expr": "C*X_0", "folded": True}, True),
            (ExpressionSimplifier.format_eval_result, {"simplified_best_expr": "C*X_0"}, False),
            (ExpressionSimplifier.format_model_result, {"simplified_expr": "C*X_0", "folded": True}, True),
            (ExpressionSimplifier.format_model_result, {"simplified_expr": "C*X_0"}, False),
        ],
        ids=["eval-folded", "eval-plain", "model-folded", "model-plain"],
    )
    def test_format_marks_folded(self, fmt, data, marked):
        """format_* marks a folded expression. (clause)"""
        assert ("folded" in fmt(data)) is marked

    @pytest.mark.parametrize(
        "kwargs, reference",
        [({"max_iterations": np.int64(0)}, {"max_iterations": 0}), ({"max_nodes": 0}, {"max_nodes": 0})],
        ids=["numpy-int", "max-nodes-zero"],
    )
    def test_limit_edge_values_accepted(self, kwargs, reference):
        """Numpy ints and max_nodes=0 are valid limits. (detail)"""
        result = _result_of(ModelResult(_SIMPLIFY_TOKENS, 0.1))
        ExpressionSimplifier(_sl, scope="all", **kwargs).write_results(result)
        expected = "".join(simplify(_SIMPLIFY_TOKENS, _sl, **reference).tokens)
        assert result.all_models[0].augmentations["ExpressionSimplifier"]["simplified_expr"] == expected

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"max_iterations": -1}, ValueError, "max_iterations"),
            ({"max_nodes": -1}, ValueError, "max_nodes"),
            ({"max_time": 0}, ValueError, "max_time"),
            ({"max_time": float("nan")}, ValueError, "max_time"),
            ({"max_time": True}, ValueError, "max_time"),
            ({"max_iterations": True}, ValueError, "max_iterations"),
            ({"max_nodes": "10"}, ValueError, "max_nodes"),
            ({"fold": 1}, TypeError, "fold"),
            ({"fold": "bogus"}, ValueError, "fold"),
            ({"rules": "x"}, TypeError, "rules"),
            ({"fold_aware": "yes"}, TypeError, "fold_aware"),
        ],
        ids=[
            "negative-iterations",
            "negative-nodes",
            "zero-time",
            "nan-time",
            "bool-time",
            "bool-iterations",
            "str-nodes",
            "int-fold",
            "unknown-fold",
            "str-rules",
            "str-fold-aware",
        ],
    )
    def test_invalid_settings_raise(self, kwargs, error, match):
        """An invalid setting raises an error naming it. (clause)"""
        with pytest.raises(error, match=match):
            ExpressionSimplifier(_sl, **kwargs)

    @pytest.mark.parametrize("version", [{}, {"format_version": 1}], ids=["without-version", "version-1"])
    def test_from_dict_format_1_uses_defaults(self, version):
        """A format-1 dict (with or without version) gets default settings. (detail)"""
        saved = ExpressionSimplifier(_sl, scope="all", fold="keep", max_iterations=0).to_dict("", "")
        format_1 = {**{key: saved[key] for key in ("name", "symbol_library", "scope", "verbose")}, **version}
        result = _result_of(ModelResult(_SIMPLIFY_TOKENS, 0.1))
        ExpressionSimplifier.from_dict(format_1).write_results(result)
        model_data = result.all_models[0].augmentations["ExpressionSimplifier"]
        assert model_data["simplified_expr"] == "(C+C)*X_0"
        assert "folded" not in model_data

    def test_settings_reach_simplify_after_round_trip(self):
        """Saved rules, limits and fold reach simplify unchanged. (clause)"""
        # "As in simplify": max_time and fold_aware cannot be observed from the output, so spy on simplify.
        original = ExpressionSimplifier(
            _sl, scope="top", rules=DefaultRules(exclude=["powers"]), max_iterations=5, max_nodes=500, max_time=0.5,
            fold="keep", fold_aware=False,
        )  # fmt: skip
        restored = ExpressionSimplifier.from_dict(json.loads(json.dumps(original.to_dict("", ""))))
        with patch("SRToolkit.evaluation.result_augmentation.simplify", wraps=simplify) as spy:
            restored.write_results(_result_of(ModelResult(["X_0", "*", "X_0"], 0.1)))
        kwargs = spy.call_args.kwargs
        assert {k: kwargs[k] for k in ("max_iterations", "max_nodes", "max_time", "fold", "fold_aware")} == {
            "max_iterations": 5,
            "max_nodes": 500,
            "max_time": 0.5,
            "fold": "keep",
            "fold_aware": False,
        }
        assert kwargs["rules"].to_dict() == DefaultRules(exclude=["powers"]).to_dict()

    # Reason: regression (a panic in egglog is a pyo3 PanicException, a BaseException, and crashed the run).
    def test_simplification_panic_verbose_warns(self):
        """A BaseException panic in simplify becomes a warning. (regression)"""

        class PanicException(BaseException):
            pass

        result = _result_of(ModelResult(_BEST_EXPR, 0.1))
        with patch("SRToolkit.evaluation.result_augmentation.simplify", side_effect=PanicException("boom")):
            with pytest.warns(UserWarning, match="Unable to simplify"):
                ExpressionSimplifier(_sl, scope="best", verbose=True).write_results(result)

    def test_simplification_keyboard_interrupt_propagates(self):
        """Ctrl-C during simplification is not swallowed. (implied)"""
        result = _result_of(ModelResult(_BEST_EXPR, 0.1))
        with patch("SRToolkit.evaluation.result_augmentation.simplify", side_effect=KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                ExpressionSimplifier(_sl, scope="best").write_results(result)

    def test_from_dict_unimportable_rules_raises(self):
        """from_dict raises ImportError for an unimportable rules class. (clause)"""
        saved = ExpressionSimplifier(_sl).to_dict("", "")
        saved["rules"] = {**saved["rules"], "rules_class": "no_such_module.Rules"}
        with pytest.raises(ImportError, match="no_such_module"):
            ExpressionSimplifier.from_dict(saved)


# y = 2x on x = 1, 2, 3, so _FixedEstimator's constant 2 is exact for C*X_0.
_Y3 = 2 * _X3[:, 0]


def _refit(models, data=(_X3, _Y3), estimator=_FixedEstimator, **kwargs):
    """Refit *models* (scope "all" unless overridden) with a stub estimator; return the result."""
    result = _result_of(*models)
    defaults = {"scope": "all", "background_knowledge": BackgroundKnowledge(_sl1), "settings": _estimator(estimator)}
    Refit(data, **{**defaults, **kwargs}).write_results(result)
    return result


class TestRefit:
    @pytest.mark.parametrize(
        "estimator, deterministic",
        [(_FixedEstimator, "absent"), (_NonDeterministicFixed, False)],
        ids=["deterministic", "not-deterministic"],
    )
    def test_stores_new_constants_and_changes_nothing_else(self, estimator, deterministic):
        """Adds constants, error and improved; the result itself stays. (clause)"""
        result = EvalResult(
            all_models=[
                ModelResult(["C", "*", "X_0", "*", "X_0"], 0.1, parameters=np.array([1.0])),
                ModelResult(["C", "*", "X_0"], 0.2, parameters=np.array([3.0])),
            ],
            history=RunHistory.from_calls([0, 1]),
            approach_name="",
            success_threshold=0.05,
        )
        before = result.to_dict()
        Refit((_X3, _Y3), background_knowledge=BackgroundKnowledge(_sl1), settings=_estimator(estimator)).write_results(
            result
        )
        kept, improved = (m.augmentations["refit"] for m in result.all_models)
        np.testing.assert_array_equal(kept["parameters"], [1.0])
        assert kept["error"] == pytest.approx(np.sqrt(10 / 3))  # x^2 - 2x = -1, 0, 3
        assert kept["improved"] is False
        np.testing.assert_array_equal(improved["parameters"], [2.0])
        assert improved["error"] == pytest.approx(0.0, abs=1e-12)
        assert improved["improved"] is True
        entry = result.augmentations["refit"]
        assert entry["num_refitted"] == 2  # both models are in "top" and in "pareto"
        assert entry.get("deterministic", "absent") == deterministic
        bare_models = [dataclasses.replace(m, augmentations={}) for m in result.all_models]
        assert dataclasses.replace(result, all_models=bare_models, augmentations={}).to_dict() == before
        assert result.best_expr == "C*X_0*X_0" and not result.success

    # C*X_0 on x = 1, 1, 1, 1; the refit puts C at 2 and reports the MAE. By the RMSE, the first two
    # cases would turn around: 1.73 -> 2 and 2 -> 1.73. For y = 0 the MAE is C itself.
    @pytest.mark.parametrize(
        "y, old, constant, error, improved",
        [
            ([2.0, 2.0, 2.0, 6.0], 3.0, 2.0, 1.0, True),
            ([1.0, 1.0, 1.0, 5.0], 1.0, 1.0, 1.0, False),
            ([0.0, 0.0, 0.0, 0.0], 2 * (1 + 5e-7), 2 * (1 + 5e-7), 2 * (1 + 5e-7), False),
            ([0.0, 0.0, 0.0, 0.0], 2 * (1 + 1e-5), 2.0, 2.0, True),
            ([2.0, 2.0, 2.0, 2.0], 2.0, 2.0, 0.0, False),
        ],
        ids=["better-by-own-measure", "worse-by-own-measure", "better-by-5e-7", "better-by-1e-5", "already-exact"],
    )
    def test_keeps_constants_unless_refit_is_better(self, y, old, constant, error, improved):
        """Constants change only if better by the estimator's measure. (clause, detail)"""
        # Decided: better means by more than 1e-6 relative. The search error (2) plays no role.
        model = ModelResult(["C", "*", "X_0"], 2.0, parameters=np.array([old]))
        result = _refit([model], data=(np.ones((4, 1)), np.array(y)), estimator=_FixedByMAE)
        entry = result.all_models[0].augmentations["refit"]
        np.testing.assert_allclose(entry["parameters"], [constant], rtol=1e-12)
        assert entry["error"] == pytest.approx(error, rel=1e-12)
        assert entry["improved"] is improved

    @pytest.mark.parametrize(
        "kwargs, refitted, count",
        [
            ({}, [True, False, True, False, True, False], 3),
            ({"expressions": 2}, [False, False, True, False, True, False], 2),
            ({"scope": "best"}, [False, False, True, False, False, False], 1),
        ],
        ids=["all", "two", "best"],
    )
    def test_refits_lowest_errors_that_have_constants(self, kwargs, refitted, count):
        """Refits the lowest errors; without constants to fit: skipped. (clause)"""
        result = _refit(
            [
                ModelResult(["C", "+", "X_0"], 0.5),
                ModelResult(["X_0"], 0.2),
                ModelResult(["C", "*", "X_0", "*", "X_0"], 0.1),
                ModelResult(_E, 0.3, free_constants=(_fix("C_0", 1.0),)),
                ModelResult(["C", "*", "X_0"], 0.4),
                ModelResult(["C", "-", "X_0"], float("inf"), status="undefined"),
            ],
            **kwargs,
        )
        assert ["refit" in m.augmentations for m in result.all_models] == refitted
        assert result.augmentations["refit"]["num_refitted"] == count

    # sqrt(C - X_0) is undefined at x = 3 for the refit's C = 2. At C = 10 its error is the RMSE of
    # sqrt([9, 8, 7]) - [2, 4, 6] = 2.131006590734. sqrt(C + X_0) is undefined at C = -5, and its error
    # at C = 2 is the RMSE of sqrt([3, 4, 5]) - [2, 4, 6].
    @pytest.mark.parametrize(
        "tokens, old, warns, entry",
        [
            (["C", "*", "X_0", "+", "C"], [1.0, 1.0], lambda: pytest.warns(UserWarning), None),
            (["sqrt", "(", "C", "-", "X_0", ")"], [10.0], nullcontext, ([10.0], 2.131006590734, False)),
            (["sqrt", "(", "C", "-", "X_0", ")"], None, nullcontext, None),
            (
                ["sqrt", "(", "C", "+", "X_0", ")"],
                [-5.0],
                nullcontext,
                ([2.0], np.sqrt(((np.sqrt(3) - 2) ** 2 + (2 - 4) ** 2 + (np.sqrt(5) - 6) ** 2) / 3), True),
            ),
        ],
        ids=["raises", "undefined-old-kept", "undefined-no-constants", "undefined-old-replaced"],
    )
    def test_failed_fit(self, tokens, old, warns, entry):
        """A fit that raises warns, without an entry; undefined ones never win. (clause)"""
        failing = ModelResult(tokens, 0.1, parameters=None if old is None else np.array(old))
        other = ModelResult(["C", "*", "X_0"], 0.2, parameters=np.array([3.0]))
        with warns():
            # wide bounds, so that the old constant 10 is a valid one
            bk = BackgroundKnowledge(_sl1, constant_bounds=(-20.0, 20.0))
            result = _refit([failing, other], estimator=_FailsOnTwoConstants, background_knowledge=bk)
        data = failing.augmentations.get("refit")
        stored = data and (list(data["parameters"]), pytest.approx(data["error"]), data["improved"])
        assert stored == entry
        assert result.augmentations["refit"]["num_refitted"] == (1 if entry is None else 2)
        np.testing.assert_array_equal(other.augmentations["refit"]["parameters"], [2.0])

    @pytest.mark.parametrize(
        "kwargs, make_reference",
        [
            ({}, lambda X, y: ThoroughLevenbergMarquardt(X, y, seed=0)),
            (
                {
                    "settings": _MINIMIZE.replace(minimize={"max_iter": 0}),
                    "seed": 3,
                    "background_knowledge": BackgroundKnowledge(_sl1, constant_bounds=(10.0, 20.0)),
                },
                # no iterations: the constants stay at their start, which depends on the seed and the bounds
                lambda X, y: ScipyMinimize(
                    X, y, _sl1, 3, _MINIMIZE.replace(minimize={"max_iter": 0}), uniform_default((10.0, 20.0))
                ),
            ),
        ],
        ids=["default", "custom"],
    )
    def test_fit_follows_settings_seed_and_background(self, kwargs, make_reference):
        """The fit is the estimator's own; by default "thorough", seed 0. (clause)"""
        # "thorough" and the usual default estimator end at different, equally good constants here.
        tokens = ["C", "*", "sin", "(", "C", "*", "X_0", "+", "C", ")"]
        X = np.linspace(1, 5, 50)[:, None]
        y = 2 * np.sin(4.3 * X[:, 0] + 1)
        error, parameters = make_reference(X, y).estimate_parameters(tokens)
        result = _result_of(ModelResult(tokens, 0.1))
        Refit((X, y), **kwargs).write_results(result)
        entry = result.all_models[0].augmentations["refit"]
        np.testing.assert_allclose(entry["parameters"], parameters, rtol=1e-12)
        assert entry["error"] == pytest.approx(error, rel=1e-9, abs=1e-12)

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"expressions": 0}, ValueError, "expressions"),
            ({"data": (_X3, _Y3[:2])}, ValueError, r"\by\b"),
            ({"data": (_X3, _Y3[:, None])}, ValueError, r"\by\b"),
            ({"background_knowledge": _sl1}, TypeError, "background_knowledge"),
            ({"settings": {}}, TypeError, "settings"),
            ({"settings": _estimator("SRToolkit.utils.settings.Settings")}, TypeError, "ParameterEstimator"),
            ({"settings": _estimator("no_such_pkg.Est")}, ImportError, "no_such_pkg"),
        ],
        ids=[
            "zero-expressions",
            "y-too-short",
            "y-2d",
            "bk-library",
            "settings-dict",
            "not-an-estimator",
            "unimportable-estimator",
        ],
    )
    def test_refit_invalid_arguments_raise(self, kwargs, error, match):
        """Invalid arguments raise an error naming them. (clause)"""
        with pytest.raises(error, match=match):
            Refit(**{"data": (_X3, _Y3), **kwargs})


# log(X_0 - 4*X_1): the argument is -10, 0, -20 on _XH, so the log is undefined everywhere.
_LOG_NEGATIVE = ["log", "(", "X_0", "-", "X_1", "-", "X_1", "-", "X_1", "-", "X_1", ")"]


def _value(result, index=0):
    return result.all_models[index].augmentations["HoldoutMetric"]["value"]


class TestHoldoutMetric:
    @pytest.mark.parametrize(
        "metric, expected",
        [
            ("rmse", np.sqrt(2.0)),
            ("mse", 2.0),
            ("mae", 4.0 / 3.0),
            ("r2", 1.0 - 54.0 / 1014.0),
            ("nrmse", np.sqrt(2.0) / np.std(_Y_OFF)),
        ],
    )
    def test_builtin_metric_scores_with_search_constants(self, metric, expected):
        """A built-in metric scores the model with the search's constants. (clause)"""
        result = _holdout([_best_fit(), ModelResult(["X_0", "*", "X_0"], 0.2)], metric=metric)
        assert _value(result) == pytest.approx(expected)
        assert result.augmentations["HoldoutMetric"]["best_value"] == _value(result)

    def test_callable_metric_gets_predict_and_holdout_data(self):
        """A callable gets predict, X and y. (clause)"""
        assert _value(_holdout([_best_fit()], metric=max_abs_error)) == pytest.approx(2.0)

    @pytest.mark.parametrize(
        "make_metric, label",
        [
            (lambda: "rmse", "rmse"),
            (_SetupRecorder, "setup_recorder"),
            (lambda: max_abs_error, "max_abs_error"),
            (lambda: functools.partial(max_abs_error), "custom"),
        ],
        ids=["string", "ranking", "function", "partial"],
    )
    def test_metric_label(self, make_metric, label):
        """ "metric" is the name, ranking name, __name__ or "custom". (clause)"""
        result = _holdout([_best_fit()], metric=make_metric())
        assert result.augmentations["HoldoutMetric"]["metric"] == label
        assert result.all_models[0].augmentations["HoldoutMetric"]["metric"] == label

    @pytest.mark.parametrize(
        "model, refit, expected",
        [
            (_best_fit(), False, np.sqrt(35.0 / 3.0)),
            (_best_fit(), True, 0.0),
            (ModelResult(["C", "*", "X_1", "-", "X_0"], 0.1), False, 0.0),
        ],
        ids=["reuse", "refit", "no-params"],
    )
    def test_refit_fits_constants_on_holdout(self, model, refit, expected):
        """refit_constants fits C on held-out data (as does a missing one). (clause)"""
        # parameters are shared by every run of the test
        result = _holdout([copy.deepcopy(model)], data=(_XH, 3 * _XH[:, 1] - _XH[:, 0]), refit_constants=refit)
        assert _value(result) == pytest.approx(expected, abs=1e-6)
        assert result.augmentations["HoldoutMetric"]["refit_constants"] is refit
        assert result.all_models[0].augmentations["HoldoutMetric"]["refit_constants"] is refit

    # Search: C = 3; the Refit puts C at 2. Held-out targets for C = 2 (_TRUTH) or C = 3 (_THREE): one C
    # scored on the other's targets has residuals +-X_1 = [3, 1, 5], RMSE sqrt(35/3).
    @pytest.mark.parametrize(
        "old, refit_y, estimator, y, kwargs, value, refitted, deterministic",
        [
            ([3.0], _TRUTH, _FixedEstimator, _TRUTH, {}, 0.0, True, "absent"),
            ([3.0], _TRUTH, _NonDeterministicFixed, _TRUTH, {}, 0.0, True, False),
            ([3.0], _THREE, _NonDeterministicFixed, _TRUTH, {}, np.sqrt(35 / 3), "absent", "absent"),
            (None, _TRUTH, _FixedEstimator, _THREE, {}, np.sqrt(35 / 3), True, "absent"),
            ([3.0], _TRUTH, _FixedEstimator, _THREE, {"refit_constants": True}, 0.0, "absent", "absent"),
        ],
        ids=[
            "improved",
            "not-reproducible",
            "not-reproducible-not-improved",
            "no-search-constants",
            "refit-on-held-out",
        ],
    )
    def test_scores_with_the_constants_of_a_refit(
        self, old, refit_y, estimator, y, kwargs, value, refitted, deterministic
    ):
        """Scores with a Refit's constants, marked where it improved them. (clause)"""
        result = _result_of(ModelResult(_BEST_EXPR, 0.1, parameters=None if old is None else np.array(old)))
        bk = BackgroundKnowledge(_sl)
        Refit((_XH, refit_y), background_knowledge=bk, settings=_estimator(estimator)).write_results(result)
        HoldoutMetric((_XH, y), background_knowledge=bk, **kwargs).write_results(result)
        entry, model_entry = (o.augmentations["HoldoutMetric"] for o in (result, result.all_models[0]))
        assert entry["best_value"] == pytest.approx(value, abs=1e-6)
        assert model_entry["value"] == pytest.approx(value, abs=1e-6)
        assert entry.get("refitted", "absent") == refitted
        assert model_entry.get("refitted", "absent") == refitted
        assert entry.get("deterministic", "absent") == deterministic

    @pytest.mark.parametrize(
        "last_scope, second_value, second_refitted",
        [("all", 0.0, True), ("best", 3 * np.sqrt(35 / 3), "absent")],
        ids=["last-covers-both", "last-covers-best-only"],
    )
    def test_uses_last_refit_after_save_and_load(self, last_scope, second_value, second_refitted):
        """The last Refit counts, also on a loaded result. (clause, detail)"""
        # Decided: a model the last Refit did not cover is scored with the constants in the results (C = 5),
        # not with those of an earlier Refit (C = 4, RMSE 2*sqrt(35/3)).
        result = _result_of(
            ModelResult(["C", "*", "X_1", "-", "X_0"], 0.1, parameters=np.array([5.0])),
            ModelResult(["X_1", "*", "C", "-", "X_0"], 0.2, parameters=np.array([5.0])),
        )
        bk = BackgroundKnowledge(_sl)
        Refit((_XH, _TRUTH), "all", background_knowledge=bk, settings=_estimator(_FixedAtFour)).write_results(result)
        Refit((_XH, _TRUTH), last_scope, background_knowledge=bk, settings=_estimator(_FixedEstimator)).write_results(
            result
        )
        assert set(result.augmentations) == {"refit", "refit_1"}
        loaded = EvalResult.from_dict(json.loads(json.dumps(result.to_dict())))
        HoldoutMetric((_XH, _TRUTH), scope="all", background_knowledge=bk).write_results(loaded)
        assert _values(loaded) == pytest.approx([0.0, second_value], abs=1e-9)
        entries = [m.augmentations["HoldoutMetric"] for m in loaded.all_models]
        assert [e.get("refitted", "absent") for e in entries] == [True, second_refitted]

    def test_refit_uses_settings(self):
        """Settings reach the held-out fit of a string metric. (clause)"""
        # Differential: equals a ParameterEstimator with the same settings and seed; with max_iter=0 the
        # constant stays at its start, far from the exact fit.
        settings = _MINIMIZE.replace(minimize={"max_iter": 0})
        expected, _ = ScipyMinimize(_XH, _TRUTH, _sl, 0, settings, uniform_default((-5, 5))).estimate_parameters(
            _BEST_EXPR
        )
        assert expected > 1e-3
        result = _holdout([_best_fit()], data=(_XH, _TRUTH), settings=settings, refit_constants=True)
        assert _value(result) == pytest.approx(expected, rel=1e-9)

    def test_refit_uses_named_estimator(self):
        """The refit uses the estimator the settings name. (clause)"""
        # _FixedEstimator puts C = 2 on y = 3x: residuals -x, RMSE sqrt(14/3); its own loss -1 is not stored.
        result = _result_of(ModelResult(["C", "*", "X_0"], 0.0, parameters=np.array([3.0])))
        HoldoutMetric(
            (_X3, 3 * _X3[:, 0]),
            scope="all",
            background_knowledge=BackgroundKnowledge(_sl1),
            settings=_estimator(_FixedEstimator),
            refit_constants=True,
        ).write_results(result)
        assert _value(result) == pytest.approx(np.sqrt(14 / 3), rel=1e-12)

    # Data: X_1 = [3, 1, 5], held-out targets _Y_OFF; _best_fit has its search constant, the other
    # model none (fitted on the held-out data unless it has no constants).
    @pytest.mark.parametrize(
        "models, kwargs, expected",
        [
            ([_best_fit], {"refit_constants": True}, "absent"),
            ([_best_fit], {"refit_constants": True, "settings": _estimator(_NonDeterministicMinimize)}, False),
            ([_best_fit], {"metric": _NonDeterministicRanking()}, False),
            ([lambda: ModelResult(_BEST_EXPR, 0.1)], {"settings": _estimator(_NonDeterministicMinimize)}, False),
            (
                [lambda: ModelResult(_OTHER_EXPR, 0.1)],
                {"refit_constants": True, "settings": _estimator(_NonDeterministicMinimize)},
                "absent",
            ),
            ([], {"refit_constants": True, "settings": _estimator(_NonDeterministicMinimize)}, "absent"),
        ],
        ids=[
            "refit-default",
            "refit-nondet",
            "ranking-nondet",
            "fit-missing-params-nondet",
            "no-fit-nondet",
            "no-models-nondet",
        ],
    )
    def test_entry_marked_when_not_reproducible(self, models, kwargs, expected):
        """deterministic: False only if a stored value came from a nondet fit. (clause)"""
        entry = _holdout([make() for make in models], **kwargs).augmentations["HoldoutMetric"]
        assert entry.get("deterministic", "absent") == expected

    def test_constant_free_model_scored_directly(self):
        """A model without constants is evaluated as is. (boundary)"""
        # a fit by the non-deterministic estimator would mark the entry, so no mark means no fit
        result = _holdout(
            [ModelResult(["X_1", "+", "X_1", "-", "X_0"], 0.1)],
            refit_constants=True,
            settings=_estimator(_NonDeterministicMinimize),
        )
        assert _value(result) == pytest.approx(np.sqrt(2.0))
        assert "deterministic" not in result.all_models[0].augmentations["HoldoutMetric"]

    def test_ranking_metric_setup_and_score(self):
        """A ranking is set up on the held-out task and scores models. (clause)"""
        gt = Expression(["X_0", "+", "C_0"], free_constants=[_fix("C_0", 1.0)])
        bk = BackgroundKnowledge(_sl)
        settings = Settings(bed={"num_points_sampled": 3})
        ranking = _SetupRecorder()
        result = _holdout([_best_fit()], metric=ranking, ground_truth=gt, background_knowledge=bk, settings=settings)
        args = _SetupRecorder.setup_args
        np.testing.assert_array_equal(args["X"], _XH)
        np.testing.assert_array_equal(args["y"], _Y_OFF)
        assert args["ground_truth"] == gt and args["ground_truth"].symbol_library is bk.symbol_library
        assert [c.to_dict() for c in args["ground_truth"].free_constants] == [_fix("C_0", 1.0).to_dict()]
        assert args["bk"] is bk and args["settings"] is settings and args["seed"] == 0
        assert _value(result) == 7.0

    @pytest.mark.parametrize(
        "settings, seed",
        [(Settings(), 4), (Settings(evaluator={"ranking_seed": 5}), 5)],
        ids=["unset", "set"],
    )
    def test_ranking_seed_overrides_seed_for_ranking(self, settings, seed):
        """settings.evaluator.ranking_seed overrides seed for a ranking. (clause)"""
        HoldoutMetric((_XH, _Y_OFF), metric=_SetupRecorder(), settings=settings, seed=4)
        assert _SetupRecorder.setup_args["seed"] == seed

    def test_refit_seed_ignores_ranking_seed(self, fit_starts):
        """A string-metric refit is seeded by seed only, not ranking_seed. (detail)"""
        _holdout([_best_fit()], refit_constants=True, seed=0, settings=_MINIMIZE.replace(evaluator={"ranking_seed": 5}))
        _holdout([_best_fit()], refit_constants=True, seed=0, settings=_MINIMIZE)
        _holdout([_best_fit()], refit_constants=True, seed=1, settings=_MINIMIZE)
        assert len(fit_starts) == 3
        np.testing.assert_array_equal(fit_starts[0], fit_starts[1])
        assert not np.array_equal(fit_starts[0], fit_starts[2])

    def test_seed_none_gives_fresh_starts(self, fit_starts):
        """seed=None draws fresh random starts, as ParameterEstimator. (detail)"""
        _holdout([_best_fit()], refit_constants=True, seed=None, settings=_MINIMIZE)
        _holdout([_best_fit()], refit_constants=True, seed=None, settings=_MINIMIZE)
        assert len(fit_starts) == 2
        assert not np.array_equal(fit_starts[0], fit_starts[1])

    def test_fit_uses_background_knowledge_default_constant(self):
        """Fits use the bk default_constant, not the result's. (clause)"""
        result = EvalResult(
            all_models=[ModelResult(["C", "*", "X_1", "-", "X_0"], 0.1)],
            history=RunHistory.from_calls([0]),
            approach_name="",
            default_constant=uniform_default((-100.0, 100.0)),
        )
        bk = BackgroundKnowledge(_sl, constant_bounds=(2.5, 2.6))
        HoldoutMetric((_XH, _TRUTH), scope="all", background_knowledge=bk).write_results(result)
        assert _value(result) == pytest.approx(0.5 * np.sqrt(35.0 / 3.0), rel=1e-3)

    @pytest.mark.parametrize(
        "make_kwargs",
        [lambda: {}, lambda: {"refit_constants": True}, lambda: {"metric": _SetupRecorder()}],
        ids=["rmse", "refit", "ranking"],
    )
    def test_unscorable_model_gets_nan_without_warning(self, make_kwargs):
        """A model the search could not score gets nan, no warning. (clause)"""
        rejected = ModelResult(["X_0", "*", "X_0"], float("inf"), status="error")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _holdout([_best_fit(), rejected], **make_kwargs())
        assert np.isfinite(_value(result, 0))
        assert np.isnan(_value(result, 1))

    @pytest.mark.parametrize(
        "bad_tokens, metric",
        [
            pytest.param(["X_0", "+"], "rmse", id="unparseable"),
            pytest.param(["X_0", "-", "X_1"], _fails_on_negative, id="raising-callable"),
            pytest.param(["C", "*"] + _LOG_NEGATIVE, "rmse", id="non-finite-fit"),
            pytest.param(_LOG_NEGATIVE, "rmse", id="non-finite-eval"),
        ],
    )
    def test_failure_on_holdout_gets_nan_and_warns(self, bad_tokens, metric):
        """A model failing on held-out data gets nan and a warning. (clause)"""
        # The bad model has no parameters: "non-finite-fit" is fitted, "non-finite-eval" is
        # constant-free and evaluated directly. It comes first: the model after it is still scored.
        with pytest.warns(UserWarning):
            result = _holdout([ModelResult(bad_tokens, 0.1), ModelResult(["X_0", "*", "X_0"], 0.2)], metric=metric)
        assert np.isnan(_value(result, 0))
        assert np.isfinite(_value(result, 1))

    @pytest.mark.parametrize(
        "model, y",
        [
            (ModelResult(["X_0"], 0.1, parameters=np.array([])), _XH[:, 1]),
            (ModelResult(["C", "*", "X_0"], 0.1), 2 * _XH[:, 1]),
        ],
        ids=["reuse", "fit"],
    )
    def test_uses_background_knowledge_symbol_library(self, model, y):
        """The bk's symbol library compiles, fits and scores models. (clause)"""
        # The custom library maps X_0 to column 1, so only its reading gives a perfect fit.
        library = SymbolLibrary.default_symbols(2)
        library.add_symbol("X_0", "var", 1000, "X[:, 1]", "X_{0}")
        # parameters are shared by every run of the test
        result = _holdout([copy.deepcopy(model)], data=(_XH, y), background_knowledge=BackgroundKnowledge(library))
        assert _value(result) == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize(
        "metric, other_data, same, rows",
        [
            ("rmse", (_XH.copy(), _Y_OFF.copy()), True, 3),
            ("rmse", DataSplit(arrays={"X": _XH, "y": _Y_OFF}), True, 3),
            ("rmse", (_XH + 1.0, _Y_OFF), False, 3),
            ("rmse", (_XH, _Y_OFF + 1.0), False, 3),
            ("rmse", (_XH[:2], _Y_OFF[:2]), False, 2),
            ("rmse", (_XH.astype(np.float32), _Y_OFF), False, 3),
            (_SetupRecorder(), (_XH, _Y_OFF + 1.0), False, 3),
        ],
        ids=["same-copy", "as-datasplit", "x-changed", "y-changed", "fewer-rows", "float32", "y-changed-ranking"],
    )
    def test_records_rows_and_hash_of_held_out_data(self, metric, other_data, same, rows):
        """data_hash/data_rows on the result tell held-out data apart. (clause)"""
        # Decided: the hash covers y whenever the data has one, also for a ranking that ignores
        # it; it depends on dtype (float32 differs from float64).
        base = _holdout([_best_fit()], metric=metric).augmentations["HoldoutMetric"]
        other = _holdout([_best_fit()], metric=metric, data=other_data)
        entry = other.augmentations["HoldoutMetric"]
        assert base["data_rows"] == 3
        assert entry["data_rows"] == rows
        assert (entry["data_hash"] == base["data_hash"]) is same
        assert not {"data_hash", "data_rows"} & set(other.all_models[0].augmentations["HoldoutMetric"])

    def test_accepts_data_split(self):
        """A DataSplit is accepted like an (X, y) tuple. (boundary)"""
        result = _holdout([_best_fit()], data=DataSplit(arrays={"X": _XH, "y": _Y_OFF}))
        assert _value(result) == pytest.approx(np.sqrt(2.0))

    def test_x_only_data_for_ranking_without_targets(self):
        """(X,) data suffices for a ranking that needs no targets. (boundary)"""
        result = _holdout([_best_fit()], data=(_XH,), metric=_SetupRecorder())
        assert _SetupRecorder.setup_args["y"] is None
        assert _value(result) == 7.0

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            pytest.param({"data": (_XH,), "metric": "rmse"}, ValueError, r"\by\b", id="no-y-string"),
            pytest.param({"data": (_XH,), "metric": max_abs_error}, ValueError, r"\by\b", id="no-y-callable"),
            pytest.param(
                {"data": (_XH,), "metric": _NeedsTargetsRecorder()},
                ValueError,
                r"\by\b",
                id="no-y-ranking",
            ),
            pytest.param(
                {"data": (_XH,), "metric": RMSERanking(), "ground_truth": ["X_0"]},
                ValueError,
                r"\by\b",
                id="no-y-ranking-gt",
            ),
            pytest.param({"metric": "rsme"}, ValueError, "metric", id="unknown-metric"),
            pytest.param(
                {"metric": RMSERanking(), "refit_constants": True}, ValueError, "refit_constants", id="refit-ranking"
            ),
            pytest.param({"data": (_XH, _Y_OFF[:2])}, ValueError, "data", id="data-xy-length"),
            pytest.param({"data": ()}, ValueError, "data", id="data-empty"),
            pytest.param({"data": [1, 2]}, TypeError, "data", id="data-list"),
            pytest.param({"metric": 5}, TypeError, "metric", id="metric-int"),
            pytest.param({"metric": _SetupRecorder(), "ground_truth": 5}, TypeError, "ground_truth", id="gt-int"),
            pytest.param({"background_knowledge": _sl}, TypeError, "background_knowledge", id="bk-library"),
            pytest.param({"settings": {}}, TypeError, "settings", id="settings-dict"),
        ],
    )
    def test_invalid_arguments_raise(self, kwargs, error, match):
        """Invalid arguments raise an error naming them. (clause)"""
        with pytest.raises(error, match=match):
            HoldoutMetric(**{"data": (_XH, _Y_OFF), **kwargs})

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"refit_constants": True, "estimator": "no_such_pkg.Est"}, ImportError, "no_such_pkg"),
            ({"refit_constants": False, "estimator": "no_such_pkg.Est"}, ImportError, "no_such_pkg"),
        ],
        ids=["refit-unimportable", "no-refit"],
    )
    def test_bad_estimator_raises_at_construction(self, kwargs, error, match):
        """A string metric with an unresolvable estimator fails in __init__. (clause)"""
        with pytest.raises(error, match=match):
            HoldoutMetric(
                (_XH, _Y_OFF), settings=_estimator(kwargs["estimator"]), refit_constants=kwargs["refit_constants"]
            )

    @pytest.mark.parametrize(
        "fmt, key, flag, word",
        [
            (HoldoutMetric.format_eval_result, "best_value", "refit_constants", "refit"),
            (HoldoutMetric.format_model_result, "value", "refit_constants", "refit"),
            (HoldoutMetric.format_eval_result, "best_value", "refitted", "refitted"),
        ],
        ids=["eval-refit", "model-refit", "eval-refitted"],
    )
    def test_format_marks_refit(self, fmt, key, flag, word):
        """format_* marks refit values, the result line also a Refit's. (clause)"""
        data = {key: 1.5, "metric": "rmse", "refit_constants": False}
        marked, plain = fmt({**data, flag: True}), fmt(data)
        assert word in marked and "refit" not in plain
        assert plain == re.sub(r" \(refit[^)]*\)", "", marked)  # the marker is the only difference

    @pytest.mark.parametrize(
        "fmt, data",
        [
            (HoldoutMetric.format_eval_result, {"best_value": 1.5, "metric": "rmse", "refit_constants": True}),
            (Refit.format_eval_result, {"num_refitted": 3}),
        ],
        ids=["holdout", "refit"],
    )
    def test_format_marks_not_reproducible(self, fmt, data):
        """The line ends in " (not reproducible)" for deterministic: False. (clause)"""
        assert fmt({**data, "deterministic": False}) == fmt(data) + " (not reproducible)"

    @pytest.mark.parametrize("make_metric", [lambda: max_abs_error, _SetupRecorder], ids=["callable", "ranking"])
    def test_to_dict_non_string_metric_raises(self, make_metric, tmp_path):
        """to_dict raises NotImplementedError for a non-string metric. (clause)"""
        with pytest.raises(NotImplementedError, match="metric"):
            HoldoutMetric((_XH, _Y_OFF), metric=make_metric()).to_dict(str(tmp_path), "r")

    # y = 2x: C_0 fixed to 1 gives mean |x| = 2, fixed to 4 gives mean |2x| = 4.
    @pytest.mark.parametrize(
        "refit, parameters",
        [(True, np.array([2.0])), (False, None)],
        ids=["refit", "fit-missing-params"],
    )
    def test_fits_use_each_models_specs(self, refit, parameters):
        """Fits keep each model's own fixed constants, even for equal tokens. (clause)"""
        result = _result_of(
            ModelResult(_E, 0.0, parameters=parameters, free_constants=(_fix("C_0", 1.0),)),
            ModelResult(_E, 0.0, parameters=parameters, free_constants=(_fix("C_0", 4.0),)),
        )
        HoldoutMetric(
            (_X3, 2 * _X3[:, 0]),
            metric="mae",
            scope="all",
            background_knowledge=BackgroundKnowledge(_sl1),
            refit_constants=refit,
        ).write_results(result)
        np.testing.assert_allclose(_values(result), [2.0, 4.0])

    # A constant fitted to [0, 0, 0, 10]: the max abs error is lowest (5) at C = 5, the MAE (2.5) at the
    # median C = 0, the RMSE at the mean C = 2.5, whose r2 is 0. Fits by another objective differ:
    # the RMSE fit has max abs error 7.5 and MAE 3.75; the MAE fit has r2 -1/3.
    @pytest.mark.parametrize(
        "metric, settings, expected, tol",
        [
            (max_abs_error, _MINIMIZE, 5.0, 0.05),
            ("mae", _MINIMIZE, 2.5, 0.05),
            ("r2", _MINIMIZE, 0.0, 1e-6),
            ("mae", None, 3.75, 1e-6),
        ],
        ids=["callable", "mae", "r2", "mae-default"],
    )
    def test_refit_minimises_metric(self, metric, settings, expected, tol):
        """ "minimize" refits by the metric (r2: the RMSE), the default by squares. (clause)"""
        X, y = np.zeros((4, 1)), np.array([0.0, 0.0, 0.0, 10.0])
        result = _result_of(ModelResult(["C"], 0.0, parameters=np.array([0.0])))
        HoldoutMetric(
            (X, y),
            metric=metric,
            scope="all",
            background_knowledge=BackgroundKnowledge(_sl1),
            settings=settings,
            refit_constants=True,
        ).write_results(result)
        assert _value(result) == pytest.approx(expected, abs=tol)

    def test_ranking_metric_gets_each_models_specs(self):
        """A ranking scores each model with its own specs. (clause)"""
        # free_constants=() counts as no specs: the ranking is called twice, with () and with the spec.
        spec = _fix("C_0", 1.0)
        result = _result_of(
            ModelResult(_E, 0.0),
            ModelResult(_E, 0.0, free_constants=(spec,)),
            ModelResult(_E, 0.0, free_constants=()),
        )
        aug = HoldoutMetric(
            (_X3, 2 * _X3[:, 0]),
            metric=_RecordingRanking(),
            scope="all",
            background_knowledge=BackgroundKnowledge(_sl1),
        )
        aug.write_results(result)
        assert _values(result) == [7.0, 7.0, 7.0]
        received = aug.metric.received
        assert len(received) == 2 and received[0] == ()
        assert [c.to_dict() for c in received[1]] == [spec.to_dict()]

    def test_each_expression_fitted_once(self, fit_starts):
        """Models with the same tokens and specs are fitted once. (detail)"""
        # Decided: a cache keyed by (tokens, specs); the number of fits is observed through minimize.
        _holdout([ModelResult(_BEST_EXPR, 0.1)], settings=_MINIMIZE)
        fits_for_one = len(fit_starts)
        _holdout([ModelResult(_BEST_EXPR, 0.1), ModelResult(_BEST_EXPR, 0.2)], settings=_MINIMIZE)
        assert fits_for_one > 0
        assert len(fit_starts) - fits_for_one == fits_for_one

    # ``u`` is the named constant 10, so "u - X_0" and "u- X_0" (unary minus) both join to "u-X_0":
    # mean |10 - x| = 8.5 and mean |-x| = 1.5 on x = 1, 2.
    def test_memo_distinguishes_token_lists_with_equal_join(self):
        """Token lists with the same join are scored separately. (regression)"""
        lib = SymbolLibrary.from_symbol_list(["-", "u-"], 1)
        lib.add_symbol("u", "lit", 5, "10.0")
        result = _result_of(ModelResult(["u", "-", "X_0"], 0.0), ModelResult(["u-", "X_0"], 0.0))
        HoldoutMetric(
            (np.array([[1.0], [2.0]]), np.zeros(2)),
            metric="mae",
            scope="all",
            background_knowledge=BackgroundKnowledge(lib),
        ).write_results(result)
        np.testing.assert_allclose(_values(result), [8.5, 1.5])


@pytest.mark.parametrize("metric", ["rmse", "r2"])
def test_sort_by_holdout_metric(metric):
    """The best held-out score comes first, also for r2, where higher is better. (clause)"""
    # Exact, off by X_1 and off by far on the held-out data; the search's errors say the opposite.
    models = [
        ModelResult(["C", "*", "X_1", "-", "X_0"], 0.3, parameters=np.array([2.0])),
        ModelResult(["X_1", "-", "X_0"], 0.2),
        ModelResult(["C"], 0.1, parameters=np.array([-20.0])),
    ]
    result = _result_of(*models)
    HoldoutMetric((_XH, _TRUTH), metric=metric).write_results(result)
    assert [id(m) for m in result.top_models(by="HoldoutMetric")] == [id(m) for m in models]


class _Recorder(ExpressionConstraint):
    """Fails models whose first token is in ``fails``; records the first token of each check."""

    def __init__(self, fails=(), raises=()):
        self.fails, self.raises, self.pre, self.post, self.specs = fails, raises, [], [], []
        self.libraries = []

    def pre_check(self, expr):
        self.pre.append(expr.tokens[0])
        self.specs.append(expr.free_constants)
        self.libraries.append(expr.symbol_library)
        return CheckResult()

    def post_check(self, model):
        self.post.append(model.expr[0])
        if model.expr[0] in self.raises:
            raise RuntimeError("broken")
        return CheckResult() if model.expr[0] not in self.fails else CheckResult(False, "too bad", 1.0)


def _ranked_models():
    """Errors 0.1 to 0.4 in reverse order (X_0, X_1, 1, C), then a rejected and an undefined model."""
    models = [ModelResult([token], error) for token, error in (("C", 0.4), ("1", 0.3), ("X_1", 0.2), ("X_0", 0.1))]
    models[0].parameters = np.array([5.0])
    models.append(ModelResult(["X_0", "+", "X_1"], float("inf"), status="rejected"))
    models.append(ModelResult(["ln", "(", "X_0", ")"], float("nan"), status="undefined"))
    return dataclasses.replace(_result_of(*models), symbol_library=_LIB_1)


_LIB_1 = SymbolLibrary.default_symbols(2)
_LIB_1.add_symbol("1", "lit", 5, "1.0")


def _with_front():
    """Errors 0.1 (X_0*X_1+X_1), 0.3 (C*X_0), 0.4 (X_1+X_1) and 0.5 (1); all but X_1+X_1 are on the front."""
    return _result_of(
        ModelResult(["1"], 0.5),
        ModelResult(["X_1", "+", "X_1"], 0.4),
        ModelResult(["C", "*", "X_0"], 0.3, parameters=np.array([1.0])),
        ModelResult(["X_0", "*", "X_1", "+", "X_1"], 0.1),
    )


class _LowError(ExpressionConstraint):
    def post_check(self, model):
        return CheckResult(model.error < 0.2 and list(model.parameters) == [2.0], "too bad")


class TestConstraintFilter:
    def test_checks_a_refitted_model_with_its_error(self):
        """Checks see the refitted constants together with their error. (regression)"""
        model = ModelResult(["C"], 0.5, np.array([1.0]), refitted_error=0.1, refitted_parameters=np.array([2.0]))
        result = EvalResult([model], RunHistory.from_calls([0]), "")
        ConstraintFilter([_LowError()]).write_results(result)
        assert result.augmentations["constraints"]["num_passed"] == 1
        assert (model.error, list(model.parameters)) == (0.5, [1.0])

    @pytest.mark.parametrize(
        "kwargs, checked",
        [
            ({"expressions": 1}, ["X_0", "X_1"]),
            ({"expressions": 2}, ["X_0", "X_1", "1"]),
            ({"expressions": None}, ["X_0", "X_1", "1", "C"]),
            ({"expressions": 2, "max_checked": 2}, ["X_0", "X_1"]),
        ],
        ids=["one", "two", "all", "max-checked"],
    )
    def test_checks_from_the_best_until_enough_passed(self, kwargs, checked):
        """Best first; stops at enough passes or max_checked; unscored models are left out. (clause)"""
        result, constraint = _ranked_models(), _Recorder(fails=["X_0"])
        ConstraintFilter([constraint], **kwargs).write_results(result)
        assert constraint.post == checked
        entry = {"num_checked": len(checked), "num_passed": len(checked) - 1, "best_expr": "X_1", "best_error": 0.2}
        assert result.augmentations == {"constraints": {**entry, "_type": ConstraintFilter._type}}
        assert {m.expr[0] for m in result.all_models if m.augmentations} == set(checked)

    @pytest.mark.parametrize("limit", [{"expressions": 1}, {"max_checked": 1}], ids=["expressions", "max-checked"])
    @pytest.mark.parametrize(
        "scope, checked",
        [
            (None, ["X_0", "C", "1"]),
            ("pareto", ["X_0", "C", "1"]),
            (["all", "pareto"], ["X_0", "C", "1"]),
            ("top", ["X_0"]),
        ],
        ids=["default", "pareto", "all-and-pareto", "top"],
    )
    def test_checks_the_whole_front(self, limit, scope, checked):
        """Scope "pareto" checks every model of the front once, whatever the limits. (clause)"""
        constraint, result = _Recorder(fails=["C"]), _with_front()
        ConstraintFilter([constraint], **limit, **({} if scope is None else {"scope": scope})).write_results(result)
        assert sorted(constraint.post) == sorted(checked)
        assert result.augmentations["constraints"]["num_checked"] == len(checked)
        assert {m.expr[0] for m in result.all_models if m.augmentations} == set(checked)

    @pytest.mark.parametrize(
        "scope, checked",
        [("best", ["X_0"]), ("top", ["X_0", "C"]), ("all", ["X_0", "C", "X_1", "1"])],
        ids=["best", "top", "all"],
    )
    def test_scope_limits_the_checked_models(self, scope, checked):
        """best, top and all check and annotate these models, best first. (clause)"""
        constraint, result = _Recorder(), dataclasses.replace(_with_front(), top_k=2)
        ConstraintFilter([constraint], scope).write_results(result)
        assert constraint.post == checked
        assert {m.expr[0] for m in result.all_models if m.augmentations} == set(checked)

    def test_model_entries(self):
        """A model gets passed, or the first constraint that failed and why, pre-checks first. (clause)"""
        result = _ranked_models()
        # C is 5, above the bound; X_0 and X_1 are 1 and 2 at the point.
        bounds = OutputBounds(np.array([[1.0, 2.0]]), upper=1.5)
        ConstraintFilter([bounds, MaxTreeSize(3)]).write_results(result)
        entries = {m.expr[0]: m.augmentations["constraints"] for m in result.all_models if m.augmentations}
        failed = {
            "passed": False,
            "constraint": "OutputBounds",
            "message": "output outside [-inf, 1.5] at 1 of 1 point",
        }
        tag = {"_type": ConstraintFilter._type}
        assert entries == {
            "X_0": {"passed": True, **tag},
            "1": {"passed": True, **tag},
            "X_1": {**failed, **tag},
            "C": {**failed, **tag},
        }

    def test_a_failed_pre_check_skips_the_post_checks(self):
        """Pre-checks run before any post-check; the first failure is stored. (clause)"""
        long = ModelResult(["C_0", "*", "X_1"], 0.1, free_constants=(_fix("C_0", 2.0),))
        constraint, later = _Recorder(), _Recorder()
        ConstraintFilter([constraint, MaxTreeSize(2), MaxTreeSize(1), later]).write_results(_result_of(long))
        assert later.pre == []
        assert (constraint.pre, constraint.post) == (["C_0"], [])
        assert constraint.specs == [long.free_constants]
        assert long.augmentations["constraints"]["message"] == "3 nodes, limit 2"

    @pytest.mark.parametrize("scope", ["top", ["best", "top"]], ids=["top", "best-and-top"])
    def test_top_includes_the_best_model_without_top_models(self, scope):
        """Scope "top" covers the best model also with ``top_k=0``. (boundary)"""
        constraint = _Recorder()
        ConstraintFilter([constraint], scope).write_results(dataclasses.replace(_ranked_models(), top_k=0))
        assert constraint.post == ["X_0"]

    def test_a_failed_post_check_stops_the_others(self):
        """A model that failed a check is not checked further. (clause)"""
        first, later = _Recorder(fails=["X_0"]), _Recorder()
        ConstraintFilter([first, later]).write_results(_ranked_models())
        assert (first.post, later.post) == (["X_0", "X_1", "1", "C"], ["X_1", "1", "C"])

    def test_result_and_constraint_are_not_changed(self):
        """Order, errors, status, success and the given constraint stay, though the best fails. (clause)"""
        result = dataclasses.replace(_ranked_models(), success_threshold=0.15)
        constraint = OutputBounds(np.array([[1.0, 2.0]]), lower=1.5)  # X_0 is 1 there

        def state():
            top = [(m.expr, repr(m.error), m.status) for m in result.top_models(-1)]
            return top, result.best_expr, result.min_error, result.success

        before = state()
        ConstraintFilter([constraint]).write_results(result)
        assert not result.top_models(1)[0].augmentations["constraints"]["passed"]
        assert state() == before and before[1:] == ("X_0", 0.1, True)
        assert constraint.symbol_library is None

    def test_best_passing_model_can_come_from_the_front(self):
        """The counts and the best model cover the front too. (clause)"""
        result = _with_front()
        ConstraintFilter([_Recorder(fails=["X_0"])], max_checked=1).write_results(result)
        entry = {"num_checked": 3, "num_passed": 2, "best_expr": "C*X_0", "best_error": 0.3}
        assert result.augmentations["constraints"] == {**entry, "_type": ConstraintFilter._type}

    def test_checks_the_constants_of_the_last_refit(self):
        """Post-checks see the constants of a Refit; the model keeps the search's. (clause)"""
        model = ModelResult(["C", "*", "X_0"], 9.0, parameters=np.array([-5.0]))  # refitted to 2, _FixedEstimator
        result = _result_of(model)
        bounds = OutputBounds(np.array([[1.0, 2.0]]), lower=0.0)
        refit = Refit((_X, 2 * _X[:, 0]), settings=_estimator(_FixedEstimator))
        for augmenter in (ConstraintFilter([bounds], symbol_library=_sl), refit):
            augmenter.write_results(result)
        ConstraintFilter([bounds], symbol_library=_sl, name="after").write_results(result)
        assert [model.augmentations[name]["passed"] for name in ("constraints", "after")] == [False, True]
        assert model.parameters.tolist() == [-5.0]

    def test_sorting_puts_passed_models_first(self):
        """Passed, then failed, then unchecked models, each by error. (clause)"""
        result = _ranked_models()
        ConstraintFilter([_Recorder(fails=["X_0"])], expressions=2).write_results(result)
        assert [m.expr[0] for m in result.top_models(4, by="constraints")] == ["X_1", "1", "X_0", "C"]

    def test_no_model_passes(self):
        """The entry then has no best model, also without any models. (boundary)"""
        for models in ([ModelResult(["X_0"], 0.1)], []):
            result = _result_of(*models)
            ConstraintFilter([_Recorder(fails=["X_0"])]).write_results(result)
            entry = result.augmentations["constraints"]
            assert entry == {"num_checked": len(models), "num_passed": 0, "_type": ConstraintFilter._type}
            assert f"0 of the {len(models)}" in ConstraintFilter.format_eval_result(entry)

    def test_check_that_raises_counts_as_failed(self):
        """A check that raises fails the model with a warning; the others are still checked. (clause)"""
        result = _ranked_models()
        with pytest.warns(UserWarning, match=r"\[ConstraintFilter\] _Recorder.post_check raised RuntimeError: broken"):
            ConstraintFilter([_Recorder(raises=["X_0"])]).write_results(result)
        assert "broken" in result.all_models[3].augmentations["constraints"]["message"]
        assert result.augmentations["constraints"]["num_passed"] == 3

    def test_symbol_library(self):
        """Its own library wins over the result's; a constraint that does not fit it raises. (clause)"""
        result, constraint = _ranked_models(), _Recorder()  # library with 2 variables
        ConstraintFilter([constraint], symbol_library=_LIB_WITH_U).write_results(result)
        assert constraint.libraries and all(library is _LIB_WITH_U for library in constraint.libraries)
        ConstraintFilter([OutputBounds(np.array([[1.0, 2.0]]), lower=0.0)]).write_results(result)
        with pytest.raises(ValueError, match="2 columns.*1 variables"):
            ConstraintFilter([OutputBounds(np.array([[1.0, 2.0]]), lower=0.0)], symbol_library=_sl1).write_results(
                result
            )

    @pytest.mark.parametrize("library", [None, _sl], ids=["no-library", "library"])
    def test_round_trip(self, library):
        """A JSON round trip keeps every setting and writes the same data. (clause)"""
        bounds = OutputBounds(np.array([[1.0, 2.0]]), upper=1.5)
        augmenter = ConstraintFilter([bounds, MaxTreeSize(3)], "all", 2, 3, library, name="rules")
        loaded = ConstraintFilter.from_dict(json.loads(json.dumps(augmenter.to_dict("", ""))))
        results = _ranked_models(), _ranked_models()
        for each, result in zip((augmenter, loaded), results):
            each.write_results(result)
        assert (loaded.scope, loaded.expressions, loaded.max_checked, loaded.name) == ("all", 2, 3, "rules")
        assert (loaded.symbol_library is None) == (library is None)
        assert library is None or loaded.symbol_library.to_dict() == library.to_dict()
        assert loaded.to_dict("", "") == augmenter.to_dict("", "")
        assert augmenter.to_dict("", "")["format_version"] == 1
        stored, reloaded = ([result.augmentations, *(m.augmentations for m in result.all_models)] for result in results)
        assert "rules" in stored[0] and stored == reloaded
        with pytest.raises(ValueError, match="format_version"):
            ConstraintFilter.from_dict({**augmenter.to_dict("", ""), "format_version": 2})

    @pytest.mark.parametrize(
        "args, error, match",
        [
            (([],), ValueError, "empty"),
            ((MaxTreeSize(3),), TypeError, "constraints"),
            (([MaxTreeSize],), TypeError, "constraints"),
            (([MaxTreeSize(3)], "top", 0), ValueError, "expressions"),
            (([MaxTreeSize(3)], "top", 1, 0), ValueError, "max_checked"),
        ],
        ids=["empty", "not-a-list", "class", "expressions-0", "max-checked-0"],
    )
    def test_filter_arguments_raise(self, args, error, match):
        """Invalid arguments raise in the constructor, naming the argument. (clause)"""
        with pytest.raises(error, match=match):
            ConstraintFilter(*args)

    def test_format_shows_the_outcome(self):
        """The lines name the best passing model and why a model failed. (clause)"""
        result = _ranked_models()
        ConstraintFilter([_Recorder(fails=["X_0"])]).write_results(result)
        line = ConstraintFilter.format_eval_result(result.augmentations["constraints"])
        assert "3 of the 4" in line and "X_1 (error=0.2)" in line
        shown = [
            ConstraintFilter.format_model_result(result.all_models[i].augmentations["constraints"]) for i in (2, 3)
        ]
        assert shown == ["passed", "failed _Recorder: too bad"]
