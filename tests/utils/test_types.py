"""Spec tests for SRToolkit.utils.types (constants, ModelResult, EvalResult)."""

import copy
import dataclasses
import json
import math
import re
import typing
from datetime import timedelta

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.evaluation.result_augmentation import ExpressionToLatex, HoldoutMetric
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import (
    CONST,
    COUNTS,
    FN,
    FN_POSTFIX,
    FN_PREFIX,
    LEAF,
    LIT,
    OP,
    OP_ADDITIVE,
    OP_MULTIPLICATIVE,
    OP_POWER,
    STATUSES,
    VALID_SYMBOL_TYPES,
    VAR,
    Budget,
    CheckResult,
    EvalResult,
    ModelResult,
    RunHistory,
    RunSummary,
    Status,
    _as_budget,
)

INF = float("inf")
NAN = float("nan")


def M(expr, error, status="ok", **kwargs):
    """A ModelResult; ``expr`` is a token list."""
    return ModelResult(expr=list(expr), error=error, status=status, **kwargs)


def F(expr=("X_0", "X_1")):
    """A failed model: invalid expression with error +inf."""
    return ModelResult(expr=list(expr), error=INF, status="invalid")


def R(models, history, **kwargs):
    """An EvalResult; ``history`` is a RunHistory or the model index of each call."""
    history = history if isinstance(history, RunHistory) else RunHistory.from_calls(history)
    return EvalResult(all_models=models, history=history, approach_name=kwargs.pop("approach_name", ""), **kwargs)


def at(generated, proposed, unique, scored, steps):
    """The positions of a row, as an incumbent of a RunSummary holds them."""
    return dict(zip((*COUNTS, "steps"), (generated, proposed, unique, scored, steps)))


SPECS = (
    Constant(label="C_0", prior=UniformSampling(0.0, 2.0), bounds=(0.0, INF)),
    Constant(label="C_1", value=2.5, fixed=True),
)


# Helpers for the saved-form path table and the compact-result tests.


def _mr(**kwargs):
    return ModelResult(expr=["X_0"], error=0.1, **kwargs)


def _er(models=None, **kwargs):
    models = models if models is not None else [M(["X_0"], 0.1)]
    return R(models, list(range(len(models))), **kwargs)


def _er_bad_model():
    return _er([M(["X_0"], 0.1), M(["X_1"], 0.2), M(["X_2"], 0.3), M(["X_3"], 0.4, ranking_data={"z": {1}})])


_SEGMENT = {
    "calls": 0,
    "budget": Budget(proposed=5).to_dict(),
    "success_threshold": None,
    "callbacks": [{"callback_class": "a.B", "limit": 3}],
    "previous_stop_reason": None,
}


_A = M(["X_0"], 0.5)
_B = M(["C", "*", "X_0"], 0.1)


def _compact(**kwargs):
    """A compact result whose summary deliberately disagrees with its two kept models, so an
    answer derived from the models instead of the summary is caught."""
    summary = RunSummary(
        counts=at(6000, 5000, 1000, 990, 50),
        skips={"evaluated": 1000},
        incumbents=[(at(1, 1, 1, 1, 1), 7, _A), (at(50, 40, 30, 20, 2), 900, _B)],
        status_counts={"unique": {"ok": 990}, "proposed": {"ok": 4000}, "scored": {"ok": 990}},
        top_models=[_B, _A],
        pareto_front=[_A, _B],
    )
    defaults = {"top_k": 2, "success_threshold": 0.2, "summary": summary}
    return R([], [], **{**defaults, **kwargs})


def _bad():
    return M(["X_3"], 0.4, ranking_data={"z": {1}})


def _compact_with(**summary_fields):
    """``_compact()`` with some fields of its summary replaced."""
    result = _compact()
    return dataclasses.replace(result, all_models=[], summary=dataclasses.replace(result.summary, **summary_fields))


# =============================================================================================
# Spec tests (2026-11-30 re-review), written from the docstrings.
# =============================================================================================


def L(n, error, status="ok"):
    """A model of ``n`` tokens with the given error (tokens need not form an expression here)."""
    return M(["X_0"] * n, error, status)


def specs():
    """A fresh copy of ``SPECS`` (new objects, same values)."""
    return (
        Constant(label="C_0", prior=UniformSampling(0.0, 2.0), bounds=(0.0, INF)),
        Constant(label="C_1", value=2.5, fixed=True),
    )


def full_model():
    """A model with every field set, including values that need encoding."""
    return ModelResult(
        expr=["C", "*", "X_0", "+", "C"],
        error=0.25,
        parameters=np.array([1.5, -2.0], dtype=np.float32),
        ranking_data={"t": (1, 2), 3: "int key"},
        augmentations={"aug": {"value": "s", "_type": "Aug"}},
        status="ok",
        status_detail="detail",
        advisory_violations=[CheckResult(False, "too deep", INF, True, "MaxTreeDepth", "post")],
        free_constants=specs(),
        refitted_error=0.125,
        refitted_parameters=np.array([1.0, -3.0], dtype=np.float32),
    )


def without_refit_fields(data):
    """Saved ``data`` without the refit fields of its models, as written before 2.1.0."""
    if isinstance(data, dict):
        dropped = ("refitted_error", "refitted_parameters")
        return {key: without_refit_fields(value) for key, value in data.items() if key not in dropped}
    return [without_refit_fields(value) for value in data] if isinstance(data, list) else data


def saved(obj):
    """``obj.to_dict()`` after a JSON round trip, as read back from a file."""
    return json.loads(json.dumps(obj.to_dict()))


class TestSpecConstants:
    # Reason: clause ("the set of valid symbol types: VAR, CONST, FN, OP and LIT").
    def test_valid_symbol_types_is_exactly_the_five_types(self):
        assert VALID_SYMBOL_TYPES == {VAR, CONST, FN, OP, LIT}
        assert len({VAR, CONST, FN, OP, LIT}) == 5

    # Reason: clause (additive < multiplicative < power; prefix "higher than every operator";
    # postfix "negative"; LEAF "large").
    def test_precedence_levels_are_ordered(self):
        assert FN_POSTFIX <= 0 < OP_ADDITIVE < OP_MULTIPLICATIVE < OP_POWER < FN_PREFIX <= LEAF

    # Reason: clause (STATUSES: "the values of Status, in the same order").
    def test_statuses_are_the_status_values_in_order(self):
        assert STATUSES == typing.get_args(Status) == ("ok", "invalid", "rejected", "undefined", "error")

    # Reason: clause (CheckResult attribute defaults: passed True, "" / None "otherwise").
    def test_check_result_defaults(self):
        result = CheckResult()
        assert (result.passed, result.message, result.amount, result.implemented) == (True, "", 0.0, True)
        assert (result.constraint, result.stage, result.error) == ("", "", None)


class TestSpecModelResult:
    # Reason: clause (documented defaults) + implied (default containers are not shared).
    def test_model_result_defaults_and_independent_containers(self):
        a = ModelResult(expr=["X_0"], error=0.1)
        b = ModelResult(expr=["X_1"], error=0.2)
        assert (a.parameters, a.status, a.status_detail, a.free_constants) == (None, "ok", None, None)
        assert (a.ranking_data, a.augmentations, a.advisory_violations) == ({}, {}, [])
        a.ranking_data["k"] = 1
        a.augmentations["k"] = {}
        a.advisory_violations.append(CheckResult(passed=False))
        assert (b.ranking_data, b.augmentations, b.advisory_violations) == ({}, {}, [])

    # Reason: clause ("equal when their to_dict are equal", unequal when the saved forms differ in
    # any field; arrays would make dataclass eq raise).
    @pytest.mark.parametrize(
        "changes, equal",
        [
            pytest.param({}, True, id="same-values"),
            pytest.param({"expr": ["C", "*", "X_0"]}, False, id="expr"),
            pytest.param({"error": 0.5}, False, id="error"),
            pytest.param({"parameters": np.array([1.5, -3.0], dtype=np.float32)}, False, id="parameters"),
            pytest.param({"parameters": np.array([1.5, -2.0], dtype=np.float64)}, False, id="parameters-dtype"),
            pytest.param({"ranking_data": {"t": (1, 2), 3: "other"}}, False, id="ranking_data"),
            pytest.param({"augmentations": {}}, False, id="augmentations"),
            pytest.param({"status": "rejected"}, False, id="status"),
            pytest.param({"status_detail": None}, False, id="status_detail"),
            pytest.param({"advisory_violations": []}, False, id="advisory_violations"),
            pytest.param({"free_constants": None}, False, id="free_constants"),
            pytest.param({"refitted_error": 0.1}, False, id="refitted_error"),
            pytest.param({"refitted_parameters": np.array([1.0, 3.0], np.float32)}, False, id="refitted_parameters"),
        ],
    )
    def test_models_are_equal_iff_saved_forms_are_equal(self, changes, equal):
        assert (full_model() == dataclasses.replace(full_model(), **changes)) is equal

    # Reason: implied (a model never equals a non-model).
    def test_model_is_not_equal_to_other_types(self):
        assert full_model() != "x"
        assert full_model() != full_model().to_dict()
        assert full_model().__eq__("x") is NotImplemented

    def test_equality_raises_type_error_for_unsaveable_value(self):
        """Detail (decision 3): == compares saved forms, so it raises TypeError for a value that
        cannot be saved."""
        with pytest.raises(TypeError, match="ranking_data"):
            _ = M(["X_0"], 0.1, ranking_data={"f": object()}) == M(["X_0"], 0.1)

    # Reason: clause (from_dict restores the model from to_dict) + detail (arrays keep dtype and
    # shape, tuples stay tuples, non-str keys, inf amounts, specs; the input dict is not modified).
    def test_model_result_json_round_trip_restores_every_field(self):
        model = full_model()
        data = saved(model)
        before = copy.deepcopy(data)
        back = ModelResult.from_dict(data)
        assert data == before
        assert back == model
        assert back.parameters.dtype == np.float32
        assert back.parameters.shape == (2,)
        assert type(back.ranking_data["t"]) is tuple
        assert back.ranking_data[3] == "int key"
        assert back.advisory_violations == [CheckResult(False, "too deep", INF, True, "MaxTreeDepth", "post")]
        assert [c.to_dict() for c in back.free_constants] == [c.to_dict() for c in SPECS]
        # == compares saved forms, so it would miss a field that to_dict drops.
        assert (back.refitted_error, back.refitted_parameters.dtype) == (0.125, np.float32)
        np.testing.assert_array_equal(back.refitted_parameters, [1.0, -3.0])

    # Reason: clause (Raises ValueError if status is missing or not one of STATUSES).
    @pytest.mark.parametrize(
        "mutate",
        [lambda d: d.pop("status"), lambda d: d.update(status="bogus"), lambda d: d.update(status="OK")],
        ids=["missing", "bogus", "wrong-case"],
    )
    def test_model_result_from_dict_rejects_bad_status(self, mutate):
        data = saved(M(["X_0"], 0.1))
        mutate(data)
        with pytest.raises(ValueError, match="status"):
            ModelResult.from_dict(data)

    @pytest.mark.parametrize(
        "make, models",
        [
            (full_model, lambda model: [model]),
            (lambda: R([full_model()], [0]), lambda result: result.all_models),
            (
                lambda: _compact_with(incumbents=[(at(1, 1, 1, 1, 0), 7, full_model())], pareto_front=[full_model()]),
                lambda result: [result.summary.incumbents[0][2], result.summary.pareto_front[0]],
            ),
        ],
        ids=["model", "full-result", "compact-result"],
    )
    def test_from_dict_without_refitted_error_loads_none(self, make, models):
        """Files saved before 2.1.0 load, with both refit fields None. (detail)"""
        obj = make()
        for model in models(type(obj).from_dict(without_refit_fields(saved(obj)))):
            assert (model.refitted_error, model.refitted_parameters, model.error) == (None, None, 0.25)
            np.testing.assert_array_equal(model.parameters, [1.5, -2.0])

    def test_from_dict_converts_the_search_fields(self):
        """Development files kept the refit in error and the search's values apart. (detail)"""
        data = saved(full_model())
        refit = data.pop("refitted_error"), data.pop("refitted_parameters")
        data |= {"search_error": data["error"], "search_parameters": data["parameters"]}
        data["error"], data["parameters"] = refit
        assert ModelResult.from_dict(data) == full_model()
        data |= {"search_error": None, "search_parameters": None}  # not refitted
        back = ModelResult.from_dict(data)
        assert (back.error, list(back.parameters), back.refitted_error) == (0.125, [1.0, -3.0], None)

    @pytest.mark.parametrize(
        "refit, expected",
        [((None, None), (0.5, [1.0])), ((0.0, [2.0]), (0.0, [2.0])), ((0.5, [2.0]), (0.5, [2.0]))],
        ids=["not-refitted", "refitted-to-0", "constants-only"],
    )
    def test_best_values_are_the_refitted_ones(self, refit, expected):
        """best_* are the refitted values if there are any. (clause)"""
        model = M(["C"], 0.5, parameters=[1.0], refitted_error=refit[0], refitted_parameters=refit[1])
        assert (model.best_error, model.best_parameters) == expected


MAKERS = [
    pytest.param(lambda **kw: M(["X_0"], 0.1, **kw), id="ModelResult"),
    pytest.param(lambda **kw: R([M(["X_0"], 0.1)], [0], **kw), id="EvalResult"),
]


class TestSpecSharedBehaviour:
    # Reason: clause (stored under name with "_type"; if taken, the first free of name_1, name_2, ...).
    @pytest.mark.parametrize("make", MAKERS)
    def test_add_augmentation_uses_first_free_key(self, make):
        result = make()
        result.add_augmentation("latex", {"v": 0}, "A")
        result.add_augmentation("latex", {"v": 1}, "A")
        result.add_augmentation("latex_2", {"v": 2}, "B")
        result.add_augmentation("latex", {"v": 3}, "B")
        result.add_augmentation("latex", {"v": 4}, "B")
        assert result.augmentations == {
            "latex": {"v": 0, "_type": "A"},
            "latex_1": {"v": 1, "_type": "A"},
            "latex_2": {"v": 2, "_type": "B"},
            "latex_3": {"v": 3, "_type": "B"},
            "latex_4": {"v": 4, "_type": "B"},
        }

    @pytest.mark.parametrize("make", MAKERS)
    def test_add_augmentation_copies_data_and_replaces_type_key(self, make):
        """Detail: a shallow copy is stored (the caller's dict is unchanged and later changes to it
        do not reach the result); a "_type" key in data is replaced by aug_type."""
        result = make()
        data = {"v": 1}
        result.add_augmentation("a", data, "A")
        result.add_augmentation("b", {"_type": "x"}, "B")
        data["v"] = 9
        assert data == {"v": 9}
        assert result.augmentations == {"a": {"v": 1, "_type": "A"}, "b": {"_type": "B"}}

    # Reason: clause (to_dict raises TypeError for a value that cannot be saved; the message gives
    # its whole path, anchored so a mere suffix fails).
    @pytest.mark.parametrize(
        "make, path",
        [
            (lambda: _mr(parameters=np.array([1j])), "parameters"),
            (lambda: _mr(ranking_data={"z": {1}}), "ranking_data['z']"),
            (lambda: _mr(augmentations={"a": {"v": b"x", "_type": "T"}}), "augmentations['a']['v']"),
            (lambda: _er(augmentations={"a": {"v": {1}, "_type": "T"}}), "augmentations['a']['v']"),
            (lambda: _er(metadata={"m": {1}}), "metadata['m']"),
            (_er_bad_model, "all_models[3].ranking_data['z']"),
            (lambda: _er(limits=[{**_SEGMENT, "calls": {1}}]), "limits[0]['calls']"),
            (lambda: _compact_with(skips={"a": {1}}), "summary.skips['a']"),
            (
                lambda: _compact_with(incumbents=[(at(1, 1, 1, 1, 0), 7, _A), (at(9, 9, 9, 9, 0), 8, _bad())]),
                "summary.incumbents[1].ranking_data['z']",
            ),
            (lambda: _compact_with(top_models=[_bad()]), "summary.top_models[0].ranking_data['z']"),
            (lambda: _compact_with(pareto_front=[_A, _bad()]), "summary.pareto_front[1].ranking_data['z']"),
            (
                lambda: _compact(checkpoint={"path": "/r.sqlite", "fingerprint": {"s": {1}}}),
                "checkpoint['fingerprint']['s']",
            ),
        ],
        ids=[
            "MR-parameters",
            "MR-ranking_data",
            "MR-augmentations",
            "ER-augmentations",
            "ER-metadata",
            "ER-model-ranking_data",
            "ER-limits",
            "ER-skips",
            "ER-summary-incumbent",
            "ER-summary-top",
            "ER-summary-front",
            "ER-checkpoint",
        ],
    )
    def test_to_dict_type_error_names_full_path(self, make, path):
        with pytest.raises(TypeError, match=rf" at {re.escape(path)}\.$"):
            make().to_dict()

    # Reason: regression (spec dicts were written without to_json_safe, so a prior with numpy-integer
    # bounds made the results unsavable as JSON).
    def test_specs_with_numpy_scalars_save_as_json(self):
        spec = Constant(label="C_0", prior=UniformSampling(np.int64(0), np.int64(5)), bounds=(0.0, 5.0))
        default = Constant(prior=UniformSampling(np.int64(-1), np.int64(1)), bounds=(-1.0, 1.0))
        result = EvalResult(
            all_models=[ModelResult(["C_0"], 0.1, free_constants=(spec,))],
            history=RunHistory.from_calls([0]),
            approach_name="A",
            default_constant=default,
        )
        back = EvalResult.from_dict(json.loads(json.dumps(result.to_dict())))
        assert back.all_models[0].free_constants[0].to_dict() == spec.to_dict()
        assert back.default_constant.to_dict() == default.to_dict()

    # Reason: clause (from_dict raises ImportError if the prior of a saved spec cannot be imported).
    @pytest.mark.parametrize(
        "make",
        [
            pytest.param(lambda: M(["C"], 0.1, free_constants=specs()), id="ModelResult"),
            pytest.param(lambda: R([M(["C"], 0.1, free_constants=specs())], [0]), id="EvalResult"),
        ],
    )
    def test_from_dict_raises_import_error_for_unknown_prior(self, make):
        obj = make()
        text = json.dumps(obj.to_dict()).replace("UniformSampling", "NoSuchSampling")
        with pytest.raises(ImportError):
            type(obj).from_dict(json.loads(text))

    @pytest.mark.parametrize(
        "obj, get, expected_type, expected",
        [
            (M(["X_0"], np.float64(0.5)), lambda r: r.error, float, 0.5),
            (M(["X_0"], 0.1, ranking_data={"n": np.int64(3)}), lambda r: r.ranking_data["n"], int, 3),
            (R([], [], wall_time=np.float64(1.5)), lambda r: r.wall_time, float, 1.5),
            (R([M(["X_0"], 0.1)], [np.int64(0)]), lambda r: r.trace()[0], int, 0),
            (R([], [], top_k=np.int64(5)), lambda r: r.top_k, int, 5),
            (R([], [], success_threshold=np.float64(0.1)), lambda r: r.success_threshold, float, 0.1),
            (_compact_with(skips={"evaluated": np.int64(2)}), lambda r: r.skips["evaluated"], int, 2),
        ],
        ids=["MR-error", "MR-ranking_data", "ER-wall_time", "ER-trace", "ER-top_k", "ER-success_threshold", "ER-skips"],
    )
    def test_numpy_scalars_come_back_as_python_scalars(self, obj, get, expected_type, expected):
        """Detail: numpy scalars are saved as, and load back as, Python scalars."""
        back = type(obj).from_dict(saved(obj))
        assert type(get(back)) is expected_type
        assert get(back) == expected

    @pytest.mark.parametrize("make", MAKERS)
    def test_from_dict_ignores_unknown_keys(self, make):
        """Detail: keys from_dict does not know are ignored."""
        obj = make()
        data = saved(obj)
        data["zzz"] = 1
        assert type(obj).from_dict(data).to_dict() == obj.to_dict()

    # Reason: clause (decision 1b + G1: every field is required; format_version must be 4 or 5).
    @pytest.mark.parametrize(
        "make, mutate, match",
        [
            (lambda: M(["X_0"], 0.1), lambda d: d.pop("advisory_violations"), "advisory_violations"),
            (lambda: M(["X_0"], 0.1), lambda d: d.pop("free_constants"), "free_constants"),
            (lambda: R([], []), lambda d: d.pop("stop_reason"), "stop_reason"),
            (lambda: R([], []), lambda d: d.pop("checkpoint"), "checkpoint"),
            (lambda: R([], []), lambda d: d.pop("limits"), "limits"),
            (lambda: R([], []), lambda d: d.pop("history"), "history"),
            (lambda: R([], []), lambda d: (d.update(format_version=5, trace=[]), d.pop("skips")), "skips"),
            (lambda: R([], []), lambda d: d.pop("summary"), "summary"),
            (lambda: R([], []), lambda d: d.pop("default_constant"), "default_constant"),
            (lambda: R([], []), lambda d: d.pop("symbol_library"), "symbol_library"),
            (lambda: _compact(), lambda d: d["summary"].pop("pareto_front"), "pareto_front"),
            (lambda: _compact(), lambda d: d["summary"].pop("top_models"), "top_models"),
            (lambda: R([], []), lambda d: d.update(format_version=3), "format_version"),
            (lambda: R([], []), lambda d: d.update(format_version=2), "format_version"),
        ],
        ids=[
            "MR-advisory_violations",
            "MR-free_constants",
            "ER-stop_reason",
            "ER-checkpoint",
            "ER-limits",
            "ER-history",
            "ER-format-5-skips",
            "ER-summary",
            "ER-default_constant",
            "ER-symbol_library",
            "ER-summary.pareto_front",
            "ER-summary.top_models",
            "ER-format-3",
            "ER-format-2",
        ],
    )
    def test_from_dict_rejects_missing_field(self, make, mutate, match):
        obj = make()
        data = saved(obj)
        mutate(data)
        with pytest.raises(ValueError, match=match):
            type(obj).from_dict(data)


class TestSpecEvalResultRanking:
    # Reason: clause ("None if not provided" fields, top_k 100) + implied (containers not shared).
    def test_eval_result_defaults_and_independent_containers(self):
        a = R([], [])
        b = R([], [])
        assert (a.success_threshold, a.top_k, a.dataset_name, a.metadata, a.wall_time) == (None, 100, None, None, None)
        assert (a.default_constant, a.stop_reason, a.summary, a.checkpoint) == (None, None, None, None)
        assert (a.limits, a.augmentations) == ([], {})
        a.limits.append({})
        a.augmentations["k"] = {}
        assert (b.limits, b.augmentations) == ([], {})

    # Reason: clause (extended: "limits has more than one segment").
    @pytest.mark.parametrize("limits, extended", [([], False), ([{}], False), ([{}, {}], True)], ids=["0", "1", "2"])
    def test_extended_means_more_than_one_segment(self, limits, extended):
        assert R([], [], limits=limits).extended is extended

    # Reason: clause (num_evaluated = len(all_models), evaluation_calls = the calls) + detail
    # (a model the trace never references still counts).
    def test_num_evaluated_and_evaluation_calls(self):
        result = R([M(["X_0"], 0.1), M(["X_1"], 0.2), M(["C"], 0.3)], [0, 0, 0, 1])
        assert (result.num_evaluated, result.evaluation_calls) == (3, 4)

    # Reason: clause (sorted by error, failed last, ties by length then first evaluation) + detail
    # (inf and nan are not distinguished, status is not used, the stored objects are returned).
    def test_top_models_order(self):
        models = [
            L(1, 0.3),
            L(2, INF, "invalid"),
            L(3, 0.1),
            L(1, 0.1),
            L(1, 0.3),
            L(1, NAN, "undefined"),
            L(2, 0.2, "rejected"),
        ]
        top = R(models, list(range(7))).top_models(-1)
        assert [id(m) for m in top] == [id(models[i]) for i in [3, 2, 6, 0, 4, 5, 1]]

    @pytest.mark.parametrize(
        "first, second, order",
        [
            ((3, 0.5), (3, 0.3), [1, 0]),
            ((3, 0.5), (3, None), [1, 0]),  # not refitted: the search found 0.2
            ((3, 0.3), (1, 0.5), [1, 0]),
        ],
        ids=["lower-search-error", "unchanged-model", "length-before-search-error"],
    )
    def test_ties_go_to_the_lower_search_error(self, first, second, order):
        """Ties: length, then search error, then first evaluated. (clause)"""
        # Each model is (length, search error); the final errors are equal.
        models = [
            M(["X_0"] * n, 0.2) if search is None else M(["X_0"] * n, search, refitted_error=0.2)
            for n, search in (first, second)
        ]
        result = R(models, [0, 1])
        assert [id(m) for m in result.top_models()] == [id(models[i]) for i in order]
        assert [id(m) for m in result.pareto_front()] == [id(models[order[0]])]

    # Reason: clause (k defaults to top_k; 0 none; negative all) + detail (k = 0 and k > n).
    @pytest.mark.parametrize(
        "top_k, k, expected",
        [(2, None, [1, 2]), (20, 0, []), (20, 5, [1, 2, 0]), (20, -1, [1, 2, 0]), (0, None, []), (-1, None, [1, 2, 0])],
        ids=["default-top_k", "k-0", "k-beyond", "k-negative", "top_k-0", "top_k-negative"],
    )
    def test_top_models_k(self, top_k, k, expected):
        models = [M(["X_0"], 0.3), M(["X_1"], 0.1), M(["C"], 0.2)]
        top = R(models, [0, 1, 2], top_k=top_k).top_models(k)
        assert [id(m) for m in top] == [id(models[i]) for i in expected]

    @staticmethod
    def _scored_models():
        """Errors 0.1, 0.4, 0.2, 0.3 and a failed model; held-out RMSE 3, nan, 1, none and 0."""
        models = [M(["X_0"], 0.1), M(["X_2"], 0.4), M(["X_1"], 0.2), M(["C"], 0.3), F()]
        for i, value in {0: 3.0, 1: NAN, 2: 1.0, 4: 0.0}.items():
            models[i].add_augmentation("test", {"value": value, "metric": "rmse"}, HoldoutMetric._type)
        return models

    @pytest.mark.parametrize(
        "by, order",
        [
            ("test", [2, 0, 3, 1, 4]),
            (lambda m: -m.error if math.isfinite(m.error) else -9.0, [1, 3, 2, 0, 4]),
            (lambda m: 7, [0, 2, 3, 1, 4]),
            ([lambda m: m.expr != ["C"], "test"], [3, 2, 0, 1, 4]),
            ([], [0, 2, 3, 1, 4]),
        ],
        ids=["augmentation", "function", "ties-by-error", "list", "empty-list"],
    )
    def test_top_models_by(self, by, order):
        """Lowest first; no data or nan after those with a value, failed models last. (clause)"""
        models = self._scored_models()
        result = R(models, list(range(5)))
        assert [id(m) for m in result.top_models(by=by)] == [id(models[i]) for i in order]
        assert [id(m) for m in result.top_models(2, by=by)] == [id(models[i]) for i in order[:2]]
        assert [id(m) for m in result.all_models] == [id(m) for m in models]
        assert result.best_expr == "X_0"

    def test_top_models_by_works_after_a_json_round_trip(self):
        """The sort key comes from the saved data, not from the augmenter object. (implied)"""
        result = R(self._scored_models(), list(range(5)))
        loaded = EvalResult.from_dict(json.loads(json.dumps(result.to_dict())))
        assert [m.expr for m in loaded.top_models(2, by="test")] == [["X_1"], ["X_0"]]

    @pytest.mark.parametrize(
        "by, error, match",
        [
            ("tset", ValueError, "'tset'.*'test'"),
            (["test", 3], TypeError, "int"),
            ("latex", NotImplementedError, "ExpressionToLatex"),
            ("gone", ImportError, "no_such_module"),
        ],
        ids=["unknown-name", "wrong-type", "no-sort-key", "not-importable"],
    )
    def test_top_models_by_raises(self, by, error, match):
        """Each unusable ``by`` raises, naming the problem. (clause)"""
        models = self._scored_models()
        models[0].add_augmentation("latex", {"expr_latex": "x"}, ExpressionToLatex._type)
        models[0].add_augmentation("gone", {"value": 1.0}, "no_such_module.Augmenter")
        with pytest.raises(error, match=match):
            R(models, list(range(5))).top_models(by=by)

    @pytest.mark.parametrize("models", [[], [F()]], ids=["no-models", "all-failed"])
    def test_top_models_by_without_scored_models(self, models):
        """Without scored models, any name gives the usual order. (detail)"""
        assert R(models, list(range(len(models)))).top_models(by="test") == models

    def test_top_models_by_calls_the_function_only_for_scored_models(self):
        """A function can use what failed models lack, such as fitted constants. (clause)"""
        models = [
            F(),
            ModelResult(["C"], 0.1, parameters=np.array([2.0])),
            ModelResult(["X_0"], 0.2, parameters=np.array([1.0])),
        ]
        result = R(models, [0, 1, 2])
        assert [m.error for m in result.top_models(by=lambda m: m.parameters[0])] == [0.2, 0.1, INF]

    # Reason: clause ("lowest finite error"; "+inf if every model failed, nan if none was evaluated").
    @pytest.mark.parametrize(
        "models, expected",
        [
            ([], NAN),
            ([F()], INF),
            ([M(["X_0"], 0.5), F(), M(["C"], 0.2)], 0.2),
            ([L(1, NAN, "undefined"), L(2, 0.5)], 0.5),
            ([L(1, NAN, "undefined")], INF),
        ],
        ids=["none", "all-failed", "lowest", "nan-skipped", "only-nan-errors"],
    )
    def test_min_error(self, models, expected):
        np.testing.assert_equal(R(models, list(range(len(models)))).min_error, expected)

    # Reason: clause (tokens of top_models(1)[0] joined; still the top failed model if all failed;
    # "" if none evaluated).
    @pytest.mark.parametrize(
        "models, expected",
        [
            ([], ""),
            ([M(["X_0"], 0.5), M(["C", "*", "X_0"], 0.05)], "C*X_0"),
            ([F(["X_0", "+", "X_1"]), F(["X_1", "X_0"])], "X_1X_0"),
        ],
        ids=["none", "best", "all-failed"],
    )
    def test_best_expr(self, models, expected):
        assert R(models, list(range(len(models)))).best_expr == expected

    # Reason: clause (top_models(1)[0] as an Expression in symbol_library, with the model's
    # free_constants; None if no model was evaluated).
    def test_best_expression(self):
        library = SymbolLibrary.from_symbol_list(["+", "*", "C"], 1)
        spec = Constant(label="C_1", value=2.5, fixed=True)
        result = R(
            [M(["X_0"], 0.5), M(["C_1", "*", "X_0"], 0.1, free_constants=(spec,))], [0, 1], symbol_library=library
        )
        best = result.best_expression
        assert isinstance(best, Expression)
        assert (list(best.tokens), best.symbol_library, best.free_constants) == (["C_1", "*", "X_0"], library, (spec,))
        assert R([], []).best_expression is None
        # All failed (error inf): the tie is broken by length, so the shorter failed model.
        failed = R([F(["X_0", "+", "X_0"]), F(["X_0"])], [0, 1], symbol_library=library)
        assert list(failed.best_expression.tokens) == ["X_0"]

    # Reason: clause (symbol_library None: the library active when best_expression is read).
    def test_best_expression_without_library_uses_active(self):
        result = R([M(["X_0"], 0.5)], [0])
        custom, default = SymbolLibrary.from_symbol_list(["+"], 1), SymbolLibrary.from_symbol_list(["*"], 1)
        with custom:
            assert result.best_expression.symbol_library is custom
        SymbolLibrary.set_default(default)  # reset after each test by conftest
        assert result.best_expression.symbol_library is default

    # Reason: clause (success = min_error < success_threshold, False without threshold) + detail
    # (a nan threshold is never reached).
    @pytest.mark.parametrize(
        "models, threshold, expected",
        [
            ([M(["X_0"], 0.05)], 0.1, True),
            ([M(["X_0"], 0.1)], 0.1, False),
            ([M(["X_0"], 0.05)], None, False),
            ([], 0.1, False),
            ([F()], 0.1, False),
            ([M(["X_0"], 0.05)], NAN, False),
        ],
        ids=["below", "equal", "no-threshold", "no-models", "all-failed", "nan-threshold"],
    )
    def test_success(self, models, threshold, expected):
        assert R(models, list(range(len(models))), success_threshold=threshold).success is expected

    def test_ranking_follows_a_replaced_model(self):
        """Detail (Phase 3 decision a): the ranking reflects all_models as it is now, even after an
        in-place replacement that keeps its length."""
        result = R([M(["X_0"], 0.5), M(["X_1"], 0.3)], [0, 1])
        assert result.min_error == 0.3
        better = M(["C"], 0.1)
        result.all_models[0] = better
        assert (result.top_models(1), result.min_error, result.best_expr) == ([better], 0.1, "C")


# Shared hand example: failed X_0X_1, X_0 0.5, X_1 0.1; calls F, 0.5, F, 0.1.
H_MODELS = [F(), M(["X_0"], 0.5), M(["X_1"], 0.1)]
H_TRACE = [0, 1, 0, 2]


def trace_runs():
    """(errors per model, trace): up to 6 models with errors from a small pool incl. inf, and a
    trace of up to 25 calls into them."""
    return st.integers(1, 6).flatmap(
        lambda n: st.tuples(
            st.lists(st.sampled_from([0.1, 0.5, 1.0, INF]), min_size=n, max_size=n),
            st.lists(st.integers(0, n - 1), max_size=25),
        )
    )


class TestSpecEvalResultTrace:
    # Reason: clause (strict improvement, 1-based calls, failed never incumbent, a tie is not an
    # improvement, so the last entry need not be top_models(1)[0]).
    @pytest.mark.parametrize(
        "models, trace, expected, best",
        [
            ([F(), L(3, 0.5), L(1, 0.5), L(1, 0.2)], [0, 1, 2, 1, 3], [(2, 1), (5, 3)], 3),
            ([L(3, 0.2), L(1, 0.2)], [0, 1], [(1, 0)], 1),
        ],
        ids=["failed-first-and-tie", "tie-broken-by-length"],
    )
    def test_best_so_far(self, models, trace, expected, best):
        result = R(models, trace)
        assert result.best_so_far() == expected
        assert result.top_models(1)[0] is models[best]

    # Reason: clause ("empty if no model was scored successfully").
    @pytest.mark.parametrize("models, trace", [([], []), ([F()], [0, 0])], ids=["no-models", "all-failed"])
    def test_best_so_far_empty(self, models, trace):
        assert R(models, trace).best_so_far() == []

    # Reason: clause (first call whose model is strictly below threshold; defaults to
    # success_threshold) + detail (nan threshold gives None).
    @pytest.mark.parametrize(
        "threshold, expected",
        [(1.0, 2), (0.5, 4), (0.11, 4), (0.1, None), (INF, 2), (NAN, None), (None, 4)],
        ids=["1.0", "equal-not-enough", "0.11", "never", "inf", "nan", "default"],
    )
    def test_calls_to_threshold(self, threshold, expected):
        result = R(H_MODELS, H_TRACE, success_threshold=0.3)
        assert result.calls_to_threshold(threshold) == expected

    # Reason: clause (Raises ValueError without threshold and success_threshold).
    def test_calls_to_threshold_without_threshold_raises(self):
        with pytest.raises(ValueError, match="threshold"):
            R(H_MODELS, H_TRACE).calls_to_threshold()

    # Reason: clause (best finite error per budget, in budget order, nan before any score, past
    # the end the final best) + detail (budgets <= 0 give nan).
    @pytest.mark.parametrize(
        "budgets, expected",
        [
            ([-1, 0, 1, 2, 3, 4, 10], [NAN, NAN, NAN, 0.5, 0.5, 0.1, 0.1]),
            ([4, 2], [0.1, 0.5]),
            ([], np.empty(0)),
        ],
        ids=["each-budget", "order-kept", "empty"],
    )
    def test_best_error_within(self, budgets, expected):
        out = R(H_MODELS, H_TRACE).best_error_within(budgets)
        assert out.shape == (len(budgets),)
        np.testing.assert_equal(out, expected)

    # Reason: implied (consistency: best_so_far, best_error_within and calls_to_threshold describe
    # the same incumbent history).
    @given(trace_runs())
    def test_trace_measures_agree(self, run):
        errors, trace = run
        models = [M([f"X_{i}"], e, "ok" if e < INF else "invalid", scored=e < INF) for i, e in enumerate(errors)]
        result = R(models, trace)
        for count in COUNTS:
            history = result.best_so_far(count)
            for position, index in history:
                assert result.best_error_within([position], count)[0] == errors[index]
                before = result.best_error_within([position - 1], count)[0]
                assert np.isnan(before) or before > errors[index]
            for t in (0.3, 0.7, 2.0):
                first = next((position for position, index in history if errors[index] < t), None)
                assert result.calls_to_threshold(t, count) == first

    # Reason: clause (counts per status, each model once or each call; STATUSES key order; zeros).
    def test_status_counts(self):
        models = [M(["X_0"], 0.1), F(["X_1"]), F(["X_2"]), M(["C"], INF, "rejected")]
        result = R(models, [0, 1, 1, 2, 3, 3, 3])
        unique = result.status_counts()
        assert unique == {"ok": 1, "invalid": 2, "rejected": 1, "undefined": 0, "error": 0}
        assert list(unique) == list(STATUSES)
        call = result.status_counts("proposed")
        assert call == {"ok": 1, "invalid": 3, "rejected": 3, "undefined": 0, "error": 0}
        assert list(call) == list(STATUSES)

    # Reason: clause (shortest first, failed excluded, best of each length with the first
    # evaluated on ties, strictly lower than every shorter one; empty without a finite error).
    @pytest.mark.parametrize(
        "models, expected",
        [
            (
                [
                    L(3, 0.2),
                    L(1, 0.5),
                    L(2, 0.5),
                    L(2, 0.3),
                    L(4, 0.2),
                    M(["X_1"], INF, "invalid"),
                    L(5, NAN, "undefined"),
                ],
                [1, 3, 0],
            ),
            ([L(1, 0.4), L(1, 0.4)], [0]),
            ([F()], []),
            ([], []),
        ],
        ids=["definition", "tie-first-evaluated", "all-failed", "empty"],
    )
    def test_pareto_front(self, models, expected):
        front = R(models, list(range(len(models)))).pareto_front()
        assert [id(m) for m in front] == [id(models[i]) for i in expected]

    # Reason: implied (property of the documented front: lengths increase, errors strictly
    # decrease, and the last model is top_models(1)[0] when its error is finite).
    @given(trace_runs())
    def test_pareto_front_is_monotone_and_ends_at_best(self, run):
        errors, _ = run
        models = [L(1 + i % 3, e, "ok" if e < INF else "invalid") for i, e in enumerate(errors)]
        result = R(models, list(range(len(models))))
        front = result.pareto_front()
        assert all(len(a.expr) < len(b.expr) and a.error > b.error for a, b in zip(front, front[1:]))
        if math.isfinite(result.min_error):
            assert front[-1] is result.top_models(1)[0]
        else:
            assert front == []


_CA = M(["X_0"], 0.5)
_CB = M(["C", "*", "X_0"], 0.1)


def compact_result(**kwargs):
    """A compact result whose summary disagrees with its kept models on purpose, so an answer
    derived from the models instead of the summary is caught."""
    summary = RunSummary(
        counts=at(14, 12, 7, 5, 3),
        skips={"dup": 2},
        incumbents=[(at(2, 1, 1, 1, 1), 0, _CA), (at(7, 5, 4, 3, 2), 4, _CB)],
        status_counts={
            "proposed": {"ok": 9, "invalid": 3, "rejected": 0, "undefined": 0, "error": 0},
            "unique": {"ok": 5, "invalid": 2, "rejected": 0, "undefined": 0, "error": 0},
            "scored": {"ok": 5, "invalid": 0, "rejected": 0, "undefined": 0, "error": 0},
        },
        top_models=[_CB],
        pareto_front=[_CB],
    )
    return R([], [], **{"top_k": 1, "summary": summary, **kwargs})


class TestSpecCompactResult:
    # Reason: clause (a compact result answers from its summary; best_so_far indices refer to the
    # full run, decision 4).
    def test_compact_result_reads_the_summary(self):
        result = compact_result()
        assert (result.num_evaluated, result.evaluation_calls) == (7, 12)
        assert result.status_counts() == {"ok": 5, "invalid": 2, "rejected": 0, "undefined": 0, "error": 0}
        assert result.status_counts("proposed") == {"ok": 9, "invalid": 3, "rejected": 0, "undefined": 0, "error": 0}
        assert (result.counts, result.skips) == (at(14, 12, 7, 5, 3), {"dup": 2})
        assert result.best_so_far() == [(1, 0), (5, 4)]
        assert result.best_so_far("steps") == [(1, 0), (2, 4)]
        assert [id(m) for m in result.pareto_front()] == [id(_CB)]
        assert result.min_error == 0.1
        assert result.calls_to_threshold(0.3) == 5
        np.testing.assert_equal(result.best_error_within([0, 1, 4, 5, 20]), [NAN, 0.5, 0.5, 0.1, 0.1])

    def test_compact_result_has_no_all_models(self):
        """Reading or giving all_models with a summary raises; ==, repr and copies still work. (clause)"""
        result = compact_result()
        with pytest.raises(ValueError, match="iter_models"):
            result.all_models
        with pytest.raises(ValueError, match="all_models must be"):
            dataclasses.replace(result, all_models=[_CB])
        same = copy.deepcopy(result)
        assert same == result
        assert ("top_models" in repr(result), "all_models" in repr(result)) == (True, False)
        full = R([_CB], [0], top_k=1)
        assert (full != result, result != full) == (True, True)
        same.summary.top_models[:] = [_CA]
        assert same != result

    def test_compact_trace_raises(self):
        """A compact result has no trace; the error points to open_checkpoint. (clause)"""
        with pytest.raises(ValueError, match="open_checkpoint"):
            compact_result().trace()

    # Reason: clause (top_models: k beyond the kept ones, or negative, gives the kept ones).
    def test_compact_top_models_are_the_kept_ones(self):
        result = compact_result(top_k=2)
        result.summary.top_models[:] = [_CB, _CA]
        assert [id(m) for m in result.top_models(5)] == [id(_CB), id(_CA)]
        assert [id(m) for m in result.top_models(-1)] == [id(_CB), id(_CA)]

    def test_compact_top_models_by_include_the_front(self):
        """With ``by``, the kept models and those of the front are sorted, each once. (clause)"""
        result = compact_result(top_k=2)
        short = ModelResult(["X_1"], 0.9)
        result.summary.top_models[:] = [_CB, _CA]
        result.summary.pareto_front[:] = [short, copy.deepcopy(_CB)]
        assert [id(m) for m in result.top_models(-1, by=lambda m: -m.error)] == [id(short), id(_CA), id(_CB)]
        assert [id(m) for m in result.top_models(by=lambda m: -m.error)] == [id(short), id(_CA)]


def compact_result_with_refitted_front():
    """A compact result with a checkpoint, and a model with search fields on its front."""
    result = compact_result(checkpoint={"path": "/r.sqlite", "fingerprint": {}})
    result.summary.pareto_front[:] = [full_model()]
    return result


def old_format(result, version, skips):
    """The saved form of ``result`` as SRToolkit wrote it in format 4 (2.0) or 5."""
    data = {**saved(result), "format_version": version, "trace": result.trace(), "skips": skips}
    for name in (
        "history",
        "counts",
        "deterministic",
        "targets_accessed",
        "single_pass",
        "seed",
        *(["symbol_library"] if version == 4 else []),
    ):
        del data[name]
    for model in data["all_models"]:
        del model["scored"]
    segment = {"calls": 0, "success_threshold": None, "callbacks": [], "previous_stop_reason": None}
    data["limits"] = [
        {**segment, "max_evaluations": 50},
        {**segment, "max_evaluations": -1, "calls": 50, "previous_stop_reason": "max_evaluations"},
    ]
    data["stop_reason"] = "max_evaluations"
    return data


def full_result():
    return R(
        [M(["X_0"], 0.5, scored=True), full_model(), F()],
        RunHistory(
            step=[1, 1, -1, 2, 2, 2],
            idx=[0, 1, 2, 0, 1, -1],
            skip=[-1, -1, -1, 0, -1, 1],
            reasons=["evaluated", "rejected"],
            step_times=[0.5, NAN],
        ),
        approach_name="MyApproach",
        ranking="bed",
        success_threshold=0.3,
        top_k=5,
        dataset_name="ds",
        metadata={"arr": np.array([1, 2], dtype=np.int32), "t": (1, 2), 3: "int key"},
        wall_time=1.5,
        augmentations={"aug": {"v": 1, "_type": "Aug"}},
        default_constant=uniform_default((-2.0, 4.0)),
        stop_reason="budget:proposed",
        checkpoint={"path": "/runs/r.sqlite", "fingerprint": {"seed": 0}},
        limits=[_SEGMENT, {**_SEGMENT, "calls": 4}],
        symbol_library=SymbolLibrary.from_symbol_list(["+", "*", "C"], 1),
        deterministic=False,
        targets_accessed=True,
        single_pass=True,
        seed=3,
    )


class TestSpecEvalResultSerialization:
    # Reason: clause (from_dict restores the result from to_dict) + detail (incumbents come back
    # as tuples, arrays/tuples/int keys in metadata, the input dict is not modified).
    @pytest.mark.parametrize(
        "make",
        [full_result, compact_result_with_refitted_front],
        ids=["full", "compact"],
    )
    def test_eval_result_json_round_trip_restores_every_field(self, make):
        result = make()
        data = saved(result)
        before = copy.deepcopy(data)
        back = EvalResult.from_dict(data)
        assert data == before
        for name in (
            *(["all_models"] if result.summary is None else []),
            "history",
            "approach_name",
            "success_threshold",
            "top_k",
            "dataset_name",
            "wall_time",
            "augmentations",
            "stop_reason",
            "summary",
            "checkpoint",
            "limits",
            "deterministic",
            "ranking",
            "targets_accessed",
            "single_pass",
            "seed",
        ):
            assert getattr(back, name) == getattr(result, name), name
        np.testing.assert_equal(back.history.step_times, result.history.step_times)  # not compared by ==
        assert (back.symbol_library is None) == (result.symbol_library is None)
        if result.symbol_library is not None:
            assert back.symbol_library.to_dict() == result.symbol_library.to_dict()
        if result.summary is not None:
            assert all(type(entry) is tuple for entry in back.summary.incumbents)
            assert back.summary.pareto_front[0].refitted_error == 0.125
            np.testing.assert_array_equal(back.summary.pareto_front[0].refitted_parameters, [1.0, -3.0])
        else:
            assert back.default_constant.to_dict() == result.default_constant.to_dict()
            assert back.metadata["arr"].dtype == np.int32
            np.testing.assert_array_equal(back.metadata["arr"], [1, 2])
            assert (type(back.metadata["t"]), back.metadata[3]) == (tuple, "int key")

    # Reason: clause (to_dict holds "format_version": 6 and the derived summaries; min_error nan is
    # written as NaN).
    def test_to_dict_holds_version_and_summaries(self):
        result = full_result()
        d = result.to_dict()
        assert d["format_version"] == 6
        assert (d["min_error"], d["best_expr"], d["success"]) == (0.125, "C*X_0+C", True)
        assert (d["num_evaluated"], d["counts"]["proposed"], d["skips"]) == (3, 4, {"evaluated": 1, "rejected": 1})
        assert d["status_counts"] == {"ok": 2, "invalid": 1, "rejected": 0, "undefined": 0, "error": 0}
        assert "NaN" in json.dumps(R([], []).to_dict())
        assert compact_result().to_dict()["all_models"] is None

    @pytest.mark.parametrize("version", [4, 5], ids=["format-4", "format-5"])
    def test_from_dict_reads_old_formats(self, version):
        """Formats 4 and 5 load: calls kept, skips unplaced, no steps, scored from the status. (clause)"""
        statuses = ["ok", "undefined", "invalid", "rejected", "error"]
        models = [M([f"X_{i}"], 0.5 if s == "ok" else INF, s) for i, s in enumerate(statuses)]
        data = old_format(R(models, [0, 1, 0, 2, 3, 4]), version, skips={"evaluated": 2})
        back = EvalResult.from_dict(data)
        assert [m.scored for m in back.all_models] == [True, True, False, None, None]
        assert (back.trace(), back.skips) == ([0, 1, 0, 2, 3, 4], {"evaluated": 2})
        assert back.counts == {"generated": None, "proposed": 6, "unique": 5, "scored": None, "steps": 0}
        assert (back.symbol_library is None, back.deterministic) == (True, True)
        assert (back.targets_accessed, back.single_pass, back.seed) == (None, None, None)
        # max_evaluations became the budget's limit on calls; negative was no limit.
        assert [segment.pop("budget") for segment in back.limits] == [Budget(proposed=50).to_dict(), Budget().to_dict()]
        assert back.limits[1] == {
            "calls": 50, "success_threshold": None, "callbacks": [], "previous_stop_reason": "budget:proposed"
        }  # fmt: skip
        assert back.stop_reason == "budget:proposed"
        data["limits"][1].update(max_evaluations=1, previous_stop_reason="interrupted")
        data["stop_reason"] = "early_stopping:max_evaluations"
        back = EvalResult.from_dict(data)
        assert (back.limits[1]["budget"]["proposed"], back.limits[1]["previous_stop_reason"]) == (1, "interrupted")
        assert back.stop_reason == "early_stopping:budget:proposed"
        assert EvalResult.from_dict({**data, "stop_reason": "exhausted"}).stop_reason == "exhausted"

    @pytest.mark.parametrize(
        "skips, unknown", [({"evaluated": 2}, ["generated", "scored", "steps"]), ({}, ["scored", "steps"])]
    )
    def test_from_dict_reads_old_compact_result(self, skips, unknown):
        """An old compact result knows its calls and unique models, and without skips what was generated. (clause)"""
        counts = {"ok": 5, "invalid": 2, "rejected": 0, "undefined": 0, "error": 0}
        data = old_format(R([_CB], []), 5, skips=skips)
        data["summary"] = {
            "num_evaluated": 7,
            "evaluation_calls": 12,
            "incumbents": [[1, 0, _CA.to_dict()], [5, 3, _CB.to_dict()]],
            "status_counts": counts,
            "call_status_counts": {**counts, "ok": 10},
            "pareto_front": [_CB.to_dict()],
        }
        back = EvalResult.from_dict(data)
        assert (back.num_evaluated, back.evaluation_calls, back.skips) == (7, 12, skips)
        assert [(m.expr, m.error) for m in back.top_models()] == [(_CB.expr, _CB.error)]  # saved as all_models
        assert (back.status_counts(), back.status_counts("proposed")["ok"]) == (counts, 10)
        # The model with index 3 is the 4th unique one.
        assert (back.best_so_far(), back.best_so_far("unique")) == ([(1, 0), (5, 3)], [(1, 0), (4, 3)])
        for count in unknown:
            with pytest.raises(ValueError, match=count):
                back.best_so_far(count)
        if not skips:
            assert (back.counts["generated"], back.best_so_far("generated")) == (12, [(1, 0), (5, 3)])

    def test_from_dict_reads_earlier_format_6_compact(self):
        """Format 6 with the top models under all_models and no seed loads. (clause)"""
        data = saved(compact_result(seed=3))
        data["all_models"] = data["summary"].pop("top_models")
        del data["seed"]
        assert EvalResult.from_dict(data) == compact_result(seed=None)

    # Reason: clause (symbol_library is not compared by ==, so a reloaded result equals the original).
    def test_reloaded_result_with_library_equals_original(self):
        result = R([M(["X_0"], 0.5)], [0], symbol_library=SymbolLibrary.from_symbol_list(["+"], 1))
        back = EvalResult.from_dict(saved(result))
        assert back.symbol_library is not result.symbol_library
        assert back == result
        assert back != R([M(["X_0"], 0.5)], [0], symbol_library=result.symbol_library, approach_name="other")

    @pytest.mark.parametrize("field", [{"deterministic": False}, {"seed": 3}], ids=["deterministic", "seed"])
    def test_eval_results_differ_by_field(self, field):
        """== compares every field but symbol_library. (detail)"""
        assert R([M(["X_0"], 0.5)], [0]) != R([M(["X_0"], 0.5)], [0], **field)

    def test_from_dict_recomputes_summaries(self):
        """Detail: the saved summaries are for reading the file; from_dict derives them again."""
        data = saved(full_result())
        data.update(min_error=99.0, best_expr="zz")
        back = EvalResult.from_dict(data)
        assert (back.min_error, back.best_expr) == (0.125, "C*X_0+C")

    # Reason: clause (Raises ValueError if format_version is not 4, 5 or 6, or a model cannot be loaded).
    @pytest.mark.parametrize(
        "mutate, match",
        [
            # Missing: the message says the file is from an older SRToolkit version.
            (lambda d: d.pop("format_version"), "older SRToolkit version"),
            (lambda d: d.update(format_version=7), "format_version"),
            (lambda d: d["all_models"][0].update(status="bogus"), "status"),
        ],
        ids=["missing-version", "version-7", "bad-model"],
    )
    def test_eval_result_from_dict_rejects(self, mutate, match):
        data = saved(full_result())
        mutate(data)
        with pytest.raises(ValueError, match=match):
            EvalResult.from_dict(data)


# =============================================================================================
# Budget, RunHistory and counts.
# =============================================================================================


class TestBudget:
    def test_as_budget(self):
        """An int is proposed, None no limits, a Budget itself; a timedelta is seconds. (clause)"""
        budget = Budget(steps=3, time=timedelta(minutes=2))
        assert _as_budget(budget) is budget
        assert _as_budget(7) == Budget(None, 7, None, None, None, None)
        assert _as_budget(None) == Budget()
        assert budget.time == 120.0

    @pytest.mark.parametrize(
        "budget, counts, time, expected",
        [
            (Budget(proposed=5), {"proposed": 4}, 0.0, None),
            (Budget(proposed=5), {"proposed": 5}, 0.0, "proposed"),
            (Budget(proposed=5), {"proposed": 6}, 0.0, "proposed"),
            (Budget(scored=2, unique=3), {"scored": 2, "unique": 3}, 0.0, "unique"),
            (Budget(steps=2, time=9.5), {"steps": 1}, 9.5, "time"),
            (Budget(steps=1), {}, 9.5, None),
            (Budget(), {"proposed": 10**9}, 1e9, None),
        ],
        ids=["below", "at", "above", "first-in-order", "time", "missing-count", "no-limits"],
    )
    def test_budget_reached(self, budget, counts, time, expected):
        """reached names the first limit reached, in the order of the arguments. (clause)"""
        assert budget.reached(counts, time) == expected

    @pytest.mark.parametrize(
        "limits, error",
        [
            ({"proposed": True}, TypeError),
            ({"steps": 1.5}, TypeError),
            ({"scored": "3"}, TypeError),
            ({"time": "3"}, TypeError),
            ({"unique": 0}, ValueError),
            ({"generated": -1}, ValueError),
            ({"time": 0}, ValueError),
            ({"time": NAN}, ValueError),
            ({"time": float("inf")}, ValueError),
        ],
        ids=["bool", "float", "str", "time-str", "zero", "negative", "time-zero", "time-nan", "time-inf"],
    )
    def test_budget_rejects_bad_limits(self, limits, error):
        """A limit of a wrong type, not positive or infinite raises, naming the field. (clause)"""
        with pytest.raises(error, match=next(iter(limits))):
            Budget(**limits)

    def test_budget_round_trip(self):
        """A budget survives JSON, numpy integers included. (clause)"""
        budget = Budget(proposed=np.int64(5), time=1.5)
        assert Budget.from_dict(json.loads(json.dumps(budget.to_dict()))) == budget
        assert budget.time == 1.5


# Step 1: X_0 .5 | skip of X_0 | C*X_0+C rejected before scoring. No step: X_0 again | X_1 .3.
# Step 2: skip without a model | C .1.
COUNT_MODELS = [
    M(["X_0"], 0.5, scored=True),
    M(["C", "*", "X_0", "+", "C"], INF, "rejected", scored=False),
    M(["X_1"], 0.3, scored=True),
    M(["C"], 0.1, scored=True),
]


def count_run():
    history = RunHistory(
        step=[1, 1, 1, -1, -1, 2, 2],
        idx=[0, 0, 1, 0, 2, -1, 3],
        skip=[-1, 0, -1, -1, -1, 1, -1],
        reasons=["evaluated", "not_expression"],
    )
    return R(COUNT_MODELS, history, success_threshold=0.2)


def random_histories():
    """(number of models, history): calls and skips of up to 5 models, each called in order first."""
    row = st.tuples(st.integers(0, 4), st.sampled_from([-1, -1, 0, 1]))
    return st.lists(row, max_size=20).map(
        lambda rows: RunHistory([-1] * len(rows), [i for i, _ in rows], [s for _, s in rows], ["a", "b"])
    )


class TestCounts:
    def test_history_from_calls(self):
        """from_calls: calls only, no steps; histories compare by value, without the times. (clause)"""
        history = RunHistory.from_calls([0, 1, 0])
        assert (history.idx.tolist(), history.skips) == ([0, 1, 0], {})
        assert (set(history.step), set(history.skip), len(history.step_times)) == ({-1}, {-1}, 0)
        assert history == RunHistory.from_calls([0, 1, 0]) != RunHistory.from_calls([0, 1, 1])
        assert RunHistory(step_times=[1.0]) == RunHistory(step_times=[2.0])

    def test_history_saves_a_cut_short_step_as_null(self):
        """A nan step time is saved as None, so the JSON is valid, and loads as nan. (clause)"""
        data = RunHistory(step_times=[1.0, NAN]).to_dict()
        assert data["step_times"] == [1.0, None]
        np.testing.assert_equal(RunHistory.from_dict(data).step_times, [1.0, NAN])

    @pytest.mark.parametrize(
        "count, expected",
        [
            ("generated", [0, 0, 1, 0, 2, None, 3]),
            ("proposed", [0, 1, 0, 2, 3]),
            ("unique", [0, 1, 2, 3]),
            ("scored", [0, 2, 3]),
        ],
    )
    def test_trace_per_count(self, count, expected):
        """trace gives the model indices of a count, None for a skip without a model. (clause)"""
        assert count_run().trace(count) == expected

    def test_counts_and_skips(self):
        """counts, skips and status_counts of the example run. (clause)"""
        result = count_run()
        assert result.counts == {"generated": 7, "proposed": 5, "unique": 4, "scored": 3, "steps": 2}
        assert result.skips == {"evaluated": 1, "not_expression": 1}
        rejected = [result.status_counts(count)["rejected"] for count in ("proposed", "unique", "scored")]
        assert rejected == [1, 1, 0]

    @given(random_histories())
    def test_counts_are_nested(self, history):
        """Each count is part of the one before it. (implied)"""
        result = R([M(["X_0"] * (i + 1), 0.1, scored=i != 2) for i in range(5)], history)
        sizes = [result.counts[count] for count in COUNTS]
        assert sizes == sorted(sizes, reverse=True)
        assert sizes == [len(result.trace(count)) for count in COUNTS]

    @pytest.mark.parametrize(
        "count, positions",
        [
            ("generated", [1, 5, 7]),
            ("proposed", [1, 4, 5]),
            ("unique", [1, 3, 4]),
            ("scored", [1, 2, 3]),
            # The row of X_1 is outside a step, after step 1.
            ("steps", [1, 1, 2]),
        ],
        ids=["generated", "proposed", "unique", "scored", "outside-step"],
    )
    def test_measures_per_count(self, count, positions):
        """The measures count positions in the count. (clause)"""
        result = count_run()
        assert result.best_so_far(count) == list(zip(positions, [0, 2, 3]))
        assert result.calls_to_threshold(count=count) == positions[2]
        within = result.best_error_within([0, positions[1], positions[2]], count)
        np.testing.assert_equal(within, [NAN, 0.3, 0.1])

    @pytest.mark.parametrize(
        "call",
        [
            lambda r, s: r.trace(s),
            lambda r, s: r.best_so_far(s),
            lambda r, s: r.calls_to_threshold(1.0, s),
            lambda r, s: r.best_error_within([1], s),
            lambda r, s: r.status_counts(s),
        ],
        ids=["trace", "best_so_far", "calls_to_threshold", "best_error_within", "status_counts"],
    )
    @pytest.mark.parametrize("count", ["Unique", "call", None])
    def test_unknown_count_raises(self, call, count):
        """An unknown count raises ValueError in every method that takes one. (clause)"""
        with pytest.raises(ValueError, match="count"):
            call(count_run(), count)

    def test_count_not_available_raises(self):
        """A count the run does not know raises; so do skips and steps where they make no sense. (clause)"""
        no_steps = R([M(["X_0"], 0.5)], RunHistory([-1], [0], [-1], unplaced_skips={"evaluated": 1}))
        for count in ("steps", "generated", "scored"):  # scored: the model's flag is None
            with pytest.raises(ValueError, match=count):
                no_steps.best_so_far(count)
        with pytest.raises(ValueError, match="skips"):
            count_run().status_counts("generated")
        with pytest.raises(ValueError, match="steps"):
            count_run().trace("steps")
