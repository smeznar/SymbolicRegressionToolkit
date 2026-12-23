"""Spec tests for SRToolkit.utils.settings, written from the docstrings (quality review)."""

import copy
import dataclasses
import json
import pickle
import sys
from dataclasses import dataclass

import numpy as np
import pytest

from SRToolkit.bundle import _store, install, pack
from SRToolkit.utils.expression_simplifier import DefaultRules
from SRToolkit.utils.settings import (
    BEDSettings,
    EstimationSettings,
    EvaluatorSettings,
    HoldoutSettings,
    LeastSquaresSettings,
    LevenbergMarquardtSettings,
    MinimizeSettings,
    RefitSettings,
    RMSESettings,
    Settings,
    SettingsSection,
)


@dataclass(frozen=True, eq=False)
class _MySection(SettingsSection):
    name = "my_ranking"
    alpha: float = 0.5


@dataclass(frozen=True, eq=False)
class _OtherSection(SettingsSection):
    name = "my_ranking"
    alpha: float = 0.5


@dataclass(frozen=True, eq=False)
class _BEDChild(BEDSettings):
    pass


_MY_PATH = f"{_MySection.__module__}._MySection"
_GT = np.arange(10.0).reshape(5, 2)


def _pickled(obj):
    return pickle.loads(pickle.dumps(obj))


# --------------------------------------------------------------------------- #
# Shared section behaviour
# --------------------------------------------------------------------------- #
class TestSections:
    @pytest.mark.parametrize(
        "cls, field, default",
        [
            (EvaluatorSettings, "simplify_expr", False),
            (EvaluatorSettings, "canonicalise_constants", False),
            (EvaluatorSettings, "fold_constants", "none"),
            (EvaluatorSettings, "simplify_max_iterations", 30),
            (EvaluatorSettings, "simplify_max_nodes", 10_000),
            (EvaluatorSettings, "simplify_max_time", None),
            (EvaluatorSettings, "simplify_fold_aware", True),
            (EvaluatorSettings, "max_consecutive_skips", 10000),
            (EvaluatorSettings, "max_constants", 8),
            (EvaluatorSettings, "max_expr_length", -1),
            (EvaluatorSettings, "backend", "stack"),
            (EvaluatorSettings, "ranking_seed", None),
            (EstimationSettings, "estimator_class", "levenberg_marquardt"),
            (EstimationSettings, "num_starts", None),
            (LevenbergMarquardtSettings, "ftol", 1e-3),
            (LevenbergMarquardtSettings, "xtol", 1e-8),
            (LevenbergMarquardtSettings, "max_steps", 100),
            (LevenbergMarquardtSettings, "screening_points", 50),
            (LevenbergMarquardtSettings, "screening_rows", 200),
            (MinimizeSettings, "method", "L-BFGS-B"),
            (MinimizeSettings, "tol", 1e-6),
            (MinimizeSettings, "gtol", 1e-3),
            (MinimizeSettings, "max_iter", 100),
            (LeastSquaresSettings, "method", "trf"),
            (LeastSquaresSettings, "ftol", 1e-8),
            (LeastSquaresSettings, "xtol", 1e-8),
            (LeastSquaresSettings, "gtol", 1e-8),
            (LeastSquaresSettings, "max_nfev", 100),
            (LeastSquaresSettings, "loss", "linear"),
            (LeastSquaresSettings, "f_scale", 1.0),
            (BEDSettings, "num_points_sampled", 64),
            (BEDSettings, "num_consts_sampled", 32),
            (BEDSettings, "bed_gt", None),
            (HoldoutSettings, "enabled", True),
            (HoldoutSettings, "metric", None),
            (HoldoutSettings, "scope", ("top", "pareto")),
            (RefitSettings, "enabled", True),
            (RefitSettings, "scope", ("top", "pareto")),
            (RefitSettings, "steps", None),
        ],
        ids=lambda v: v if isinstance(v, str) else None,
    )
    def test_sections_have_documented_defaults(self, cls, field, default):
        """Each field defaults to the value its docstring states. (clause)"""
        assert getattr(cls(), field) == default

    def test_default_simplify_rules_are_default_rules(self):
        """simplify_rules defaults to the built-in DefaultRules. (clause)"""
        rules = EvaluatorSettings().simplify_rules
        assert type(rules) is DefaultRules
        assert rules.to_dict() == DefaultRules().to_dict()

    @pytest.mark.parametrize(
        "cls, name",
        [
            (EvaluatorSettings, "evaluator"),
            (EstimationSettings, "estimation"),
            (MinimizeSettings, "minimize"),
            (LeastSquaresSettings, "least_squares"),
            (RMSESettings, "rmse"),
            (BEDSettings, "bed"),
            (HoldoutSettings, "holdout"),
            (LevenbergMarquardtSettings, "levenberg_marquardt"),
            (RefitSettings, "refit"),
        ],
        ids=[
            "evaluator",
            "estimation",
            "minimize",
            "least_squares",
            "rmse",
            "bed",
            "holdout",
            "levenberg_marquardt",
            "refit",
        ],
    )
    def test_builtin_section_names(self, cls, name):
        """Each built-in section's name is its key in Settings. (clause)"""
        assert cls.name == name

    @pytest.mark.parametrize("cls", [HoldoutSettings, RefitSettings])
    @pytest.mark.parametrize("scope", [["best"], ["pareto", "all"]], ids=["one", "two"])
    def test_scope_accepts_a_list(self, cls, scope):
        """A list of scopes is kept in the given order. (clause)"""
        assert list(cls(scope=scope).scope) == scope

    @pytest.mark.parametrize(
        "cls, field, value",
        [
            (EvaluatorSettings, "max_constants", 0),
            (EvaluatorSettings, "max_constants", -1),
            (EvaluatorSettings, "max_expr_length", 0),
            (EvaluatorSettings, "max_expr_length", -5),
            (EvaluatorSettings, "max_consecutive_skips", 1),
            (EvaluatorSettings, "max_consecutive_skips", -1),
            (EvaluatorSettings, "simplify_max_iterations", 0),
            (EvaluatorSettings, "simplify_max_nodes", 0),
            (EvaluatorSettings, "simplify_max_time", 1e-9),
            (EvaluatorSettings, "simplify_max_time", 5),
            (EvaluatorSettings, "ranking_seed", 0),
            (EvaluatorSettings, "fold_constants", "default"),
            (EvaluatorSettings, "fold_constants", "keep"),
            (EvaluatorSettings, "backend", "codegen"),
            (EvaluatorSettings, "backend", "stack_py"),
            (EstimationSettings, "num_starts", 1),
            (MinimizeSettings, "max_iter", 0),
            (LeastSquaresSettings, "method", "dogbox"),
            (LeastSquaresSettings, "loss", "soft_l1"),
            (LeastSquaresSettings, "loss", "huber"),
            (LeastSquaresSettings, "loss", "cauchy"),
            (LeastSquaresSettings, "loss", "arctan"),
            (LeastSquaresSettings, "max_nfev", 1),
            (LeastSquaresSettings, "f_scale", 2),
            (BEDSettings, "num_points_sampled", 1),
            (BEDSettings, "num_points_sampled", -1),
            (BEDSettings, "num_consts_sampled", 1),
            (RefitSettings, "scope", "best"),
            (RefitSettings, "scope", "top"),
            (RefitSettings, "scope", "pareto"),
            (RefitSettings, "scope", "all"),
            (RefitSettings, "enabled", False),
        ],
        ids=[
            "max_constants_0",
            "max_constants_neg",
            "max_expr_length_0",
            "max_expr_length_neg",
            "skips_1",
            "skips_neg",
            "max_iterations_0",
            "max_nodes_0",
            "max_time_tiny",
            "max_time_int",
            "ranking_seed_0",
            "fold_default",
            "fold_keep",
            "backend_codegen",
            "backend_stack_py",
            "num_starts_1",
            "max_iter_0",
            "lsq_method_dogbox",
            "lsq_loss_soft_l1",
            "lsq_loss_huber",
            "lsq_loss_cauchy",
            "lsq_loss_arctan",
            "lsq_max_nfev_1",
            "lsq_f_scale_int",
            "points_1",
            "points_minus_1",
            "consts_1",
            "refit_scope_best",
            "refit_scope_top",
            "refit_scope_pareto",
            "refit_scope_all",
            "refit_disabled",
        ],
    )
    def test_sections_accept_domain_boundaries(self, cls, field, value):
        """Smallest, no-limit and literal values are accepted as given. (boundary)"""
        assert getattr(cls(**{field: value}), field) == value

    @pytest.mark.parametrize(
        "obj, attr, exc",
        [
            (MinimizeSettings(), "max_iter", dataclasses.FrozenInstanceError),
            (Settings(), "minimize", AttributeError),
            (Settings(), "new_attribute", AttributeError),
        ],
        ids=["section_field", "settings_section", "settings_new_attr"],
    )
    def test_settings_and_sections_are_immutable(self, obj, attr, exc):
        """Sections and Settings cannot be assigned to. (implied)"""
        with pytest.raises(exc):
            setattr(obj, attr, MinimizeSettings(max_iter=5))

    @pytest.mark.parametrize("obj", [MinimizeSettings(), Settings()], ids=["section", "settings"])
    def test_settings_and_sections_are_unhashable(self, obj):
        """Equality by saved form makes both unhashable. (implied)"""
        with pytest.raises(TypeError):
            hash(obj)

    @pytest.mark.parametrize(
        "cls, field",
        [
            (EvaluatorSettings, "simplify_max_iterations"),
            (EvaluatorSettings, "simplify_max_nodes"),
            (EvaluatorSettings, "max_consecutive_skips"),
            (EvaluatorSettings, "max_constants"),
            (EvaluatorSettings, "max_expr_length"),
            (EvaluatorSettings, "ranking_seed"),
            (EstimationSettings, "num_starts"),
            (MinimizeSettings, "max_iter"),
            (LeastSquaresSettings, "max_nfev"),
            (BEDSettings, "num_points_sampled"),
            (BEDSettings, "num_consts_sampled"),
        ],
        ids=lambda v: v if isinstance(v, str) else None,
    )
    def test_numpy_ints_are_stored_as_int(self, cls, field):
        """A numpy int is accepted and stored as a Python int. (detail)"""
        value = getattr(cls(**{field: np.int64(5)}), field)
        assert type(value) is int
        assert value == 5


# --------------------------------------------------------------------------- #
# SettingsSection
# --------------------------------------------------------------------------- #
class TestSettingsSection:
    @pytest.mark.parametrize(
        "cls, kwargs, expected",
        [
            (MinimizeSettings, {}, {}),
            (MinimizeSettings, {"max_iter": 200, "tol": 1e-6}, {"max_iter": 200}),
            (EvaluatorSettings, {"simplify_rules": DefaultRules()}, {}),
            (RefitSettings, {"scope": ["top", "pareto"]}, {}),
        ],
        ids=["defaults", "one_changed", "equal_saved_form", "refit_default_scope_as_list"],
    )
    def test_changed_lists_fields_differing_from_defaults(self, cls, kwargs, expected):
        """changed() holds only fields whose saved form differs. (clause)"""
        assert cls(**kwargs).changed() == expected

    def test_to_dict_saves_codec_field_through_its_to_dict(self):
        """A codec field is saved as its value's to_dict(). (clause)"""
        rules = DefaultRules(exclude=["inverses"])
        assert EvaluatorSettings(simplify_rules=rules).to_dict() == {"simplify_rules": rules.to_dict()}

    @pytest.mark.parametrize(
        "cls, kwargs",
        [
            (EvaluatorSettings, {}),
            (EstimationSettings, {}),
            (MinimizeSettings, {}),
            (RMSESettings, {}),
            (BEDSettings, {}),
            (
                EvaluatorSettings,
                {"simplify_rules": DefaultRules(exclude=["inverses"]), "max_constants": -1, "fold_constants": "keep"},
            ),
            (MinimizeSettings, {"method": "Powell", "tol": 1e-8, "max_iter": 7}),
            (BEDSettings, {"num_consts_sampled": 2, "bed_gt": _GT}),
            (_MySection, {"alpha": 0.3}),
        ],
        ids=[
            "evaluator_default",
            "estimation_default",
            "minimize_default",
            "rmse_default",
            "bed_default",
            "evaluator_changed",
            "minimize_changed",
            "bed_gt",
            "custom",
        ],
    )
    def test_from_dict_round_trips_each_section(self, cls, kwargs):
        """from_dict(to_dict()) rebuilds an equal section. (clause)"""
        section = cls(**kwargs)
        assert cls.from_dict(section.to_dict()) == section

    @pytest.mark.parametrize(
        "data, exc, match",
        [
            ({"nope": 1}, TypeError, "nope"),
            ({"max_iter": "x"}, TypeError, "minimize.max_iter"),
            ({"max_iter": -1}, ValueError, "minimize.max_iter"),
        ],
        ids=["unknown_field", "wrong_type", "out_of_range"],
    )
    def test_section_from_dict_rejects_invalid(self, data, exc, match):
        """Unknown fields, wrong types and bad values raise. (clause)"""
        with pytest.raises(exc, match=match):
            MinimizeSettings.from_dict(data)

    @pytest.mark.parametrize(
        "make_left, make_right, expected",
        [
            (lambda: MinimizeSettings(max_iter=100), lambda: MinimizeSettings(), True),
            (lambda: MinimizeSettings(max_iter=200), lambda: MinimizeSettings(), False),
            (lambda: _BEDChild(), lambda: BEDSettings(), False),
            (
                lambda: BEDSettings(num_consts_sampled=2, bed_gt=_GT),
                lambda: BEDSettings(num_consts_sampled=2, bed_gt=_GT.copy()),
                True,
            ),
            (
                lambda: BEDSettings(num_consts_sampled=2, bed_gt=_GT),
                lambda: BEDSettings(num_consts_sampled=2, bed_gt=_GT + 1),
                False,
            ),
            (lambda: MinimizeSettings(max_iter=200), lambda: {"max_iter": 200}, False),
            (
                lambda: RefitSettings(steps=[{"settings": Settings()}]),
                lambda: RefitSettings(steps=[{"settings": Settings(), "expressions": None}]),
                True,
            ),
            (
                lambda: RefitSettings(steps=[{"settings": Settings(), "expressions": 5}]),
                lambda: RefitSettings(steps=[{"settings": Settings(), "expressions": 6}]),
                False,
            ),
            (
                lambda: RefitSettings(steps=[{"settings": Settings(my_ranking=_MySection(alpha=0.3))}]),
                lambda: RefitSettings(steps=[{"settings": Settings(my_ranking=_MySection(alpha=0.4))}]),
                False,
            ),
        ],
        ids=[
            "default_given",
            "value_differs",
            "other_class",
            "equal_arrays",
            "different_arrays",
            "not_a_section",
            "refit_expressions_default_given",
            "refit_expressions_differ",
            "refit_step_custom_section_differs",
        ],
    )
    def test_section_equality(self, make_left, make_right, expected):
        """Equal iff same class and same to_dict(). (clause)"""
        assert (make_left() == make_right()) is expected


# --------------------------------------------------------------------------- #
# EvaluatorSettings / EstimationSettings / MinimizeSettings
# --------------------------------------------------------------------------- #
class TestEvaluatorSettings:
    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"simplify_expr": "yes"}, TypeError, "evaluator.simplify_expr"),
            ({"simplify_expr": np.bool_(True)}, TypeError, "evaluator.simplify_expr"),
            ({"simplify_rules": "x"}, TypeError, "evaluator.simplify_rules"),
            ({"simplify_max_iterations": 1.5}, TypeError, "evaluator.simplify_max_iterations"),
            ({"max_constants": 2.0}, TypeError, "evaluator.max_constants"),
            ({"max_constants": True}, TypeError, "evaluator.max_constants"),
            ({"ranking_seed": 1.0}, TypeError, "evaluator.ranking_seed"),
            ({"fold_constants": "fold"}, ValueError, "evaluator.fold_constants"),
            ({"backend": "c"}, ValueError, "evaluator.backend"),
            ({"simplify_max_iterations": -1}, ValueError, "evaluator.simplify_max_iterations"),
            ({"simplify_max_nodes": -1}, ValueError, "evaluator.simplify_max_nodes"),
            ({"simplify_max_time": 0}, ValueError, "evaluator.simplify_max_time"),
            ({"simplify_max_time": -1}, ValueError, "evaluator.simplify_max_time"),
            ({"simplify_max_time": float("inf")}, ValueError, "evaluator.simplify_max_time"),
            ({"max_consecutive_skips": 0}, ValueError, "evaluator.max_consecutive_skips"),
            ({"max_consecutive_skips": 1.5}, TypeError, "evaluator.max_consecutive_skips"),
            ({"max_expr_length": "10"}, TypeError, "evaluator.max_expr_length"),
            ({"ranking_seed": -1}, ValueError, "evaluator.ranking_seed"),
            ({"simplify_expr": 1}, TypeError, "evaluator.simplify_expr"),
            ({"canonicalise_constants": "yes"}, TypeError, "evaluator.canonicalise_constants"),
            ({"simplify_fold_aware": None}, TypeError, "evaluator.simplify_fold_aware"),
            ({"simplify_max_time": "5"}, TypeError, "evaluator.simplify_max_time"),
            ({"simplify_max_time": True}, TypeError, "evaluator.simplify_max_time"),
            ({"simplify_max_nodes": "10"}, TypeError, "evaluator.simplify_max_nodes"),
        ],
        ids=[
            "expr_str",
            "expr_np_bool",
            "rules_str",
            "iterations_float",
            "constants_float",
            "constants_bool",
            "seed_float",
            "fold_unknown",
            "backend_unknown",
            "iterations_neg",
            "nodes_neg",
            "time_0",
            "time_neg",
            "time_inf",
            "skips_0",
            "skips_float",
            "length_str",
            "seed_neg",
            "expr_int",
            "canonicalise_str",
            "fold_aware_none",
            "time_str",
            "time_bool",
            "nodes_str",
        ],
    )
    def test_evaluator_rejects_invalid(self, kwargs, exc, match):
        """Wrong types raise TypeError, bad values ValueError. (clause)"""
        with pytest.raises(exc, match=match):
            EvaluatorSettings(**kwargs)

    @pytest.mark.parametrize(
        "kwargs, match",
        [({"backend": 1}, "evaluator.backend"), ({"fold_constants": None}, "evaluator.fold_constants")],
        ids=["backend_int", "fold_none"],
    )
    def test_rejects_non_str_choice(self, kwargs, match):
        """A non-str backend or fold_constants raises TypeError. (clause)"""
        with pytest.raises(TypeError, match=match):
            EvaluatorSettings(**kwargs)


class TestEstimationSettings:
    @pytest.mark.parametrize(
        "estimator",
        ["levenberg_marquardt", "thorough", "minimize", "least_squares", "no_such_pkg.Est"],
        ids=["levenberg_marquardt", "thorough", "minimize", "least_squares", "unimportable_path"],
    )
    def test_estimator_accepts_aliases_and_import_paths(self, estimator):
        """Aliases and import paths are kept; paths not imported yet. (clause)"""
        assert EstimationSettings(estimator_class=estimator).estimator_class == estimator

    @pytest.mark.parametrize(
        "value, exc",
        [(0, ValueError), (-1, ValueError), (1.5, TypeError), ("2", TypeError), (True, TypeError)],
        ids=["zero", "negative", "float", "str", "bool"],
    )
    def test_rejects_invalid_num_starts(self, value, exc):
        """num_starts must be an int of at least 1. (clause)"""
        with pytest.raises(exc, match="estimation.num_starts"):
            EstimationSettings(num_starts=value)

    @pytest.mark.parametrize(
        "value, exc",
        [(3, TypeError), (None, TypeError), ("", ValueError)],
        ids=["int", "none", "empty"],
    )
    def test_rejects_invalid_estimator(self, value, exc):
        """A non-str estimator raises TypeError, an empty one ValueError. (clause)"""
        with pytest.raises(exc, match="estimation.estimator_class"):
            EstimationSettings(estimator_class=value)

    @pytest.mark.parametrize("value", ["lsq", "least_square"], ids=["lsq", "least_square"])
    def test_rejects_unknown_estimator_name(self, value):
        """A name that is no alias and has no dot raises ValueError. (clause)"""
        with pytest.raises(ValueError, match="estimation.estimator_class"):
            EstimationSettings(estimator_class=value)

    @pytest.mark.parametrize("value", ["Minimize", "LEAST_SQUARES"], ids=["capitalised", "upper"])
    def test_estimator_alias_is_case_sensitive(self, value):
        """A case variant of an alias raises ValueError. (detail)"""
        # Maintainer decision: aliases match exactly, no lower-casing.
        with pytest.raises(ValueError, match="estimation.estimator_class"):
            EstimationSettings(estimator_class=value)


class TestMinimizeSettings:
    @pytest.mark.parametrize(
        "given, stored",
        [
            ("nelder-mead", "Nelder-Mead"),
            ("POWELL", "Powell"),
            ("l-bfgs-b", "L-BFGS-B"),
            ("tnc", "TNC"),
            ("cobyla", "COBYLA"),
            ("cobyqa", "COBYQA"),
            ("slsqp", "SLSQP"),
            ("TRUST-CONSTR", "trust-constr"),
        ],
        ids=lambda v: v,
    )
    def test_method_is_stored_in_scipy_spelling(self, given, stored):
        """A method in any letter case is stored in SciPy's spelling. (clause)"""
        assert MinimizeSettings(method=given).method == stored

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"method": 1}, TypeError, "minimize.method"),
            ({"tol": "1e-6"}, TypeError, "minimize.tol"),
            ({"max_iter": 1.0}, TypeError, "minimize.max_iter"),
            ({"max_iter": True}, TypeError, "minimize.max_iter"),
            ({"method": "BFGS"}, ValueError, "minimize.method"),
            ({"method": "CG"}, ValueError, "minimize.method"),
            ({"method": "Newton-CG"}, ValueError, "minimize.method"),
            ({"method": "dogleg"}, ValueError, "minimize.method"),
            ({"method": "trust-ncg"}, ValueError, "minimize.method"),
            ({"method": "trust-exact"}, ValueError, "minimize.method"),
            ({"method": "trust-krylov"}, ValueError, "minimize.method"),
            ({"method": "foo"}, ValueError, "minimize.method"),
            ({"tol": 0}, ValueError, "minimize.tol"),
            ({"tol": -1e-6}, ValueError, "minimize.tol"),
            ({"tol": float("inf")}, ValueError, "minimize.tol"),
            ({"tol": float("nan")}, ValueError, "minimize.tol"),
            ({"gtol": 0}, ValueError, "minimize.gtol"),
            ({"gtol": float("nan")}, ValueError, "minimize.gtol"),
            ({"max_iter": -1}, ValueError, "minimize.max_iter"),
            ({"gtol": None}, TypeError, "minimize.gtol"),
            ({"tol": True}, TypeError, "minimize.tol"),
        ],
        ids=[
            "method_int",
            "tol_str",
            "max_iter_float",
            "max_iter_bool",
            "bfgs",
            "cg",
            "newton_cg",
            "dogleg",
            "trust_ncg",
            "trust_exact",
            "trust_krylov",
            "unknown",
            "tol_0",
            "tol_neg",
            "tol_inf",
            "tol_nan",
            "gtol_0",
            "gtol_nan",
            "max_iter_neg",
            "gtol_none",
            "tol_bool",
        ],
    )
    def test_minimize_rejects_invalid(self, kwargs, exc, match):
        """Wrong types raise TypeError, bad values ValueError. (clause)"""
        with pytest.raises(exc, match=match):
            MinimizeSettings(**kwargs)

    def test_float_fields_compare_by_value(self):
        """tol=1 equals tol=1.0; a float32 tol survives JSON. (detail)"""
        assert MinimizeSettings(tol=1) == MinimizeSettings(tol=1.0)
        settings = Settings(minimize=MinimizeSettings(tol=np.float32(1e-3)))
        assert Settings.from_dict(json.loads(json.dumps(settings.to_dict()))) == settings


class TestLeastSquaresSettings:
    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"method": "lm"}, ValueError, "least_squares.method"),
            ({"loss": "l2"}, ValueError, "least_squares.loss"),
            ({"ftol": 0}, ValueError, "least_squares.ftol"),
            ({"xtol": -1e-3}, ValueError, "least_squares.xtol"),
            ({"gtol": float("inf")}, ValueError, "least_squares.gtol"),
            ({"f_scale": 0}, ValueError, "least_squares.f_scale"),
            ({"max_nfev": 0}, ValueError, "least_squares.max_nfev"),
            ({"method": 1}, TypeError, "least_squares.method"),
            ({"loss": None}, TypeError, "least_squares.loss"),
            ({"ftol": "1e-8"}, TypeError, "least_squares.ftol"),
            ({"f_scale": True}, TypeError, "least_squares.f_scale"),
            ({"max_nfev": 1.5}, TypeError, "least_squares.max_nfev"),
            # detail (maintainer decision): method and loss match exactly, no letter-case folding
            ({"method": "TRF"}, ValueError, "least_squares.method"),
            ({"loss": "Huber"}, ValueError, "least_squares.loss"),
            # detail (maintainer decision): max_nfev=None (SciPy's own default) is rejected
            ({"max_nfev": None}, TypeError, "least_squares.max_nfev"),
        ],
        ids=[
            "method_lm",
            "loss_unknown",
            "ftol_0",
            "xtol_neg",
            "gtol_inf",
            "f_scale_0",
            "max_nfev_0",
            "method_int",
            "loss_none",
            "ftol_str",
            "f_scale_bool",
            "max_nfev_float",
            "method_upper",
            "loss_capitalised",
            "max_nfev_none",
        ],
    )
    def test_least_squares_rejects_invalid(self, kwargs, exc, match):
        """Wrong types raise TypeError, bad values ValueError. (clause)"""
        with pytest.raises(exc, match=match):
            LeastSquaresSettings(**kwargs)


class TestLevenbergMarquardtSettings:
    def test_levenberg_marquardt_section_is_stored_and_saved(self):
        """The section takes a dict, the smallest values included, and survives saving. (clause)"""
        fields = {"ftol": 0.1, "xtol": 0.1, "max_steps": 1, "screening_points": 1, "screening_rows": -1}
        settings = Settings(levenberg_marquardt=fields)
        assert settings.levenberg_marquardt == LevenbergMarquardtSettings(**fields)
        assert settings.to_dict()["sections"] == {"levenberg_marquardt": fields}
        assert Settings.from_dict(settings.to_dict()) == settings

    @pytest.mark.parametrize(
        "field, value, exc",
        [
            ("ftol", 0, ValueError),
            ("ftol", -1e-3, ValueError),
            ("xtol", float("inf"), ValueError),
            ("xtol", float("nan"), ValueError),
            ("max_steps", 0, ValueError),
            ("screening_points", 0, ValueError),
            ("screening_rows", 0, ValueError),
            ("ftol", "1e-3", TypeError),
            ("ftol", True, TypeError),
            ("max_steps", 1.5, TypeError),
            ("screening_points", None, TypeError),
            ("screening_rows", True, TypeError),
        ],
        ids=[
            "ftol-0",
            "ftol-negative",
            "xtol-inf",
            "xtol-nan",
            "max_steps-0",
            "screening_points-0",
            "screening_rows-0",
            "ftol-str",
            "ftol-bool",
            "max_steps-float",
            "screening_points-none",
            "screening_rows-bool",
        ],
    )
    def test_levenberg_marquardt_rejects_invalid(self, field, value, exc):
        """Wrong types raise TypeError, bad values ValueError. (clause)"""
        with pytest.raises(exc, match=f"levenberg_marquardt.{field}"):
            LevenbergMarquardtSettings(**{field: value})


# --------------------------------------------------------------------------- #
# BEDSettings
# --------------------------------------------------------------------------- #
class TestBEDSettings:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({"bed_gt": np.ones((5, 32))}, np.ones((5, 32))),
            ({"num_consts_sampled": 1, "bed_gt": np.ones((5, 1))}, np.ones((5, 1))),
            ({"num_consts_sampled": 2, "bed_gt": [[1.0, 2.0], [3.0, 4.0]]}, np.array([[1.0, 2.0], [3.0, 4.0]])),
            ({"num_consts_sampled": 2, "bed_gt": np.array([[1, 2]])}, np.array([[1, 2]])),
        ],
        ids=["default_consts", "one_const", "nested_list", "int_array"],
    )
    def test_bed_gt_with_matching_columns_is_kept(self, kwargs, expected):
        """A 2-D bed_gt with num_consts_sampled columns is kept. (clause)"""
        np.testing.assert_array_equal(BEDSettings(**kwargs).bed_gt, expected)

    def test_bed_gt_is_a_read_only_copy(self):
        """bed_gt is copied and cannot be written to. (detail)"""
        given = _GT.copy()
        section = BEDSettings(num_consts_sampled=2, bed_gt=given)
        given[0, 0] = 99.0
        np.testing.assert_array_equal(section.bed_gt, _GT)
        with pytest.raises(ValueError):
            section.bed_gt[0, 0] = 99.0

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"num_points_sampled": 1.5}, TypeError, "bed.num_points_sampled"),
            ({"num_points_sampled": True}, TypeError, "bed.num_points_sampled"),
            ({"num_consts_sampled": "32"}, TypeError, "bed.num_consts_sampled"),
            ({"num_points_sampled": 0}, ValueError, "bed.num_points_sampled"),
            ({"num_consts_sampled": 0}, ValueError, "bed.num_consts_sampled"),
            ({"num_consts_sampled": -1}, ValueError, "bed.num_consts_sampled"),
            ({"bed_gt": np.ones(32)}, ValueError, "bed.bed_gt"),
            ({"bed_gt": np.ones((5, 32, 1))}, ValueError, "bed.bed_gt"),
            ({"bed_gt": np.ones((5, 3))}, ValueError, "bed.bed_gt"),
        ],
        ids=[
            "points_float",
            "points_bool",
            "consts_str",
            "points_0",
            "consts_0",
            "consts_neg",
            "gt_1d",
            "gt_3d",
            "gt_wrong_columns",
        ],
    )
    def test_bed_rejects_invalid(self, kwargs, exc, match):
        """Wrong types raise TypeError, bad values ValueError. (clause)"""
        with pytest.raises(exc, match=match):
            BEDSettings(**kwargs)

    def test_any_negative_num_points_sampled_is_accepted(self):
        """Any negative num_points_sampled means every row of X. (clause)"""
        assert BEDSettings(num_points_sampled=-5).num_points_sampled == -5

    @pytest.mark.parametrize(
        "bed_gt",
        [np.full((5, 32), "a"), np.full((5, 32), None, dtype=object)],
        ids=["strings", "objects"],
    )
    def test_rejects_non_numeric_bed_gt(self, bed_gt):
        """A non-numeric bed_gt raises TypeError (maintainer decision). (detail)"""
        with pytest.raises(TypeError, match="bed.bed_gt"):
            BEDSettings(bed_gt=bed_gt)


class TestHoldoutSettings:
    @pytest.mark.parametrize(
        "field, value",
        [
            ("metric", "rmse"),
            ("metric", "r2"),
            ("metric", "nrmse"),
            ("metric", "mae"),
            ("metric", "mse"),
            ("metric", None),
            ("scope", "best"),
            ("scope", "top"),
            ("scope", "pareto"),
            ("scope", "all"),
            ("enabled", False),
        ],
        ids=lambda v: str(v),
    )
    def test_accepts_every_listed_value(self, field, value):
        """Each documented metric, scope and enabled value is kept. (boundary)"""
        assert getattr(HoldoutSettings(**{field: value}), field) == value

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"enabled": 1}, TypeError, "holdout.enabled"),
            ({"enabled": "yes"}, TypeError, "holdout.enabled"),
            ({"metric": 3}, TypeError, "holdout.metric"),
            ({"scope": None}, TypeError, "holdout.scope"),
            ({"metric": "unknown"}, ValueError, "holdout.metric"),
            ({"metric": "bed"}, ValueError, "holdout.metric"),
            ({"scope": "every"}, ValueError, "holdout.scope"),
            ({"scope": ["pareto", "every"]}, ValueError, "holdout.scope"),
        ],
        ids=[
            "enabled-int",
            "enabled-str",
            "metric-int",
            "scope-none",
            "metric-unknown",
            "metric-bed",
            "scope-every",
            "scope-every-in-list",
        ],
    )
    def test_invalid_values_raise(self, kwargs, exc, match):
        """Wrong types raise TypeError, unknown values ValueError. (clause)"""
        with pytest.raises(exc, match=match):
            HoldoutSettings(**kwargs)


class TestRefitSettings:
    def test_steps_keep_order_and_entries(self):
        """Steps keep their order; expressions defaults to None. (clause)"""
        first = Settings(estimation={"estimator_class": "thorough", "num_starts": 5})
        second = Settings(estimation={"num_starts": 3})
        steps = RefitSettings(steps=[{"expressions": 50, "settings": first}, {"settings": second}]).steps
        assert len(steps) == 2
        assert steps[0]["settings"] == first
        assert steps[0]["expressions"] == 50
        assert steps[1]["settings"] == second
        assert steps[1].get("expressions") is None

    def test_default_steps_are_all_with_20_starts_then_10_best(self):
        """None: all with 20 thorough starts, then 10 with its own count. (clause)"""
        # Private helper: through the public API the default steps only show in a slow run.
        steps = RefitSettings()._steps()
        assert len(steps) == 2
        assert steps[0].get("expressions") is None
        assert steps[0]["settings"].estimation == EstimationSettings(estimator_class="thorough", num_starts=20)
        assert steps[1]["expressions"] == 10
        assert steps[1]["settings"].estimation == EstimationSettings(estimator_class="thorough")

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"enabled": 1}, TypeError, r"refit\.enabled"),
            ({"scope": None}, TypeError, r"refit\.scope"),
            ({"scope": ["top", 3]}, TypeError, r"refit\.scope"),
            ({"steps": {"settings": Settings()}}, TypeError, r"refit\.steps"),
            ({"steps": [5]}, TypeError, r"refit\.steps"),
            ({"steps": [{"settings": {"estimation": {}}}]}, TypeError, r"refit\.steps.*settings"),
            ({"steps": [{"settings": Settings(), "expressions": True}]}, TypeError, r"refit\.steps.*expressions"),
            ({"steps": [{"settings": Settings(), "expressions": 2.5}]}, TypeError, r"refit\.steps.*expressions"),
            ({"steps": [{"settings": Settings(), "nope": 1}]}, TypeError, r"refit\.steps.*nope"),
            ({"scope": "every"}, ValueError, r"refit\.scope"),
            ({"scope": ["top", "every"]}, ValueError, r"refit\.scope"),
            ({"scope": []}, ValueError, r"refit\.scope"),
            ({"steps": []}, ValueError, r"refit\.steps"),
            ({"steps": [{"expressions": 5}]}, ValueError, r"refit\.steps.*settings"),
            ({"steps": [{"settings": Settings(), "expressions": 0}]}, ValueError, r"refit\.steps.*expressions"),
            ({"steps": [{"settings": Settings(), "expressions": -1}]}, ValueError, r"refit\.steps.*expressions"),
        ],
        ids=[
            "enabled_int",
            "scope_none",
            "scope_list_with_int",
            "steps_dict",
            "step_int",
            "settings_dict",
            "expressions_bool",
            "expressions_float",
            "unknown_key",
            "scope_unknown",
            "scope_unknown_in_list",
            "scope_empty",
            "steps_empty",
            "settings_missing",
            "expressions_0",
            "expressions_neg",
        ],
    )
    def test_refit_rejects_invalid(self, kwargs, exc, match):
        """Wrong types raise TypeError, bad values ValueError. (clause)"""
        with pytest.raises(exc, match=match):
            RefitSettings(**kwargs)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
class TestSettingsConstruction:
    @pytest.mark.parametrize(
        "kwargs, section, expected",
        [
            ({"minimize": {"max_iter": 200}}, "minimize", MinimizeSettings(max_iter=200)),
            ({"bed": BEDSettings(num_consts_sampled=4)}, "bed", BEDSettings(num_consts_sampled=4)),
            ({"evaluator": None}, "evaluator", EvaluatorSettings()),
            ({}, "estimation", EstimationSettings()),
            ({"rmse": RMSESettings()}, "rmse", RMSESettings()),
            ({"holdout": {"metric": "r2"}}, "holdout", HoldoutSettings(metric="r2")),
            ({"least_squares": {"loss": "huber"}}, "least_squares", LeastSquaresSettings(loss="huber")),
            ({}, "least_squares", LeastSquaresSettings()),
            ({"refit": {"enabled": False}}, "refit", RefitSettings(enabled=False)),
        ],
        ids=[
            "dict_over_defaults",
            "instance_kept",
            "none_is_default",
            "absent_is_default",
            "rmse_given",
            "holdout_dict",
            "least_squares_dict",
            "least_squares_absent",
            "refit_dict",
        ],
    )
    def test_section_properties_return_given_or_default(self, kwargs, section, expected):
        """A section is the given instance, a dict over defaults or defaults. (clause)"""
        assert getattr(Settings(**kwargs), section) == expected

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"foo": _MySection()}, ValueError, "foo"),
            ({"evaluator": MinimizeSettings()}, ValueError, "evaluator"),
            ({"bed": _BEDChild()}, ValueError, "bed"),
            ({"my_ranking": {"alpha": 1}}, ValueError, "my_ranking"),
            ({"minimize": {"max_iter": -1}}, ValueError, "minimize.max_iter"),
            ({"evaluator": 5}, TypeError, "evaluator"),
            ({"minimize": {"nope": 1}}, TypeError, "nope"),
            ({"minimize": {"max_iter": "x"}}, TypeError, "minimize.max_iter"),
            ({"my_ranking": _MySection(alpha=object())}, TypeError, "my_ranking|alpha"),
        ],
        ids=[
            "key_not_name",
            "other_class",
            "subclass",
            "dict_for_custom",
            "out_of_range",
            "not_a_section",
            "unknown_field",
            "wrong_type",
            "unsaveable",
        ],
    )
    def test_constructor_rejects_invalid(self, kwargs, exc, match):
        """Invalid sections raise ValueError or TypeError naming them. (clause)"""
        with pytest.raises(exc, match=match):
            Settings(**kwargs)

    def test_sections_are_keyword_only(self):
        """A section given by position raises. (clause)"""
        with pytest.raises(TypeError, match="positional"):
            Settings(EvaluatorSettings())


class TestSettingsGet:
    @pytest.mark.parametrize(
        "settings_kwargs, cls, expected",
        [
            ({"minimize": {"max_iter": 200}}, MinimizeSettings, MinimizeSettings(max_iter=200)),
            ({"my_ranking": _MySection(alpha=0.3)}, _MySection, _MySection(alpha=0.3)),
            ({}, _MySection, _MySection()),
            ({"my_ranking": None}, _MySection, _MySection()),
        ],
        ids=["builtin_stored", "custom_stored", "custom_absent", "custom_none"],
    )
    def test_get_returns_stored_section_or_defaults(self, settings_kwargs, cls, expected):
        """get returns the stored section or cls(). (clause)"""
        assert Settings(**settings_kwargs).get(cls) == expected

    def test_get_rejects_section_of_another_class(self):
        """A section of another class under cls.name raises TypeError. (clause)"""
        with pytest.raises(TypeError, match="my_ranking"):
            Settings(my_ranking=_MySection(alpha=0.3)).get(_OtherSection)


class TestSettingsReplace:
    @pytest.mark.parametrize(
        "start_kwargs, replace_kwargs, expected",
        [
            (
                {"minimize": {"max_iter": 200}},
                {"minimize": {"tol": 1e-8}},
                MinimizeSettings(max_iter=200, tol=1e-8),
            ),
            ({"minimize": {"max_iter": 200}}, {"minimize": MinimizeSettings()}, MinimizeSettings()),
            (
                {"minimize": {"max_iter": 200}},
                {"bed": {"num_consts_sampled": 4}},
                MinimizeSettings(max_iter=200),
            ),
            ({"my_ranking": _MySection(alpha=0.3)}, {"my_ranking": {"alpha": 0.7}}, _MySection(alpha=0.7)),
            ({}, {"my_ranking": _MySection(alpha=0.3)}, _MySection(alpha=0.3)),
        ],
        ids=[
            "dict_updates",
            "instance_replaces",
            "others_kept",
            "dict_updates_custom",
            "custom_added",
        ],
    )
    def test_replace_updates_or_replaces_sections(self, start_kwargs, replace_kwargs, expected):
        """An instance replaces or adds, a dict updates, others are kept. (clause)"""
        replaced = Settings(**start_kwargs).replace(**replace_kwargs)
        assert replaced.get(type(expected)) == expected

    def test_replace_leaves_self_unchanged(self):
        """replace does not change the settings it is called on. (clause)"""
        settings = Settings(minimize={"max_iter": 200}, my_ranking=_MySection(alpha=0.3))
        before = settings.to_dict()
        settings.replace(minimize={"tol": 1e-8}, my_ranking=_MySection(alpha=0.9))
        assert settings.to_dict() == before

    @pytest.mark.parametrize(
        "kwargs, exc, match",
        [
            ({"minimize": None}, TypeError, "minimize"),
            ({"minimize": {"nope": 1}}, TypeError, "nope"),
            ({"minimize": {"max_iter": -1}}, ValueError, "minimize.max_iter"),
            ({"my_ranking": {"alpha": 1}}, ValueError, "my_ranking"),
            ({"evaluator": MinimizeSettings()}, ValueError, "evaluator"),
        ],
        ids=["none", "unknown_field", "out_of_range", "dict_for_absent_custom", "other_class"],
    )
    def test_replace_rejects_invalid(self, kwargs, exc, match):
        """Invalid replacements raise as the constructor does. (clause)"""
        with pytest.raises(exc, match=match):
            Settings().replace(**kwargs)


class TestSettingsSaving:
    @pytest.mark.parametrize(
        "kwargs, sections",
        [
            ({}, {}),
            ({"minimize": {"max_iter": 200}}, {"minimize": {"max_iter": 200}}),
            ({"my_ranking": _MySection(alpha=0.3)}, {"my_ranking": {"alpha": 0.3, "section_class": _MY_PATH}}),
            ({"my_ranking": _MySection()}, {}),
            ({"minimize": {"max_iter": 100}, "bed": {"num_consts_sampled": 4}}, {"bed": {"num_consts_sampled": 4}}),
        ],
        ids=["default", "builtin_changed", "custom_changed", "custom_default", "unchanged_before_changed"],
    )
    def test_to_dict_saves_only_changed_fields(self, kwargs, sections):
        """to_dict holds the format version and only the changed fields. (clause)"""
        assert Settings(**kwargs).to_dict() == {"format_version": 1, "sections": sections}

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"minimize": {"max_iter": 200, "method": "Powell"}, "estimation": {"num_starts": 3}},
            {"evaluator": {"simplify_rules": DefaultRules(exclude=["inverses"]), "simplify_expr": True}},
            {"bed": {"num_consts_sampled": 2, "bed_gt": _GT}},
            {"my_ranking": _MySection(alpha=0.3)},
            {"least_squares": {"ftol": 1e-6}, "estimation": {"estimator_class": "least_squares"}},
            {
                "refit": {
                    "steps": [
                        {"expressions": 50, "settings": Settings(estimation={"num_starts": 5})},
                        {"settings": Settings(my_ranking=_MySection(alpha=0.3))},
                    ]
                }
            },
            {"refit": {"steps": [{"expressions": np.int64(5), "settings": Settings()}]}},
        ],
        ids=[
            "default",
            "several_sections",
            "rules",
            "bed_gt",
            "custom",
            "least_squares",
            "refit_two_steps",
            "refit_numpy_expressions",
        ],
    )
    def test_from_dict_round_trips_through_json(self, kwargs):
        """from_dict rebuilds equal settings from JSON, input unchanged. (clause)"""
        settings = Settings(**kwargs)
        data = json.loads(json.dumps(settings.to_dict()))
        snapshot = copy.deepcopy(data)
        assert Settings.from_dict(data) == settings
        assert data == snapshot

    @pytest.mark.parametrize("clone", [copy.copy, copy.deepcopy, _pickled], ids=["copy", "deepcopy", "pickle"])
    def test_copy_and_pickle_preserve_settings(self, clone):
        """Copies and pickles of settings are equal to the original. (implied)"""
        settings = Settings(
            my_ranking=_MySection(alpha=0.3),
            bed={"num_consts_sampled": 2, "bed_gt": _GT},
            refit={"steps": [{"settings": Settings(my_ranking=_MySection(alpha=0.4))}]},
        )
        assert clone(settings) == settings

    def test_from_dict_without_sections_gives_defaults(self):
        """Saved settings without a sections key load as defaults. (detail)"""
        loaded = Settings.from_dict({"format_version": 1})
        assert loaded == Settings()
        assert loaded.to_dict()["sections"] == {}

    def test_from_dict_binds_bundle_section_classes(self, installed_section_bundle):
        """A _bundle key resolves custom sections to the bundle. (clause)"""
        data = {
            "_bundle": installed_section_bundle,
            "_version": "1.0.0",
            "format_version": 1,
            "sections": {"bundled": {"section_class": "bundled_section.BundledSection", "alpha": 0.3}},
        }
        section = Settings.from_dict(data).to_dict()["sections"]["bundled"]
        assert section["section_class"].startswith("srtk_bundles.")
        assert section["section_class"].endswith("bundled_section.BundledSection")
        assert section["alpha"] == 0.3

    @pytest.mark.parametrize(
        "data, exc, match",
        [
            ({"format_version": 2, "sections": {}}, ValueError, "format_version"),
            ({"format_version": 1, "sections": {"unknown": {"alpha": 1}}}, ValueError, "unknown"),
            ({"format_version": 1, "sections": {"minimize": {"max_iter": -1}}}, ValueError, "minimize.max_iter"),
            (
                {"format_version": 1, "sections": {"x": {"section_class": "no_such_mod.X"}}},
                ImportError,
                "no_such_mod",
            ),
            (
                {"format_version": 1, "sections": {"x": {"section_class": "builtins.dict"}}},
                TypeError,
                "builtins.dict",
            ),
            (
                {
                    "format_version": 1,
                    "sections": {"x": {"section_class": "SRToolkit.utils.settings.SettingsSection"}},
                },
                TypeError,
                "SettingsSection",
            ),
            ({"format_version": 1, "sections": [["minimize", {}]]}, TypeError, "sections"),
            ({"format_version": 1, "sections": {"minimize": 5}}, TypeError, "Section 'minimize' must be a dict"),
        ],
        ids=[
            "bad_version",
            "unknown_section",
            "out_of_range",
            "class_not_importable",
            "class_not_section",
            "class_is_base",
            "sections_not_dict",
            "section_not_dict",
        ],
    )
    def test_settings_from_dict_rejects_invalid(self, data, exc, match):
        """Malformed saved settings raise a clear error. (clause)"""
        with pytest.raises(exc, match=match):
            Settings.from_dict(data)


class TestSettingsRepr:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, "Settings()"),
            (
                {"estimation": {"num_starts": 3}, "minimize": {"tol": 1e-3}},
                "Settings(estimation={'num_starts': 3}, minimize={'tol': 0.001})",
            ),
        ],
        ids=["defaults", "two_changed"],
    )
    def test_repr_shows_only_changed_sections(self, kwargs, expected):
        """repr lists only the changed fields of changed sections. (detail)"""
        assert repr(Settings(**kwargs)) == expected


class TestSettingsEquality:
    @pytest.mark.parametrize(
        "make_left, make_right, expected",
        [
            (lambda: Settings(), lambda: Settings(minimize={"max_iter": 100}), True),
            (lambda: Settings(), lambda: Settings(my_ranking=_MySection()), True),
            (lambda: Settings(minimize={"max_iter": 200}), lambda: Settings(), False),
            (lambda: Settings(), lambda: Settings().to_dict(), False),
        ],
        ids=["default_given", "custom_at_default", "value_differs", "not_settings"],
    )
    def test_settings_equality(self, make_left, make_right, expected):
        """Settings are equal iff their to_dict forms are. (clause)"""
        assert (make_left() == make_right()) is expected


@pytest.fixture
def installed_section_bundle(tmp_path, monkeypatch):
    """Install a bundle holding ``bundled_section.BundledSection`` into an isolated store."""
    monkeypatch.setattr(_store, "bundles_root", lambda: tmp_path / "store" / "srtk_bundles")
    monkeypatch.setattr(sys, "path", [str(tmp_path / "store"), *sys.path])
    src = tmp_path / "src" / "bundled_section.py"
    src.parent.mkdir()
    src.write_text(
        "from dataclasses import dataclass\n"
        "from SRToolkit.utils.settings import SettingsSection\n\n"
        "@dataclass(frozen=True, eq=False)\n"
        "class BundledSection(SettingsSection):\n"
        "    name = 'bundled'\n"
        "    alpha: float = 0.5\n"
    )
    out = tmp_path / "bundled-1.0.0.srtk"
    pack(files=[str(src)], out_path=out, name="settings_bundle", version="1.0.0")
    install(out, yes=True)
    return "settings_bundle"
