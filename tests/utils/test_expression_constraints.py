"""Spec tests for SRToolkit.utils.expression_constraints.

Expected values are derived from the docstrings (messages, amounts, saved forms), never from the
implementation. Grammar-counterpart property tests drive a derivation with Hypothesis-drawn
choices, so they use no global RNG.
"""

import copy
import itertools
import json
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from strategies import infix_expressions

from SRToolkit.dataset.background_knowledge import BackgroundKnowledge, VariableInfo
from SRToolkit.utils import units as u
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_constraints import (
    ConsistentUnits,
    ExpressionConstraint,
    MaxConstants,
    MaxSymbolCount,
    MaxTreeDepth,
    MaxTreeSize,
    NoNesting,
    OutputBounds,
    RequiredVariables,
    allowed_symbols,
)
from SRToolkit.utils.expression_tree import ExpressionParseError, tokens_to_tree
from SRToolkit.utils.partial_expression import PartialExpression
from SRToolkit.utils.serialization import to_json_safe
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import CheckResult, ModelResult
from SRToolkit.utils.units import Unit, UnitRule

INF = float("inf")
NAN = float("nan")
PASS = CheckResult()
_EC = "SRToolkit.utils.expression_constraints"


def lib(n):
    return SymbolLibrary.default_symbols(n)


def fail(message, amount):
    return CheckResult(passed=False, message=message, amount=amount)


def set_up(constraint, library):
    constraint.setup(library)
    return constraint


def assert_result(result, expected):
    """Equal field by field, and a failed built-in check reports its amount as a float."""
    assert result == expected
    assert type(result.amount) is float


def lib_with_renamed_const():
    return SymbolLibrary.default_symbols(1, const_symbol="K")


def lib_vars_y_then_x():
    library = SymbolLibrary()
    library.add_symbol("y", "var", 5, "X[:, 0]")
    library.add_symbol("x", "var", 5, "X[:, 1]")
    library.add_symbol("C", "const", 5, "C[{}]")
    return library


# ── User-defined constraints (module level, so from_dict can import them by path) ────────────


class _Forbid(ExpressionConstraint):
    """The ForbidSymbol example of the module docs; needs no library for token lists."""

    def __init__(self, symbol):
        self.symbol = symbol

    def pre_check(self, expr):
        tokens = expr if isinstance(expr, list) else expr.to_list(self.symbol_library)
        n = tokens.count(self.symbol)
        if n == 0:
            return CheckResult()
        return CheckResult(passed=False, message=f"uses {self.symbol!r}", amount=n)

    def to_dict(self):
        return {**super().to_dict(), "symbol": self.symbol}

    @classmethod
    def from_dict(cls, d):
        return cls(d["symbol"])


class _NoOverride(ExpressionConstraint):
    """Implements pre_check only; does not override post_check or from_dict."""

    def pre_check(self, expr):
        return CheckResult()


def _model(expr, parameters=None):
    return ModelResult(expr=list(expr), error=0.1, parameters=parameters)


def tok(text):
    """Split a space-separated infix expression into tokens."""
    return text.split()


P3 = [[-1.0], [0.0], [2.0]]
MS = u.m / u.s


def lib_with_c():
    library = lib(2)
    library.add_symbol("c", "lit", 1000, "299792458.0")
    return library


def lib_with_unruled_op():
    library = lib(2)
    library.add_symbol("%", "op", 200, "np.mod({}, {})")
    return library


def _units(target, named=None):
    return ConsistentUnits({"X_0": u.m, "X_1": u.s}, target, named)


BUILTINS = [
    pytest.param(lambda: MaxConstants(1), "pre_check", id="MaxConstants"),
    pytest.param(lambda: MaxTreeDepth(3), "pre_check", id="MaxTreeDepth"),
    pytest.param(lambda: MaxTreeSize(3), "pre_check", id="MaxTreeSize"),
    pytest.param(lambda: RequiredVariables(), "pre_check", id="RequiredVariables"),
    pytest.param(lambda: MaxSymbolCount("sin", 1), "pre_check", id="MaxSymbolCount"),
    pytest.param(lambda: NoNesting("sin"), "pre_check", id="NoNesting"),
    pytest.param(lambda: OutputBounds(P3, lower=0.0), "post_check", id="OutputBounds"),
    pytest.param(lambda: ConsistentUnits({"X_0": u.m}, u.m), "pre_check", id="ConsistentUnits"),
]


class TestExpressionConstraint:
    @pytest.mark.parametrize("with_setup", [False, True], ids=["no-setup", "setup"])
    @pytest.mark.parametrize(
        "make, method, arg, message",
        [
            (lambda: MaxConstants(1), "post_check", _model(["X_0"]), "MaxConstants implements no post_check"),
            (lambda: OutputBounds(P3, lower=0.0), "pre_check", ["X_0"], "OutputBounds implements no pre_check"),
            (lambda: _Forbid("sin"), "post_check", _model(["X_0"]), "_Forbid implements no post_check"),
        ],
        ids=["MaxConstants-post", "OutputBounds-pre", "custom-post"],
    )
    def test_unimplemented_check_reports_not_implemented(self, make, method, arg, message, with_setup):
        """An unimplemented check passes with implemented=False. (clause)"""
        constraint = make()
        if with_setup:
            constraint.setup(lib(1))
        assert getattr(constraint, method)(arg) == CheckResult(message=message, implemented=False)

    @pytest.mark.parametrize("make, method", BUILTINS)
    def test_builtin_checks_raise_before_setup(self, make, method):
        """A built-in's implemented check raises RuntimeError before setup. (clause)"""
        constraint = make()
        arg = _model(["X_0"]) if method == "post_check" else ["X_0"]
        with pytest.raises(RuntimeError, match=type(constraint).__name__):
            getattr(constraint, method)(arg)

    def test_setup_stores_and_replaces_library(self):
        """symbol_library is None before setup; a second setup replaces it. (detail)"""
        constraint = _Forbid("sin")
        first, second = lib(1), lib(2)
        assert constraint.symbol_library is None
        constraint.setup(first)
        assert constraint.symbol_library is first
        constraint.setup(second)
        assert constraint.symbol_library is second

    @pytest.mark.parametrize(
        "make, failing, passing",
        [
            (lambda: MaxConstants(1), "C * X_0 + C", "C * X_0"),
            (lambda: MaxTreeDepth(2), "sin ( X_0 + C )", "X_0 + C"),
            (lambda: MaxTreeSize(3), "sin ( X_0 + C )", "X_0 + C"),
            (lambda: RequiredVariables(), "X_0", "X_0 + X_1"),
            (lambda: MaxSymbolCount("X_0", 1), "X_0 * X_0", "X_0"),
            (lambda: NoNesting("sin"), "sin ( sin ( X_0 ) )", "sin ( X_0 )"),
            (lambda: _units(u.m), "X_0 + X_1", "X_0"),
        ],
        ids=[
            "MaxConstants",
            "MaxTreeDepth",
            "MaxTreeSize",
            "RequiredVariables",
            "MaxSymbolCount",
            "NoNesting",
            "ConsistentUnits",
        ],
    )
    def test_token_list_and_expression_give_same_result(self, make, failing, passing):
        """pre_check agrees for a token list and an Expression. (clause)"""
        library = lib(2)
        constraint = set_up(make(), library)
        bad, good = constraint.pre_check(tok(failing)), constraint.pre_check(tok(passing))
        assert not bad.passed
        assert good == PASS
        assert constraint.pre_check(Expression(tok(failing), library)) == bad
        assert constraint.pre_check(Expression(tok(passing), library)) == good

    @pytest.mark.parametrize("make, method", BUILTINS)
    def test_checks_do_not_modify_input(self, make, method):
        """Checks leave the token list, the tree and the model unchanged. (implied)"""
        library = lib(1)
        constraint = set_up(make(), library)
        tokens = tok("sin ( X_0 + C ) * X_0")
        expr = Expression(list(tokens), library)
        model = _model(["C", "*", "X_0"], parameters=np.array([2.0]))
        model_before = copy.deepcopy(model)
        getattr(constraint, method)(model if method == "post_check" else tokens)
        getattr(constraint, method)(model if method == "post_check" else expr)
        assert tokens == tok("sin ( X_0 + C ) * X_0")
        assert expr.tree.to_list(library) == tok("sin ( X_0 + C ) * X_0")
        assert model == model_before
        np.testing.assert_array_equal(model.parameters, [2.0])

    @pytest.mark.parametrize(
        "constraint, make_lib, expr, check",
        [
            (MaxTreeDepth(1), lib_with_renamed_const, "K + X_0", fail("depth 2, limit 1", 1.0)),
            (NoNesting("sin"), lib_with_renamed_const, "sin ( sin ( K ) )", fail("'sin' nested inside 'sin'", 1.0)),
            (RequiredVariables(), lib_vars_y_then_x, "y", fail("missing x", 1.0)),
            (
                MaxSymbolCount(["K", "X_0"], 2),
                lib_with_renamed_const,
                "K * X_0 + X_0",
                fail("'K', 'X_0' occur 3 times together, limit 2", 1.0),
            ),
            (
                OutputBounds([[1.0, 2.0]], upper=0.0),
                lib_vars_y_then_x,
                "x",
                fail("output outside [-inf, 0.0] at 1 of 1 point", 2.0),
            ),
        ],
        ids=["MaxTreeDepth", "NoNesting", "RequiredVariables", "MaxSymbolCount", "OutputBounds"],
    )
    def test_checks_read_tokens_with_the_set_up_library(self, constraint, make_lib, expr, check):
        """Checks parse with the set-up library, not the default one. (implied)"""
        constraint = set_up(constraint, make_lib())
        if isinstance(constraint, OutputBounds):
            assert_result(constraint.post_check(_model(tok(expr))), check)
        else:
            assert_result(constraint.pre_check(tok(expr)), check)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: MaxTreeDepth(3),
            lambda: MaxTreeSize(3),
            lambda: NoNesting("sin"),
            lambda: ConsistentUnits({"X_0": u.m}, u.m),
        ],
        ids=["MaxTreeDepth", "MaxTreeSize", "NoNesting", "ConsistentUnits"],
    )
    def test_tree_constraints_raise_parse_error_on_malformed_expression(self, make):
        """Tree-reading checks raise ExpressionParseError if malformed. (clause)"""
        with pytest.raises(ExpressionParseError):
            set_up(make(), lib(1)).pre_check(["X_0", "+"])

    @pytest.mark.parametrize(
        "constraint, text, record",
        [
            (MaxConstants(4), "at most 4 free constants", {"kind": "max_constants", "limit": 4}),
            (MaxTreeDepth(4), "expression tree at most 4 levels deep", {"kind": "max_tree_depth", "limit": 4}),
            (MaxTreeSize(4), "at most 4 nodes in the expression tree", {"kind": "max_tree_size", "limit": 4}),
            (
                RequiredVariables(["X_0", "X_2"]),
                "uses each of X_0, X_2",
                {"kind": "required_variables", "variables": ["X_0", "X_2"]},
            ),
            (RequiredVariables(), "uses every variable", {"kind": "required_variables", "variables": None}),
            (
                RequiredVariables(max_size=7),
                "uses every variable and has at most 7 nodes in the expression tree",
                {"kind": "required_variables", "variables": None, "max_size": 7},
            ),
            (
                MaxSymbolCount("sin", 2),
                "sin at most 2 times",
                {"kind": "max_symbol_count", "symbols": ["sin"], "limit": 2},
            ),
            (
                MaxSymbolCount(["sin", "cos"], 2),
                "cos and sin together at most 2 times",
                {"kind": "max_symbol_count", "symbols": ["cos", "sin"], "limit": 2},
            ),
            (
                NoNesting(["sin", "cos"]),
                "no cos or sin inside another cos or sin",
                {"kind": "no_nesting", "symbols": ["cos", "sin"]},
            ),
            (
                OutputBounds(P3, lower=0.0),
                "output >= 0.0 at 3 given points",
                {"kind": "output_bounds", "lower": 0.0, "upper": None, "num_points": 3},
            ),
            (
                OutputBounds(P3, upper=1.0),
                "output <= 1.0 at 3 given points",
                {"kind": "output_bounds", "lower": None, "upper": 1.0, "num_points": 3},
            ),
            (
                OutputBounds(P3, lower=0.0, upper=1.0),
                "output within [0.0, 1.0] at 3 given points",
                {"kind": "output_bounds", "lower": 0.0, "upper": 1.0, "num_points": 3},
            ),
            (
                _units(MS),
                "dimensionally consistent, with unit m s^-1",
                {
                    "kind": "consistent_units",
                    "variable_units": {"X_0": u.m.to_dict(), "X_1": u.s.to_dict()},
                    "target_unit": MS.to_dict(),
                    "named_constant_units": {},
                },
            ),
        ],
        ids=[
            "MaxConstants",
            "MaxTreeDepth",
            "MaxTreeSize",
            "RequiredVariables-listed",
            "RequiredVariables-all",
            "RequiredVariables-max-size",
            "MaxSymbolCount-single",
            "MaxSymbolCount-group",
            "NoNesting",
            "OutputBounds-lower",
            "OutputBounds-upper",
            "OutputBounds-both",
            "ConsistentUnits",
        ],
    )
    def test_builtin_describe_and_summary(self, constraint, text, record):
        """Built-ins give the documented phrase and kind + to_dict record. (clause)"""
        assert constraint.describe() == text
        assert constraint.summary() == record

    def test_default_describe_and_summary_from_to_dict(self):
        """The base describe/summary render the to_dict entries. (detail)"""
        constraint = _Forbid("sin")
        assert constraint.describe() == "_Forbid(symbol='sin')"
        assert ExpressionConstraint.describe(MaxSymbolCount("sin", 2)) == "MaxSymbolCount(symbols=['sin'], limit=2)"
        assert constraint.summary() == {"kind": "_forbid", "symbol": "sin"}

    @pytest.mark.parametrize(
        "phrase, expected",
        [
            (lambda: MaxConstants(1).describe(), "at most 1 free constant"),
            (lambda: MaxTreeDepth(1).describe(), "expression tree at most 1 level deep"),
            (lambda: MaxTreeSize(1).describe(), "at most 1 node in the expression tree"),
            (lambda: MaxSymbolCount("sin", 1).describe(), "sin at most 1 time"),
            (lambda: MaxSymbolCount(["sin", "cos"], 1).describe(), "cos and sin together at most 1 time"),
            (lambda: set_up(MaxConstants(0), lib(1)).pre_check(["C"]).message, "1 constant, limit 0"),
            (lambda: set_up(MaxTreeSize(0), lib(1)).pre_check(["X_0"]).message, "1 node, limit 0"),
            (
                lambda: set_up(MaxSymbolCount("X_0", 0), lib(1)).pre_check(["X_0"]).message,
                "'X_0' occurs 1 time, limit 0",
            ),
            (
                lambda: set_up(MaxSymbolCount(["sin", "cos"], 0), lib(1)).pre_check(tok("sin ( X_0 )")).message,
                "'cos', 'sin' occur 1 time together, limit 0",
            ),
            (
                lambda: (
                    set_up(OutputBounds(P3, lower=-5.0), lib(1))
                    .post_check(_model(tok("C * X_0"), np.array([1.0, 2.0])))
                    .message
                ),
                "2 fitted parameters, expression has 1 constant",
            ),
            (
                lambda: (
                    set_up(OutputBounds(P3, lower=-5.0), lib(1)).post_check(_model(["X_0"], np.array([1.0]))).message
                ),
                "1 fitted parameter, expression has 0 constants",
            ),
            (lambda: OutputBounds([[1.0]], lower=0.0).describe(), "output >= 0.0 at 1 given point"),
            (
                lambda: set_up(OutputBounds([[-1.0]], lower=0.0), lib(1)).post_check(_model(["X_0"], None)).message,
                "output outside [0.0, inf] at 1 of 1 point",
            ),
        ],
        ids=[
            "MaxConstants-describe",
            "MaxTreeDepth-describe",
            "MaxTreeSize-describe",
            "MaxSymbolCount-describe",
            "MaxSymbolCount-group-describe",
            "MaxConstants-message",
            "MaxTreeSize-message",
            "MaxSymbolCount-message",
            "MaxSymbolCount-group-message",
            "OutputBounds-one-constant",
            "OutputBounds-one-parameter",
            "OutputBounds-describe-one-point",
            "OutputBounds-message-one-point",
        ],
    )
    def test_singular_wording_for_one(self, phrase, expected):
        """Phrases and messages use the singular for 1. (regression)"""
        assert phrase() == expected


class TestSerialisation:
    @pytest.mark.parametrize(
        "constraint, expected",
        [
            (MaxConstants(4), {"constraint_class": f"{_EC}.MaxConstants", "limit": 4}),
            (MaxTreeDepth(4), {"constraint_class": f"{_EC}.MaxTreeDepth", "limit": 4}),
            (MaxTreeSize(4), {"constraint_class": f"{_EC}.MaxTreeSize", "limit": 4}),
            (
                RequiredVariables(["X_1", "X_0"]),
                {"constraint_class": f"{_EC}.RequiredVariables", "variables": ["X_1", "X_0"]},
            ),
            (RequiredVariables(), {"constraint_class": f"{_EC}.RequiredVariables", "variables": None}),
            (
                RequiredVariables(max_size=7),
                {"constraint_class": f"{_EC}.RequiredVariables", "variables": None, "max_size": 7},
            ),
            (
                MaxSymbolCount(["sin", "cos"], 2),
                {"constraint_class": f"{_EC}.MaxSymbolCount", "symbols": ["cos", "sin"], "limit": 2},
            ),
            (NoNesting(["sin", "cos"]), {"constraint_class": f"{_EC}.NoNesting", "symbols": ["cos", "sin"]}),
            (
                OutputBounds(P3, lower=0.0, upper=1.0),
                {
                    "constraint_class": f"{_EC}.OutputBounds",
                    "points": to_json_safe(np.array(P3)),
                    "lower": 0.0,
                    "upper": 1.0,
                },
            ),
            (
                _units(MS, {"c": MS}),
                {
                    "constraint_class": f"{_EC}.ConsistentUnits",
                    "variable_units": {"X_0": u.m.to_dict(), "X_1": u.s.to_dict()},
                    "target_unit": MS.to_dict(),
                    "named_constant_units": {"c": MS.to_dict()},
                },
            ),
        ],
        ids=[
            "MaxConstants",
            "MaxTreeDepth",
            "MaxTreeSize",
            "RequiredVariables-listed",
            "RequiredVariables-all",
            "RequiredVariables-max-size",
            "MaxSymbolCount",
            "NoNesting",
            "OutputBounds",
            "ConsistentUnits",
        ],
    )
    def test_to_dict_exact_form(self, constraint, expected):
        """to_dict gives the class path and the documented arguments. (clause)"""
        assert constraint.to_dict() == expected

    @pytest.mark.parametrize(
        "make",
        [
            lambda: MaxConstants(4),
            lambda: MaxTreeDepth(4),
            lambda: MaxTreeSize(4),
            lambda: RequiredVariables(["X_1"]),
            lambda: RequiredVariables(max_size=7),
            lambda: MaxSymbolCount(["sin", "cos"], 2),
            lambda: NoNesting(["sin", "cos"]),
            lambda: OutputBounds([[0.0, 1.0], [2.0, 3.0]], lower=0.0),
            lambda: OutputBounds(
                np.array([[1, 2], [3, 4]], dtype=np.float32), lower=[0.0, 1.0], upper=np.array([2.0, 3.0])
            ),
            lambda: _units(MS, {"c": MS}),
        ],
        ids=[
            "MaxConstants",
            "MaxTreeDepth",
            "MaxTreeSize",
            "RequiredVariables",
            "RequiredVariables-max-size",
            "MaxSymbolCount",
            "NoNesting",
            "OutputBounds-scalar",
            "OutputBounds-arrays",
            "ConsistentUnits",
        ],
    )
    def test_json_round_trip_via_base_from_dict(self, make):
        """Base from_dict rebuilds the class from JSON, not set up. (clause)"""
        original = set_up(make(), lib_with_c())
        rebuilt = ExpressionConstraint.from_dict(json.loads(json.dumps(original.to_dict())))
        assert type(rebuilt) is type(original)
        assert rebuilt.to_dict() == original.to_dict()
        assert rebuilt.symbol_library is None

    def test_custom_constraint_round_trips_without_setup(self):
        """A user-defined constraint loads by its path and works. (clause)"""
        rebuilt = ExpressionConstraint.from_dict(json.loads(json.dumps(_Forbid("sin").to_dict())))
        assert type(rebuilt) is _Forbid
        assert rebuilt.pre_check(tok("sin ( X_0 )")) == fail("uses 'sin'", 1)

    @pytest.mark.parametrize(
        "d, error, match",
        [
            ({"constraint_class": "no_such_module.Thing"}, ImportError, "no_such_module"),
            ({"constraint_class": f"{_EC}.Nope"}, ImportError, "Nope"),
            ({"constraint_class": "SRToolkit.utils.grammar.constraints.MaxNodes"}, TypeError, "MaxNodes"),
            ({"constraint_class": f"{_EC}.ExpressionConstraint"}, TypeError, "ExpressionConstraint"),
            (_NoOverride().to_dict(), NotImplementedError, "_NoOverride"),
            ({"limit": 3}, KeyError, "constraint_class"),
        ],
        ids=["not-importable", "unknown-class", "grammar-constraint", "base-class", "no-from_dict", "no-class-key"],
    )
    def test_base_from_dict_error_contract(self, d, error, match):
        """Base from_dict raises the documented errors, naming the cause. (clause)"""
        with pytest.raises(error, match=match):
            ExpressionConstraint.from_dict(d)

    @pytest.mark.parametrize(
        "cls, d, error, match",
        [
            (MaxConstants, {}, KeyError, "limit"),
            (MaxTreeDepth, {}, KeyError, "limit"),
            (MaxTreeSize, {}, KeyError, "limit"),
            (RequiredVariables, {}, KeyError, "variables"),
            (MaxSymbolCount, {"limit": 1}, KeyError, "symbols"),
            (MaxSymbolCount, {"symbols": ["sin"]}, KeyError, "limit"),
            (NoNesting, {}, KeyError, "symbols"),
            (OutputBounds, {"lower": 0.0, "upper": None}, KeyError, "points"),
            (ConsistentUnits, {"variable_units": {}, "named_constant_units": {}}, KeyError, "target_unit"),
            (MaxConstants, {"limit": -1}, ValueError, "limit"),
            (MaxSymbolCount, {"symbols": [], "limit": 1}, ValueError, "empty"),
            (NoNesting, {"symbols": []}, ValueError, "empty"),
            (OutputBounds, {"points": [1.0, 2.0], "lower": 0.0, "upper": None}, ValueError, "points"),
            (
                ConsistentUnits,
                {"variable_units": {"X_0": {"m": "abc"}}, "target_unit": {}, "named_constant_units": {}},
                ValueError,
                "abc",
            ),
        ],
        ids=[
            "MaxConstants-missing",
            "MaxTreeDepth-missing",
            "MaxTreeSize-missing",
            "RequiredVariables-missing",
            "MaxSymbolCount-missing-symbols",
            "MaxSymbolCount-missing-limit",
            "NoNesting-missing",
            "OutputBounds-missing",
            "ConsistentUnits-missing",
            "MaxConstants-bad-limit",
            "MaxSymbolCount-empty",
            "NoNesting-empty",
            "OutputBounds-1d-points",
            "ConsistentUnits-bad-unit",
        ],
    )
    def test_subclass_from_dict_error_contract(self, cls, d, error, match):
        """Subclass from_dict raises KeyError / ValueError as documented. (clause)"""
        with pytest.raises(error, match=match):
            cls.from_dict(d)

    @pytest.mark.parametrize(
        "make",
        [lambda: MaxConstants(3), lambda: MaxSymbolCount(["sin"], 2), lambda: OutputBounds(P3, lower=0.0)],
        ids=["limit", "group", "OutputBounds"],
    )
    def test_from_dict_ignores_extra_keys(self, make):
        """Every from_dict ignores keys it does not use. (detail)"""
        original = make()
        assert ExpressionConstraint.from_dict(original.to_dict() | {"extra": 1}).to_dict() == original.to_dict()

    def test_saved_max_tokens_loads_as_max_tree_size(self):
        """A MaxTokens saved by version 2.0 becomes a MaxTreeSize, with a warning. (detail)"""
        with pytest.warns(UserWarning, match="brackets"):
            loaded = ExpressionConstraint.from_dict({"constraint_class": f"{_EC}.MaxTokens", "limit": 4})
        assert loaded.to_dict() == MaxTreeSize(4).to_dict()


LIMIT_MAKERS = [
    pytest.param(MaxConstants, "limit", id="MaxConstants"),
    pytest.param(MaxTreeDepth, "limit", id="MaxTreeDepth"),
    pytest.param(MaxTreeSize, "limit", id="MaxTreeSize"),
    pytest.param(lambda limit: MaxSymbolCount("X_0", limit), "limit", id="MaxSymbolCount"),
    pytest.param(lambda limit: RequiredVariables(max_size=limit), "max_size", id="RequiredVariables"),
]


class TestLimits:
    @settings(max_examples=60)
    @given(tokens=infix_expressions())
    @pytest.mark.parametrize(
        "make, measure",
        [
            (MaxTreeSize, lambda t: len([s for s in t if s not in ("(", ")")])),
            (MaxTreeDepth, lambda t: tokens_to_tree(t, lib(2)).height()),
        ],
        ids=["MaxTreeSize-nodes", "MaxTreeDepth-height"],
    )
    def test_amounts_match_reference_measures(self, make, measure, tokens):
        """With limit 0 the amount is the documented measure. (implied)"""
        # infix_expressions brackets every subtree, so the non-bracket tokens are the tree nodes.
        assert set_up(make(0), lib(2)).pre_check(tokens).amount == float(measure(tokens))

    @pytest.mark.parametrize(
        "make, argument, limit",
        [
            pytest.param(*maker.values, limit, id=f"{maker.id}-{name}")
            for maker in LIMIT_MAKERS
            for name, limit in {"negative": -1, "float": 2.0, "str": "3", "None": None, "bool": True}.items()
            if (maker.id, name) != ("RequiredVariables", "None")  # max_size=None means no limit
        ],
    )
    def test_limit_constructors_reject_invalid_limits(self, make, argument, limit):
        """A limit that is not a non-negative int raises ValueError, naming the argument. (clause)"""
        name = type(make(1)).__name__
        with pytest.raises(ValueError, match=rf"(?s)(?=.*{name})(?=.*{argument})(?=.*non-negative int)"):
            make(limit)

    @pytest.mark.parametrize("make, argument", LIMIT_MAKERS)
    def test_limit_constructors_accept_numpy_int(self, make, argument):
        """A numpy integer limit is accepted and stored as int. (detail)"""
        stored = getattr(make(np.int64(3)), argument)
        assert (stored, type(stored)) == (3, int)


class TestMaxConstants:
    @pytest.mark.parametrize(
        "make_lib, limit, expr, expected",
        [
            (lambda: lib(2), 1, "C * X_0 + C", fail("2 constants, limit 1", 1.0)),
            (lambda: lib(2), 2, "C_1 * X_0 + C_1 * X_1 + C", PASS),
            (lambda: lib(2), 1, "C_1 * X_0 + C_1 * X_1 + C", fail("2 constants, limit 1", 1.0)),
            (lambda: lib(2), 0, "pi * X_0 + 2", PASS),
            (lambda: lib(2), 0, "C + C + C", fail("3 constants, limit 0", 3.0)),
            (lib_with_renamed_const, 1, "K_1 * X_0 + K_1 + K", fail("2 constants, limit 1", 1.0)),
        ],
        ids=["bare-each", "labelled-at-limit", "labelled-once", "named-and-number", "zero-forbids", "const-symbol-K"],
    )
    def test_max_constants_pre_check(self, make_lib, limit, expr, expected):
        """Bare constants count each, labelled ones once, of the library. (clause)"""
        assert_result(set_up(MaxConstants(limit), make_lib()).pre_check(tok(expr)), expected)


class TestMaxTreeDepth:
    @pytest.mark.parametrize(
        "limit, expr, expected",
        [
            (2, "sin ( X_0 + C )", fail("depth 3, limit 2", 1.0)),
            (1, "( ( X_0 ) )", PASS),
            (2, "X_0 + C", PASS),
            (0, "X_0", fail("depth 1, limit 0", 1.0)),
        ],
        ids=["too-deep", "brackets-add-nothing", "at-limit", "zero-rejects"],
    )
    def test_max_tree_depth_pre_check(self, limit, expr, expected):
        """Tree height (leaf = 1) is checked against the limit. (clause)"""
        assert_result(set_up(MaxTreeDepth(limit), lib(1)).pre_check(tok(expr)), expected)


class TestMaxTreeSize:
    @pytest.mark.parametrize(
        "limit, expr, expected",
        [
            (3, "sin ( X_0 + C )", fail("4 nodes, limit 3", 1.0)),
            (3, "( X_0 + C )", PASS),
            (0, "X_0 + C", fail("3 nodes, limit 0", 3.0)),
        ],
        ids=["too-many", "brackets-not-nodes", "zero-rejects"],
    )
    def test_max_tree_size_pre_check(self, limit, expr, expected):
        """Tree nodes, brackets excluded, are counted against the limit. (clause)"""
        assert_result(set_up(MaxTreeSize(limit), lib(1)).pre_check(tok(expr)), expected)


class TestRequiredVariables:
    @pytest.mark.parametrize(
        "variables, make_lib, expr, expected",
        [
            (None, lambda: lib(3), "X_0 + X_2", fail("missing X_1", 1.0)),
            (["X_0", "X_2"], lambda: lib(3), "X_0 + X_2", PASS),
            ("X_1", lambda: lib(2), "X_0", fail("missing X_1", 1.0)),
            (["X_2", "X_0"], lambda: lib(3), "X_1", fail("missing X_2, X_0", 2.0)),
            (None, lambda: lib(3), "C", fail("missing X_0, X_1, X_2", 3.0)),
            (None, lib_vars_y_then_x, "C", fail("missing y, x", 2.0)),
        ],
        ids=[
            "all-one-missing",
            "listed-present",
            "single-string",
            "order-of-variables",
            "order-of-library",
            "library-order-not-sorted",
        ],
    )
    def test_required_variables_pre_check(self, variables, make_lib, expr, expected):
        """Missing variables are listed and counted in the amount. (clause)"""
        assert_result(set_up(RequiredVariables(variables), make_lib()).pre_check(tok(expr)), expected)

    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("X_0 + X_1", PASS),
            ("X_0 + X_1 + C", fail("5 nodes, limit 4", 1.0)),
            ("C + C + C", fail("missing X_0, X_1", 2.0)),
        ],
        ids=["fits", "too-large", "missing-is-reported-first"],
    )
    def test_required_variables_max_size(self, expr, expected):
        """max_size limits the nodes; missing variables come first. (clause)"""
        assert_result(set_up(RequiredVariables(max_size=4), lib(2)).pre_check(tok(expr)), expected)

    @pytest.mark.parametrize(
        "variables, expected",
        [("X_0", ("X_0",)), (["X_1", "X_0", "X_1"], ("X_1", "X_0")), (None, None)],
        ids=["string-is-one", "duplicates-dropped", "None-all"],
    )
    def test_required_variables_normalises_variables(self, variables, expected):
        """variables is a tuple without duplicates, or None. (clause)"""
        assert RequiredVariables(variables).variables == expected

    @pytest.mark.parametrize(
        "variables, bad",
        [(["X_9"], "X_9"), (["sin"], "sin"), (["X_0", "Y"], "Y")],
        ids=["unknown", "function", "one-bad"],
    )
    def test_required_variables_setup_rejects_non_variables(self, variables, bad):
        """setup rejects non-variables, naming them and the variables. (clause)"""
        with pytest.raises(ValueError, match=rf"(?s)(?=.*{bad})(?=.*X_1)"):
            RequiredVariables(variables).setup(lib(2))

    def test_required_variables_rejects_empty(self):
        """An empty variables sequence raises ValueError. (regression)"""
        with pytest.raises(ValueError, match=r"(?s)(?=.*RequiredVariables)(?=.*empty)"):
            RequiredVariables([])


GROUP_MAKERS = [
    pytest.param(lambda s: MaxSymbolCount(s, 1), id="MaxSymbolCount"),
    pytest.param(NoNesting, id="NoNesting"),
]


class TestMaxSymbolCount:
    @pytest.mark.parametrize(
        "symbols, limit, expr, expected",
        [
            ("X_0", 1, "X_0 * X_0", fail("'X_0' occurs 2 times, limit 1", 1.0)),
            ("X_0", 2, "X_0 * X_0", PASS),
            (["sin", "cos"], 1, "sin ( X_0 ) + cos ( X_0 )", fail("'cos', 'sin' occur 2 times together, limit 1", 1.0)),
            ("C", 1, "C_1 * X_0 + C_1 * X_1 + C", fail("'C' occurs 2 times, limit 1", 1.0)),
            (["C_1", "C_2"], 1, "C_1 * C_1 + C_2", fail("'C_1', 'C_2' occur 2 times together, limit 1", 1.0)),
            ("(", 1, "( ( X_0 ) )", fail("'(' occurs 2 times, limit 1", 1.0)),
        ],
        ids=["single", "at-limit", "group-together", "free-constants", "labels", "brackets-as-given"],
    )
    def test_max_symbol_count_pre_check(self, symbols, limit, expr, expected):
        """Occurrences of the group are summed and checked. (clause)"""
        assert_result(set_up(MaxSymbolCount(symbols, limit), lib(2)).pre_check(tok(expr)), expected)

    @pytest.mark.parametrize(
        "symbols, expected",
        [("sin", frozenset({"sin"})), (["sin", "cos", "sin"], frozenset({"sin", "cos"}))],
        ids=["string-is-one", "group"],
    )
    @pytest.mark.parametrize("make", GROUP_MAKERS)
    def test_group_constraints_store_frozenset(self, make, symbols, expected):
        """symbols is stored as a frozenset; a string is one token. (clause)"""
        assert make(symbols).symbols == expected

    @pytest.mark.parametrize(
        "make, name",
        [(lambda: MaxSymbolCount([], 1), "MaxSymbolCount"), (lambda: NoNesting([]), "NoNesting")],
        ids=["MaxSymbolCount", "NoNesting"],
    )
    def test_group_constraints_reject_empty_group(self, make, name):
        """An empty group raises ValueError. (clause)"""
        with pytest.raises(ValueError, match=rf"(?s)(?=.*{name})(?=.*empty)"):
            make()

    @pytest.mark.parametrize("make", GROUP_MAKERS)
    def test_group_constraints_setup_rejects_unknown_tokens(self, make):
        """setup rejects tokens not in the library, naming them. (regression)"""
        with pytest.raises(ValueError, match=r"(?s)(?=.*sinn)(?=.*X_9)"):
            make(["sin", "sinn", "X_9"]).setup(lib(1))

    @pytest.mark.parametrize("make", GROUP_MAKERS)
    def test_group_constraints_setup_accepts_any_parsable_token(self, make):
        """setup accepts brackets, numbers and labelled constants. (clause)"""
        constraint = make(["(", ")", "2", "C_1", "sin"])
        constraint.setup(lib(1))
        assert constraint.symbol_library is not None

    def test_max_symbol_count_counts_listed_labelled_constant_once(self):
        """C_1 listed in the group counts once however often it occurs. (regression)"""
        assert set_up(MaxSymbolCount("C_1", 1), lib(1)).pre_check(tok("C_1 * X_0 + C_1")) == PASS

    def test_max_symbol_count_describe_lists_three_symbols(self):
        """Three or more symbols read 'cos, exp and sin'. (regression)"""
        assert MaxSymbolCount(["sin", "cos", "exp"], 2).describe() == "cos, exp and sin together at most 2 times"


class TestNoNesting:
    @pytest.mark.parametrize(
        "symbols, expr, expected",
        [
            (["sin", "cos"], "sin ( cos ( X_0 ) )", fail("'cos' nested inside 'sin'", 1.0)),
            (["sin", "cos"], "sin ( X_0 ) + cos ( X_0 )", PASS),
            ("sin", "sin ( sin ( sin ( X_0 ) ) )", fail("'sin' nested inside 'sin'", 2.0)),
            ("sin", "sin ( exp ( sin ( X_0 ) ) )", fail("'sin' nested inside 'sin'", 1.0)),
            (["sin", "cos", "tan"], "sin ( cos ( tan ( X_0 ) ) )", fail("'cos' nested inside 'sin'", 2.0)),
            (["sin", "C"], "sin ( C_1 )", fail("'C_1' nested inside 'sin'", 1.0)),
            ("sin", "sin ( C )", PASS),
            ("C", "sin ( C )", PASS),
            ("+", "X_0 + ( X_0 + X_0 )", fail("'+' nested inside '+'", 1.0)),
        ],
        ids=[
            "group",
            "siblings",
            "self-amount",
            "not-only-direct",
            "first-pair-pre-order",
            "labelled-const",
            "const-not-in-group",
            "const-alone-in-group",
            "right-operand",
        ],
    )
    def test_no_nesting_pre_check(self, symbols, expr, expected):
        """A group symbol below a group symbol fails; amount counts them. (clause)"""
        assert_result(set_up(NoNesting(symbols), lib(1)).pre_check(tok(expr)), expected)

    def test_no_nesting_matches_listed_labelled_constant(self):
        """C_1 listed in the group matches the token C_1. (regression)"""
        result = set_up(NoNesting(["sin", "C_1"]), lib(1)).pre_check(tok("sin ( C_1 )"))
        assert_result(result, fail("'C_1' nested inside 'sin'", 1.0))


class TestOutputBounds:
    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize(
        "points, kwargs, n, expr, parameters, expected",
        [
            (P3, {"lower": 0.0}, 1, "C * X_0", [2.0], fail("output outside [0.0, inf] at 1 of 3 points", 2.0)),
            (P3, {"upper": 4.0}, 1, "C * X_0", [2.0], PASS),
            (P3, {"lower": 0.0}, 1, "1 / X_0", None, fail("output outside [0.0, inf] at 2 of 3 points", INF)),
            (
                [[1.0, 10.0], [1.0, 0.0]],
                {"upper": 5.0},
                2,
                "X_1",
                None,
                fail("output outside [-inf, 5.0] at 1 of 2 points", 5.0),
            ),
            (P3, {"lower": -5.0}, 1, "C * X_0", None, fail("no fitted parameters", INF)),
            (
                P3,
                {"lower": -5.0},
                1,
                "C * X_0 + C",
                [1.0, 2.0, 3.0],
                fail("3 fitted parameters, expression has 2 constants", INF),
            ),
            (P3, {"lower": -5.0}, 1, "X_0", None, PASS),
            (P3, {"lower": -5.0}, 1, "X_0", [1.0, 2.0], fail("2 fitted parameters, expression has 0 constants", INF)),
            (P3, {"upper": [0.0, 0.0, 0.0]}, 1, "X_0", None, fail("output outside the bounds at 1 of 3 points", 2.0)),
        ],
        ids=[
            "outside-lower",
            "on-bound-inclusive",
            "non-finite-is-inf",
            "columns-in-X-order",
            "no-parameters",
            "wrong-number",
            "constant-free-no-parameters",
            "constant-free-wrong-number",
            "per-point-upper",
        ],
    )
    def test_output_bounds_post_check(self, points, kwargs, n, expr, parameters, expected):
        """Outputs outside [lower, upper] fail; amount is the largest gap. (clause)"""
        constraint = set_up(OutputBounds(points, **kwargs), lib(n))
        params = None if parameters is None else np.array(parameters)
        assert_result(constraint.post_check(_model(tok(expr), params)), expected)

    def test_output_bounds_per_point_bounds(self):
        """Per-point bounds apply pointwise; -inf there means no bound. (clause)"""
        constraint = set_up(OutputBounds([[-1.0], [-5.0], [1.0]], lower=np.array([0.0, -INF, 0.0])), lib(1))
        assert_result(constraint.post_check(_model(["X_0"])), fail("output outside the bounds at 1 of 3 points", 1.0))
        assert constraint.summary() == {"kind": "output_bounds", "lower": "per point", "upper": None, "num_points": 3}

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({"lower": [0.0, 0.0, 0.0]}, "output within per-point bounds at 3 given points"),
            ({"lower": [0.0, 0.0, 0.0], "upper": 1.0}, "output within per-point bounds at 3 given points"),
            ({"upper": [1.0, 1.0, 1.0]}, "output within per-point bounds at 3 given points"),
        ],
        ids=["lower-per-point", "lower-per-point-upper-scalar", "upper-per-point"],
    )
    def test_output_bounds_describe_per_point(self, kwargs, expected):
        """With a per-point bound, describe says 'per-point bounds'. (regression)"""
        assert OutputBounds(P3, **kwargs).describe() == expected

    @pytest.mark.parametrize(
        "points, kwargs, attr, expected",
        [
            (P3, {"lower": 0}, "lower", 0.0),
            (P3, {"lower": -INF, "upper": 1.0}, "lower", None),
            (P3, {"lower": 0.0, "upper": INF}, "upper", None),
            (P3, {"lower": [-INF, -INF, -INF], "upper": 1.0}, "lower", None),
            (P3, {"lower": [0, 1, 2]}, "lower", np.array([0.0, 1.0, 2.0])),
            (P3, {"lower": 1.0, "upper": 1.0}, "upper", 1.0),
            ([[1], [2]], {"lower": 0.0}, "points", np.array([[1.0], [2.0]])),
        ],
        ids=[
            "int-to-float",
            "minus-inf-None",
            "inf-None",
            "all-minus-inf-None",
            "array-float",
            "equal-bounds",
            "points-2d-float",
        ],
    )
    def test_output_bounds_constructor_normalises_bounds(self, points, kwargs, attr, expected):
        """Bounds and points are stored in their documented forms. (clause)"""
        value = getattr(OutputBounds(points, **kwargs), attr)
        assert type(value) is type(expected)
        assert np.asarray(value).dtype == np.asarray(expected).dtype
        np.testing.assert_array_equal(value, expected)

    @pytest.mark.parametrize(
        "points, kwargs, name",
        [
            ([1.0, 2.0], {"lower": 0.0}, "points"),
            (np.empty((0, 1)), {"lower": 0.0}, "points"),
            ([[NAN]], {"lower": 0.0}, "points"),
            ([[INF]], {"lower": 0.0}, "points"),
            (P3, {"lower": NAN}, "lower"),
            (P3, {"lower": [0.0, NAN, 0.0]}, "lower"),
            (P3, {"upper": NAN}, "upper"),
            (P3, {"lower": [0.0, 0.0]}, "lower"),
            (P3, {"lower": 2.0, "upper": 1.0}, "lower"),
            (P3, {"lower": [0.0, 3.0, 0.0], "upper": 2.0}, "lower"),
            (P3, {}, "(lower|upper)"),
            (P3, {"lower": -INF, "upper": INF}, "(lower|upper)"),
        ],
        ids=[
            "1d-points",
            "empty-points",
            "nan-point",
            "inf-point",
            "nan-bound",
            "nan-in-array-bound",
            "nan-upper",
            "wrong-length",
            "crossed",
            "crossed-at-one-point",
            "no-bound",
            "unbounded",
        ],
    )
    def test_output_bounds_constructor_rejects_invalid(self, points, kwargs, name):
        """Invalid points or bounds raise ValueError naming the argument. (clause)"""
        with pytest.raises(ValueError, match=rf"(?s)(?=.*OutputBounds)(?=.*{name})"):
            OutputBounds(points, **kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [{"upper": -INF}, {"lower": INF}, {"lower": [0.0, INF, 0.0]}, {"upper": [INF, -INF, INF]}],
        ids=["upper-minus-inf", "lower-plus-inf", "per-point-lower-plus-inf", "per-point-upper-minus-inf"],
    )
    def test_output_bounds_rejects_empty_interval(self, kwargs):
        """An empty interval (upper=-inf, lower=+inf) raises ValueError. (regression)"""
        with pytest.raises(ValueError, match="OutputBounds"):
            OutputBounds(P3, **kwargs)

    def test_output_bounds_setup_rejects_column_mismatch(self):
        """setup rejects points whose columns differ from the variables. (clause)"""
        with pytest.raises(ValueError, match=r"(?s)(?=.*2)(?=.*1)"):
            OutputBounds([[0.0, 1.0]], lower=0.0).setup(lib(1))


class TestConsistentUnits:
    @pytest.mark.parametrize(
        "expr, target, expected",
        [
            ("C * X_0 / X_1", MS, PASS),
            ("X_0 + X_1", u.m, fail("X_0+X_1: operands have units m and s", 1.0)),
            ("X_0", MS, fail("result has unit m, target m s^-1", 1.0)),
            ("X_0 ^ 2", u.m**2, PASS),
            ("X_0 ^ 0.5", u.m ** Fraction(1, 2), PASS),
            ("X_1 ^ 0.1", u.s ** Fraction(1, 10), PASS),
            ("sqrt ( X_0 * X_0 )", u.m, PASS),
            ("X_0 / X_1 + c", MS, PASS),
            ("pi * X_0", u.m, PASS),
            ("sin ( X_0 + X_1 )", Unit(), fail("X_0+X_1: operands have units m and s", 1.0)),
            ("( X_0 + X_1 ) * ( X_0 + X_1 )", u.m**2, fail("X_0+X_1: operands have units m and s", 1.0)),
        ],
        ids=[
            "const-dimensionless",
            "operands-conflict",
            "target-mismatch",
            "number-exponent",
            "decimal-exponent",
            "exact-decimal-exponent",
            "sqrt-halves",
            "named-constant-unit",
            "pi-dimensionless",
            "post-order",
            "several-conflicts-amount-1",
        ],
    )
    def test_consistent_units_pre_check(self, expr, target, expected):
        """Units follow the rules; the first conflict fails with amount 1. (clause)"""
        constraint = set_up(_units(target, {"c": MS}), lib_with_c())
        assert_result(constraint.pre_check(tok(expr)), expected)

    @pytest.mark.parametrize(
        "make_lib, expr, target, fragments",
        [
            (lambda: lib(2), "X_0 + C", u.m, ["X_0+C", "m", "1"]),
            (lambda: lib(2), "X_0 ^ X_1", Unit(), ["X_0^X_1", "m"]),
            (lambda: lib(2), "X_0 ^ ( u- 2 )", u.m**-2, ["X_0^", "m"]),
            (lambda: lib(2), "sin ( X_0 )", Unit(), ["sin(X_0)", "m"]),
            (lib_with_unruled_op, "X_0 % C", Unit(), ["X_0%C", "left operand", "m"]),
        ],
        ids=[
            "const-cannot-repair",
            "non-number-exponent",
            "u-minus-is-no-number",
            "function-argument",
            "op-without-rule-dimensionless",
        ],
    )
    def test_consistent_units_conflict_message_names_subexpression_and_units(self, make_lib, expr, target, fragments):
        """Other conflicts name the subexpression and the units. (clause)"""
        result = set_up(_units(target), make_lib()).pre_check(tok(expr))
        assert (result.passed, result.amount) == (False, 1.0)
        assert all(f in result.message for f in fragments), result.message

    @settings(max_examples=60)
    @given(tokens=infix_expressions())
    def test_consistent_units_dimensionless_task_accepts_every_expression(self, tokens):
        """With every unit dimensionless, nothing conflicts. (implied)"""
        constraint = set_up(ConsistentUnits({"X_0": Unit(), "X_1": Unit()}, Unit()), lib(2))
        assert constraint.pre_check(tokens) == PASS

    @pytest.mark.parametrize(
        "args, name",
        [
            (({"X_0": "m"}, u.m, None), "variable_units"),
            (({"X_0": u.m}, 1.0, None), "target_unit"),
            (({"X_0": u.m}, u.m, {"c": "m"}), "named_constant_units"),
        ],
        ids=["variable", "target", "named-constant"],
    )
    def test_consistent_units_constructor_rejects_non_units(self, args, name):
        """A unit that is not a Unit raises TypeError naming the argument. (clause)"""
        with pytest.raises(TypeError, match=rf"(?s)(?=.*ConsistentUnits)(?=.*{name})"):
            ConsistentUnits(*args)

    def test_consistent_units_constructor_stores_copies(self):
        """The unit dicts are copies; no named units gives {}. (clause)"""
        variables, named = {"X_0": u.m}, {"c": MS}
        constraint = ConsistentUnits(variables, u.m, named)
        variables["X_1"] = u.s
        named["d"] = u.s
        assert constraint.variable_units == {"X_0": u.m}
        assert constraint.named_constant_units == {"c": MS}
        assert ConsistentUnits({"X_0": u.m}, u.m).named_constant_units == {}

    @pytest.mark.parametrize(
        "variable_units, named, match",
        [
            ({"X_0": u.m}, None, r"(?s)(?=.*ConsistentUnits)(?=.*X_1)"),
            ({"X_0": u.m, "X_1": u.s, "X_5": u.m}, None, r"(?s)(?=.*ConsistentUnits)(?=.*X_5)"),
            ({"X_0": u.m, "X_1": u.s}, {"sin": u.m}, r"(?s)(?=.*ConsistentUnits)(?=.*sin)"),
            ({"X_0": u.m}, {"sin": u.m}, r"(?s)(?=.*ConsistentUnits)(?=.*X_1)(?=.*sin)"),
        ],
        ids=["variable-without-unit", "unknown-variable", "not-a-lit", "every-problem"],
    )
    def test_consistent_units_setup_rejects_units_not_fitting_library(self, variable_units, named, match):
        """setup names the class and every unit not fitting the library. (clause)"""
        with pytest.raises(ValueError, match=match):
            ConsistentUnits(variable_units, u.m, named).setup(lib(2))

    def test_consistent_units_from_background_knowledge(self):
        """Units are read from variables, target and named constants. (clause)"""
        bk = BackgroundKnowledge(
            lib_with_c(),
            variables={"X_0": VariableInfo(unit=u.m), "X_1": VariableInfo(unit=u.s)},
            target=VariableInfo(unit=MS),
            named_constants={"c": VariableInfo(unit=MS), "pi": VariableInfo("pi")},
        )
        constraint = ConsistentUnits.from_background_knowledge(bk)
        assert constraint.to_dict() == _units(MS, {"c": MS}).to_dict()
        assert constraint.symbol_library is None

    @pytest.mark.parametrize(
        "variables, target, match",
        [
            ({"X_0": VariableInfo(unit=u.m)}, VariableInfo(unit=u.s), r"(?s)^(?!.*target).*X_1"),
            (
                {"X_0": VariableInfo(unit=u.m), "X_1": VariableInfo("t")},
                VariableInfo(unit=u.s),
                r"(?s)^(?!.*target).*X_1",
            ),
            ({"X_0": VariableInfo(unit=u.m), "X_1": VariableInfo(unit=u.s)}, VariableInfo("v"), "target"),
            ({"X_0": VariableInfo(unit=u.m), "X_1": VariableInfo(unit=u.s)}, None, "target"),
        ],
        ids=["variable-missing", "variable-unit-None", "target-unit-None", "no-target"],
    )
    def test_consistent_units_from_background_knowledge_errors(self, variables, target, match):
        """Only the variables or target without a unit are named. (clause)"""
        with pytest.raises(ValueError, match=match):
            ConsistentUnits.from_background_knowledge(BackgroundKnowledge(lib(2), variables=variables, target=target))

    def test_consistent_units_reads_unit_rules_at_each_check(self):
        """A rule added to the library after setup is used. (detail)"""
        library = lib(1)
        constraint = set_up(ConsistentUnits({"X_0": u.m}, u.m), library)
        library.add_symbol("cbrt", "fn", 1000, "np.cbrt({})", unit_rule=UnitRule.power(Fraction(1, 3)))
        assert constraint.pre_check(tok("cbrt ( X_0 * X_0 * X_0 )")) == PASS


# ── Unfinished expressions ───────────────────────────────────────────────────────────────────


def _trees(symbols, library, max_size):
    """Every expression tree of up to max_size nodes, as nested tuples (symbol, *operands)."""
    arity = {s: {"op": 2, "fn": 1}.get(getattr(library.get(s), "type", None), 0) for s in symbols}
    by_size = {1: [(s,) for s in symbols if arity[s] == 0]}
    for size in range(2, max_size + 1):
        by_size[size] = [(s, a) for s in symbols if arity[s] == 1 for a in by_size[size - 1]]
        for left in range(1, size - 1):
            pairs = list(itertools.product(by_size[left], by_size[size - 1 - left]))
            by_size[size] += [(s, a, b) for s in symbols if arity[s] == 2 for a, b in pairs]
    return [tree for trees in by_size.values() for tree in trees]


def _with_holes(tree):
    """The tree with every choice of its parts replaced by holes, itself included."""
    return [("?",), *((tree[0], *operands) for operands in itertools.product(*map(_with_holes, tree[1:])))]


def _prefix(tree):
    return [tree[0], *(token for operand in tree[1:] for token in _prefix(operand))]


TRIG = ["+", "sin", "cos", "X_0", "C"]
BRACKETS = ["-", "*", "^", "sin", "^2", "X_0", "-2"]
UNITS = ["+", "*", "/", "^", "sin", "sqrt", "X_0", "X_1", "2"]


class TestUnfinished:
    @pytest.mark.parametrize(
        "constraint, symbols, max_size, exact",
        [
            (MaxConstants(1), ["+", "sin", "X_0", "C", "C_1"], 5, True),
            (MaxTreeDepth(2), TRIG, 5, True),
            (MaxTreeSize(3), TRIG, 5, True),
            (RequiredVariables(), ["+", "sin", "X_0", "X_1"], 5, False),
            (RequiredVariables("X_1", max_size=3), ["+", "sin", "X_0", "X_1"], 5, True),
            (RequiredVariables(max_size=5), ["*", "sin", "X_0", "X_1", "X_2"], 5, True),
            (MaxSymbolCount(["sin", "C"], 1), ["+", "sin", "X_0", "C", "C_1"], 5, True),
            (MaxSymbolCount("C_1", 0), ["+", "sin", "X_0", "C", "C_1"], 5, True),
            (MaxSymbolCount("(", 1), BRACKETS, 4, True),
            (NoNesting(["sin", "cos"]), TRIG, 5, True),
            (NoNesting(["sin", "C"]), ["+", "sin", "X_0", "C", "C_1"], 5, True),
            (_units(MS), UNITS, 4, False),
            (_units(MS, {"pi": u.s**-1}), ["+", "*", "sin", "X_0", "X_1", "pi"], 4, False),
            (_units(Unit()), UNITS, 4, False),
            (_units(u.m**2), ["^", "^2", "*", "X_0", "X_1", "2"], 5, False),
        ],
        ids=lambda value: type(value).__name__ if isinstance(value, ExpressionConstraint) else "",
    )
    def test_every_small_expression(self, constraint, symbols, max_size, exact):
        """No valid expression is ruled out, and the fast allowed_symbols is right. (property)

        Goes through all expressions of up to max_size nodes, with holes in all places. With exact,
        a partial expression that can become valid can do so within max_size nodes, so one that
        passes must have a valid completion. Otherwise a larger one may be the first valid one.
        """
        num_variables = sum(s.startswith("X_") for s in symbols)
        known = [s for s in symbols if lib(1).get(s) is not None and s not in ("X_0", "C_1")]
        library = SymbolLibrary.from_symbol_list(known, num_variables=num_variables)
        set_up(constraint, library)
        can_be_valid = {}
        for tree in _trees(symbols, library, max_size):
            finished = PartialExpression.from_list(_prefix(tree), library, "prefix")
            valid = constraint.pre_check(finished.to_expression()).passed
            assert constraint.partial_check(finished).passed == valid, str(finished)
            for partial in _with_holes(tree):
                can_be_valid[partial] = can_be_valid.get(partial, False) or valid
        for tree, valid in can_be_valid.items():
            partial = PartialExpression.from_list(_prefix(tree), library, "prefix")
            passed = constraint.partial_check(partial).passed
            assert passed == valid or (passed and not exact), str(partial)
            for hole in range(partial.num_holes):
                args = (partial, hole) if hole > 0 else (partial,)  # 0 is the default
                expected = ExpressionConstraint.allowed_symbols(constraint, *args)
                assert constraint.allowed_symbols(*args) == expected, (str(partial), hole)

    @pytest.mark.parametrize(
        "constraint, expr",
        [
            (_units(MS), "sqrt ( X_0 * X_0 / ( X_1 * X_1 ) )"),
            (_units(MS), "sqrt ( X_0 / X_1 ) ^ 2"),
            (_units(Unit()), "sin ( X_0 * ( 2 / X_0 ) )"),
            (RequiredVariables(), "sin ( sin ( sin ( X_0 + X_1 ) ) )"),
        ],
        ids=["units-sqrt", "units-power", "units-cancel", "variables-deep"],
    )
    def test_large_valid_expressions_stay_possible(self, constraint, expr):
        """A valid expression is never ruled out on the way to it. (clause)"""
        set_up(constraint, lib(2))
        assert constraint.pre_check(tok(expr)) == PASS
        tree = PartialExpression.from_list(tok(expr), lib(2)).aggregate(lambda s, operands: (s, *operands), None)
        partials = [PartialExpression.from_list(_prefix(t), lib(2), "prefix") for t in _with_holes(tree)]
        assert [str(p) for p in partials if not constraint.partial_check(p).passed] == []

    @pytest.mark.parametrize(
        "constraint, expr, hole, excluded",
        [
            (MaxConstants(1), "C + ?", 0, "C"),
            (MaxConstants(2), "C_1 * C_1 + ?", 0, ""),
            (MaxTreeDepth(2), "X_0 + ?", 0, "+ * ^ sin cos ^2"),
            (MaxTreeSize(4), "X_0 + ?", 0, "+ * ^"),
            (RequiredVariables(), "X_0 + ?", 0, "X_0 C"),
            (RequiredVariables(max_size=3), "?", 0, "sin cos ^2 X_0 X_1 C"),
            (MaxSymbolCount(["sin", "cos"], 1), "sin ( X_0 ) + ?", 0, "sin cos"),
            (MaxSymbolCount("(", 1), "sin ( ? )", 0, "sin cos"),
            (NoNesting(["sin", "cos"]), "sin ( ? ) + ?", 0, "sin cos"),
            (NoNesting(["sin", "cos"]), "sin ( ? ) + ?", 1, ""),
            (_units(MS), "X_0 * ?", 0, "X_0 X_1 C sin cos"),
            (_units(Unit()), "sin ( ? )", 0, "X_0 X_1"),
        ],
    )
    def test_symbols_excluded_by_hand(self, constraint, expr, hole, excluded):
        """What cannot follow is excluded already now. (clause)"""
        library = SymbolLibrary.from_symbol_list(["+", "*", "^", "sin", "cos", "^2", "C"], num_variables=2)
        partial = PartialExpression.from_list(tok(expr), library)
        assert set(library) - allowed_symbols([set_up(constraint, library)], partial, hole) == set(tok(excluded))

    def test_function_that_removes_the_unit(self):
        """A power(0) function has no unit, whatever its argument. (boundary)"""
        library = lib(2)
        library.add_symbol("sign", "fn", 5, "np.sign({})", unit_rule=UnitRule.power(0))
        partial = PartialExpression.from_list(tok("sign ( ? )"), library)
        assert [set_up(_units(unit), library).partial_check(partial).passed for unit in (Unit(), u.m)] == [True, False]

    def test_number_exponent_can_still_follow(self):
        """Only a number can be the exponent of a base with a unit. (clause)"""
        constraint = set_up(_units(u.m**2), lib(2))
        partial = PartialExpression.from_list(tok("X_0 ^ ?"), lib(2))
        passed = [constraint.partial_check(p).passed for p in (partial, *map(partial.fill, ("2", "3", "C", "+")))]
        assert passed == [True, True, False, False, False]

    @pytest.mark.parametrize("method", ["partial_check", "allowed_symbols"])
    @pytest.mark.parametrize(
        "constraint",
        [MaxConstants(1), MaxTreeDepth(1), MaxTreeSize(1), RequiredVariables(), MaxSymbolCount("sin", 1)]
        + [NoNesting("sin"), _units(MS)],
        ids=lambda constraint: type(constraint).__name__,
    )
    def test_setup_is_needed(self, constraint, method):
        """Without setup, both methods raise RuntimeError. (clause)"""
        with pytest.raises(RuntimeError, match=type(constraint).__name__):
            getattr(copy.deepcopy(constraint), method)(PartialExpression(lib(2)))

    def test_output_bounds_takes_no_part(self):
        """OutputBounds needs the fitted model. (clause)"""
        library = lib(1)
        constraint = set_up(OutputBounds(P3, lower=0.0), library)
        partial = PartialExpression(library)
        assert not constraint.partial_check(partial).implemented
        assert allowed_symbols([constraint], partial) == set(library)
