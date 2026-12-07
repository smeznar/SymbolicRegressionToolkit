"""Spec tests for SRToolkit.utils.expression_simplifier (e-graph simplification)."""

import itertools
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
from egglog import i64, rewrite, ruleset, var, vars_
from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import labelled_infix_expressions, real_domain_expressions

from SRToolkit.utils import expression_simplifier
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_simplifier import (
    RELATIONS,
    ConstTree,
    DefaultRules,
    EggExpr,
    SimplificationRules,
    fold,
    no_const,
    simplify,
)
from SRToolkit.utils.expression_tree import ExpressionParseError, tokens_to_tree
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.symbol_library import SymbolLibrary

_SL = SymbolLibrary.default_symbols(2)
_SL1 = SymbolLibrary.default_symbols(1)
_KL = SymbolLibrary.default_symbols(2, const_symbol="K")
_SPEC = Constant(label="C_1", bounds=(0.0, 1.0))
_K1 = Constant(label="K_1", bounds=(0.0, 1.0))


def _t(s):
    """Space-separated infix string to a token list."""
    return s.split()


def _tree(tokens, sl=_SL):
    """Tokens written out from their tree, so redundant brackets do not matter."""
    return "".join(tokens_to_tree(tokens, sl).to_list(sl))


def _cost(tokens):
    return len([t for t in tokens if t not in ("(", ")")])


class _CancelWithoutConst(SimplificationRules):
    """Custom rules using RELATIONS: ``a - a -> 0`` only for ``a`` without constants."""

    def build(self, symbol_library):
        (a,) = vars_("a", EggExpr)
        return RELATIONS.saturate() + ruleset(
            rewrite(EggExpr.op("-", a, a)).to(EggExpr.c(ConstTree.leaf(-1, 0.0, 0.0)), no_const(a))
        )

    def to_dict(self):
        return {"rules_class": f"{type(self).__module__}.{type(self).__qualname__}"}


class _OnlyCancel(SimplificationRules):
    """Custom rules with a single rule ``a - a -> 0``; does not override ``from_dict``."""

    def build(self, symbol_library):
        (a,) = vars_("a", EggExpr)
        return ruleset(rewrite(EggExpr.op("-", a, a)).to(EggExpr.c(ConstTree.leaf(-1, 0.0, 0.0))))

    def to_dict(self):
        return {"rules_class": f"{type(self).__module__}.{type(self).__qualname__}"}


class _Tuned(_OnlyCancel):
    """Custom rules with two settings, for ``__repr__``."""

    def to_dict(self):
        return {"rules_class": "tests._Tuned", "depth": 2, "name": "x"}


class _DropUnitBounded(_OnlyCancel):
    """Custom rules that read a constant's bounds: ``c*a -> a`` for a constant with bounds (0, 1)."""

    def build(self, symbol_library):
        (a,) = vars_("a", EggExpr)
        i = var("i", i64)
        return ruleset(rewrite(EggExpr.op("*", EggExpr.c(ConstTree.leaf(i, 0.0, 1.0)), a)).to(a))


def _lib(change):
    sl = SymbolLibrary.default_symbols(1)
    change(sl)
    return sl


_UNDEFINED, _OVERFLOW = "undefined", "overflow"
_EPS = 1e-9
_REAL_OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: _UNDEFINED if abs(b) < _EPS else a / b,
    "sqrt": lambda a, _: _UNDEFINED if a < -_EPS else math.sqrt(max(a, 0.0)),
    "ln": lambda a, _: _UNDEFINED if a < _EPS else math.log(a),
    "exp": lambda a, _: _OVERFLOW if a > 700 else math.exp(a),
    "sin": lambda a, _: math.sin(a),
    "cos": lambda a, _: math.cos(a),
    "u-": lambda a, _: -a,
    "^2": lambda a, _: a * a,
    "^3": lambda a, _: a * a * a,
}
_GRID = [
    {"X_0": x0, "X_1": x1, "C_1": c1}
    for x0, x1, c1 in itertools.product([-2.0, -1.0, 0.0, 0.5, 1.0, 3.0], [-1.5, 0.0, 1.0, 2.0], [-0.7, 1.3])
]


def _real(tokens, point):
    """Value of ``tokens`` at ``point`` over the reals: a float, ``_UNDEFINED`` or ``_OVERFLOW``.

    Reference oracle: division by ~0, sqrt of a negative and ln of a non-positive number are
    undefined; exp above 700 and non-finite intermediate values count as overflow.
    """

    def ev(node):
        if node.left is None:
            return point[node.symbol] if node.symbol in point else float(node.symbol)
        args = [ev(node.left), None if node.right is None else ev(node.right)]
        if _UNDEFINED in args:
            return _UNDEFINED
        if _OVERFLOW in args:
            return _OVERFLOW
        value = _REAL_OPS[node.symbol](*args)
        return value if isinstance(value, str) or math.isfinite(value) else _OVERFLOW

    return ev(tokens_to_tree(tokens, _SL))


def _contract_violations(before, after):
    """Grid points where ``before`` is defined but ``after`` is undefined or has another value."""
    bad = []
    for point in _GRID:
        x, y = _real(before, point), _real(after, point)
        if isinstance(x, str) or y == _OVERFLOW:
            continue
        if y == _UNDEFINED or not math.isclose(y, x, rel_tol=1e-6, abs_tol=1e-6):
            bad.append((point, x, y))
    return bad


def _norm(s, sl=_SL):
    """A space-separated infix string written out from its tree (redundant brackets removed)."""
    return _tree(_t(s), sl)


def _out(s, sl=_SL, **kwargs):
    """``simplify`` of a space-separated infix string, written out from its tree."""
    return _tree(list(simplify(_t(s), sl, **kwargs).tokens), sl)


def _fout(s, sl=_SL, **kwargs):
    """``fold`` of a space-separated infix string, written out from its tree."""
    return _tree(list(fold(_t(s), sl, **kwargs).tokens), sl)


class TestSimplify:
    @settings(max_examples=60, deadline=None, derandomize=True)
    @given(real_domain_expressions())
    def test_result_equivalent_and_never_longer(self, expr):
        """Equal wherever the input is defined, no new undefined point. (clause)"""
        out = list(simplify(expr, _SL, max_iterations=10, max_nodes=3000).tokens)
        assert _cost(out) <= _cost(expr)
        assert _contract_violations(expr, out) == []

    @pytest.mark.parametrize(
        "expr, allowed",
        [
            ("X_0 * 1 + 0", ["X_0"]),
            ("X_0 / X_0", ["1"]),
            ("0 / X_0", ["0"]),
            ("ln ( exp ( X_0 ) )", ["X_0"]),
            ("exp ( ln ( X_0 ) )", ["X_0"]),
            ("( sqrt ( X_0 ) ) ^2", ["X_0"]),
            ("X_0 + X_0 + X_0", ["3 * X_0", "X_0 * 3"]),
            ("X_0 * X_1 - X_1 * X_0", ["0"]),
            ("( X_0 + X_1 ) - X_1", ["X_0"]),
            ("X_0 * ( X_1 + 1 ) - X_0", ["X_0 * X_1", "X_1 * X_0"]),
            ("X_0 * X_0", ["X_0 ^2"]),
            ("ln ( X_0 ) + ln ( X_1 )", ["ln ( X_0 * X_1 )", "ln ( X_1 * X_0 )"]),
            ("sqrt ( X_0 ) * sqrt ( X_1 )", ["sqrt ( X_0 * X_1 )", "sqrt ( X_1 * X_0 )"]),
            ("exp ( X_0 + X_1 ) / exp ( X_1 )", ["exp ( X_0 )"]),
            ("X_0 * 0", ["0"]),
            ("X_0 * cos ( 0 ) + sin ( 0 ) + ln ( 1 )", ["X_0"]),
            ("X_0 * X_0 * X_0", ["X_0 ^3"]),
            ("0 / C", ["0"]),
            ("tan ( X_0 * 1 + 0 )", ["tan ( X_0 )"]),
        ],
        ids=[
            "identities",
            "division",
            "zero-over",
            "ln-exp",
            "exp-ln",
            "sqrt-squared",
            "like-terms",
            "commutativity",
            "associativity",
            "distributivity",
            "powers",
            "ln-sum",
            "sqrt-product",
            "exp-sum",
            "zero-product",
            "function-identities",
            "cube",
            "zero-over-constant",
            "no-rule-token",
        ],
    )
    def test_default_rule_groups_simplify(self, expr, allowed):
        """Each DefaultRules group gives its documented rewrite. (clause)"""
        assert _out(expr) in {_norm(a) for a in allowed}

    def test_result_written_without_redundant_brackets(self):
        """The result is written in the input's library, without redundant brackets. (detail)"""
        assert simplify(_t("X_0 * X_0"), _SL).tokens == ("X_0", "^2")

    @pytest.mark.parametrize(
        "expr, exclude, expected",
        [
            ("( X_0 - X_0 ) / ( X_0 - X_0 )", [], "0 / 0"),
            ("0 / 0", [], "0 / 0"),
            ("0 / 0 + X_0", ["identities"], "0 / 0 + X_0"),
        ],
        ids=["found-zero", "literal-zero", "without-identities"],
    )
    def test_zero_over_zero_stays(self, expr, exclude, expected):
        """0/0 is not cancelled: division needs a not found to be 0. (clause)"""
        assert _out(expr, rules=DefaultRules(exclude=exclude)) == _norm(expected)

    @pytest.mark.parametrize(
        "group, expr",
        [
            ("powers", "X_0 * X_0"),
            ("division", "X_0 / X_0"),
            ("inverses", "ln ( exp ( X_0 ) )"),
            ("fixed_arithmetic", "sqrt ( 4 )"),
        ],
        ids=["powers", "division", "inverses", "fixed_arithmetic"],
    )
    def test_excluded_group_is_not_applied(self, group, expr):
        """An excluded group's rewrite does not happen. (clause)"""
        assert _out(expr, rules=DefaultRules(exclude=[group])) == _norm(expr)

    @pytest.mark.parametrize(
        "change, expr",
        [
            (lambda sl: sl.remove_symbol("^2"), "X_0 * X_0"),
            (
                lambda sl: (sl.remove_symbol("ln"), sl.add_symbol("ln", "fn", 1000, "np.log10({})")),
                "ln ( exp ( X_0 ) )",
            ),
        ],
        ids=["missing-token", "redefined-token"],
    )
    def test_rules_off_for_missing_or_redefined_tokens(self, change, expr):
        """A rule needing a missing or redefined token is not used. (clause)"""
        sl = _lib(change)
        assert _out(expr, sl) == _norm(expr, sl)

    @pytest.mark.parametrize(
        "expr, allowed",
        [
            ("C_1 - C_1", ["0"]),
            ("C_1 + C_2 - C_1", ["C_2"]),
            ("C_1 / C_1", ["1"]),
            ("C - C", ["C - C"]),
            ("C * X_0 + C * X_0", ["( C + C ) * X_0", "X_0 * ( C + C )"]),
        ],
        ids=["label-cancels", "label-cancels-in-sum", "label-divides", "bare-stays", "bare-gathered"],
    )
    def test_constants_cancel_only_when_same_parameter(self, expr, allowed):
        """A label is one parameter, each bare C its own. (clause)"""
        assert _out(expr) in {_norm(a) for a in allowed}

    @pytest.mark.parametrize(
        "expr, new_labels, n_params",
        [
            ("C + C * ( X_0 / X_0 - ( ( X_0 + C ) - X_0 ) )", {"C_0"}, 3),
            ("C_0 * X_1 + C + C * ( X_0 / X_0 - ( ( X_0 + C ) - X_0 ) )", {"C_1"}, 4),
            ("C_0 * X_1 + C_1 * X_0 + C + C * ( X_0 / X_0 - ( ( X_0 + C ) - X_0 ) )", {"C_2"}, 5),
            (
                "C_0 * X_1 + C + C * ( X_0 / X_0 - ( ( X_0 + C ) - X_0 ) )"
                " + C + C * ( X_1 / X_1 - ( ( X_1 + C ) - X_1 ) )",
                {"C_1", "C_2"},
                7,
            ),
        ],
        ids=["C_0-free", "C_0-taken", "C_0-and-C_1-taken", "two-copied"],
    )
    def test_copied_bare_constant_gets_lowest_free_label(self, expr, new_labels, n_params):
        """Copies of a bare C share the lowest unused label. (clause)"""
        tokens = _t(expr)
        out = simplify(tokens, _SL)
        assert set(out.parameter_labels) - set(Expression(tokens, _SL).parameter_labels) - {None} <= new_labels
        assert out.num_parameters == n_params

    @pytest.mark.parametrize(
        "expr, allowed",
        [
            ("C + 2 + 3", ["5 + C", "C + 5"]),
            ("sqrt ( 4 ) * X_0", ["2 * X_0", "X_0 * 2"]),
            ("( 2 ) ^3 * X_0", ["8 * X_0", "X_0 * 8"]),
            ("( 3 ) ^2 * X_0", ["9 * X_0", "X_0 * 9"]),
            ("( 5 - 2 ) * X_0", ["3 * X_0", "X_0 * 3"]),
            ("1 / 3 + X_0", ["0.3333333333333333 + X_0", "X_0 + 0.3333333333333333"]),
        ],
        ids=["sum", "sqrt", "cube", "square", "difference", "full-precision"],
    )
    def test_fixed_values_combine_into_one_number(self, expr, allowed):
        """Combined fixed values become one number, ints as ints. (clause)"""
        assert _out(expr) in {_norm(a) for a in allowed}

    def test_fixed_exp_close_to_numpy(self):
        """exp of a fixed value may differ from NumPy only in the last digits. (clause)"""
        out = simplify(_t("exp ( 10 ) + X_0"), _SL)
        (value,) = [float(t) for t in out.tokens if t not in ("(", ")", "+", "X_0")]
        assert value == pytest.approx(np.exp(10.0), rel=1e-14)

    def test_fixed_spec_and_lit_use_their_value(self):
        """A fixed spec and a lit symbol combine with their value. (clause)"""
        g = Constant(label="C_1", value=2.0, fixed=True)
        out = simplify(Expression(_t("sin ( C_1 * X_0 ) + C_1 * 3"), _SL, [g]))
        allowed = ["sin ( C_1 * X_0 ) + 6", "6 + sin ( C_1 * X_0 )", "sin ( X_0 * C_1 ) + 6", "6 + sin ( X_0 * C_1 )"]
        assert _tree(list(out.tokens)) in {_norm(a) for a in allowed}
        assert out.free_constants == (g,)
        sl = _lib(lambda s: (s.remove_symbol("pi"), s.add_symbol("pi", "lit", 1000, "3.0")))
        assert _out("2 * pi * X_0", sl) in {_norm("6 * X_0", sl), _norm("X_0 * 6", sl)}

    def test_lone_fixed_value_written_as_is(self):
        """A fixed value on its own keeps its token. (clause)"""
        assert _out("pi * X_0") in {_norm("pi * X_0"), _norm("X_0 * pi")}
        g = Constant(label="C_1", value=2.0, fixed=True)
        out = simplify(Expression(_t("C_1 * X_0"), _SL, [g]))
        assert _tree(list(out.tokens)) in {_norm("C_1 * X_0"), _norm("X_0 * C_1")}

    @pytest.mark.parametrize(
        "expr, swapped",
        [
            ("1 / 0 + X_0", "X_0 + 1 / 0"),
            ("sqrt ( -1 ) + X_0", "X_0 + sqrt ( -1 )"),
            ("exp ( 1000 ) + X_0", "X_0 + exp ( 1000 )"),
            ("-1e200 * 1e200 + X_0", "X_0 + -1e200 * 1e200"),
            ("( -1e200 ) ^3 + X_0", "X_0 + ( -1e200 ) ^3"),
            ("1e200 * 2e200 + X_0", "X_0 + 1e200 * 2e200"),
        ],
        ids=[
            "div-zero",
            "sqrt-negative",
            "exp-overflow",
            "product-to-minus-inf",
            "cube-to-minus-inf",
            "product-to-inf",
        ],
    )
    def test_undefined_or_infinite_fixed_values_stay(self, expr, swapped):
        """Undefined or non-finite combinations stay as written. (clause)"""
        out = simplify(_t(expr), _SL)
        assert _tree(list(out.tokens)) in {_norm(expr), _norm(swapped)}
        assert not {"inf", "-inf", "nan"} & set(out.tokens)

    @pytest.mark.parametrize(
        "expr, swapped, specs",
        [
            ("1 / C + X_0", "X_0 + 1 / C", []),
            ("1 / C_1 + X_0", "X_0 + 1 / C_1", [Constant(label="C_1")]),
        ],
        ids=["bare", "labelled-unbounded"],
    )
    def test_free_constants_are_not_computed(self, expr, swapped, specs):
        """Only fixed values combine; 1/C has no value. (clause)"""
        out = simplify(Expression(_t(expr), _SL, specs))
        assert _tree(list(out.tokens)) in {_norm(expr), _norm(swapped)}

    def test_sqrt_of_a_square_keeps_negative_values(self):
        """sqrt(X_0*X_0) at X_0=-2 is 2, not -2. (regression)"""
        # hypothesis found sqrt(X_0*X_0) -> X_0: sqrt(a*b) = sqrt(a)*sqrt(b) needs a, b >= 0
        out = list(simplify(_t("sqrt ( X_0 * X_0 )"), _SL).tokens)
        assert _real(out, {"X_0": -2.0}) == 2.0

    @pytest.mark.parametrize(
        "expr, point",
        [
            ("X_1 * X_0 / ( X_0 ^2 + X_1 )", {"X_0": 0.0, "X_1": 1.0}),
            ("exp ( X_1 - 2 ) * ( X_0 + X_0 + X_0 )", {"X_0": 0.0, "X_1": 0.0}),
        ],
        ids=["quotient", "product"],
    )
    def test_division_rule_adds_no_undefined_point(self, expr, point):
        """Defined input value 0 stays defined and 0. (regression)"""
        out = simplify(_t(expr), _SL, max_iterations=10, max_nodes=3000)
        assert _real(list(out.tokens), point) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "expr, allowed",
        [
            ("( X_0 + 1 ) / ( X_0 + 1 )", ["1"]),
            ("( X_0 + 1 ) * ( X_0 + 1 )", ["( X_0 + 1 ) ^2", "( 1 + X_0 ) ^2"]),
            ("( X_0 + pi ) / ( X_0 + pi )", ["1"]),
        ],
        ids=["number-quotient", "number-square", "lit-quotient"],
    )
    def test_equal_numbers_share_one_leaf(self, expr, allowed):
        """Equal numbers and lits are one leaf, so a/a and a*a apply. (regression)"""
        assert _out(expr) in {_norm(a) for a in allowed}


class TestSimplifyInterface:
    @pytest.mark.parametrize(
        "sl, expr, order, kept",
        [
            (_SL, "C_2 * X_0 + C_1 * X_1 + C_3 - C_3", ["C_2", "C_1"], ["C_2", "C_1"]),
            (_SL, "C_1 * X_0 + C_2 - C_2", ["C_1", "C_2"], ["C_1"]),
            (_KL, "K_2 * X_0 + K_1 * X_1 + K_3 - K_3", ["K_2", "K_1"], ["K_2", "K_1"]),
        ],
        ids=["order-kept", "cancelled-dropped", "renamed-constant"],
    )
    def test_returns_specs_of_remaining_labels_in_order(self, sl, expr, order, kept):
        """Specs of remaining labels, in the input's order. (clause)"""
        specs = {label: Constant(label=label, bounds=(0, n)) for n, label in enumerate(order, 1)}
        out = simplify(Expression(_t(expr), sl, [specs[k] for k in order]))
        assert out.free_constants == tuple(specs[k] for k in kept)

    def test_result_in_input_or_active_library(self):
        """Result is in expr's library, or the active one; folds with it. (clause)"""
        lib = SymbolLibrary.default_symbols(1, const_symbol="K")
        assert simplify(Expression(_t("X_0 * 1"), lib)).symbol_library is lib
        with lib:
            assert simplify(_t("X_0 * 1")).symbol_library is lib
        out = simplify(Expression(_t("K * K * X_0 * 1"), lib), fold="keep")
        assert _tree(list(out.tokens), lib) in {_norm("K * X_0", lib), _norm("X_0 * K", lib)}
        assert out.symbol_library is lib

    @pytest.mark.parametrize(
        "call, kwargs",
        [(simplify, {"fold": "default"}), (fold, {"mode": "default"})],
        ids=["simplify", "fold"],
    )
    def test_input_not_mutated(self, call, kwargs):
        """The token list, Expression and its tree are left unchanged. (implied)"""
        text = "X_0 * 1 + C_1 - C_1 + C * C"
        tokens = _t(text)
        expr = Expression(list(tokens), _SL, [_SPEC])
        tree_before = expr.tree.to_list(_SL)
        call(tokens, _SL, **kwargs)
        call(expr, **kwargs)
        assert tokens == _t(text)
        assert expr.tokens == tuple(_t(text))
        assert expr.free_constants == (_SPEC,)
        assert expr.tree.to_list(_SL) == tree_before

    @pytest.mark.parametrize(
        "call, error, match",
        [
            (lambda: simplify("X_0+X_1", _SL), TypeError, "expr"),
            (lambda: simplify(42, _SL), TypeError, "expr"),
            (lambda: simplify(None, _SL), TypeError, "expr"),
            (lambda: simplify(["X_0", "+"], _SL), ExpressionParseError, "missing operand"),
            (lambda: simplify(["(", "X_0"], _SL), ExpressionParseError, "unclosed"),
            (lambda: simplify(["X_0"], _SL, fold="all"), ValueError, "^fold must"),
        ],
        ids=["string", "int", "none", "missing-operand", "unclosed-bracket", "unknown-fold"],
    )
    def test_simplify_invalid_input_raises(self, call, error, match):
        """Invalid expr or fold raises the documented error. (clause)"""
        with pytest.raises(error, match=match):
            call()

    @pytest.mark.parametrize("limits", [{"max_nodes": 300}, {"max_iterations": 2}], ids=["nodes", "iterations"])
    def test_same_result_with_work_limits(self, limits):
        """Work limits give the same result on every call. (clause)"""
        tokens = _t(
            "( X_0 + X_1 ) * ( X_0 - X_1 ) / ( X_0 * X_1 + C ) + sin ( X_0 * X_1 ) * ( C + X_0 ) - ( X_1 + X_0 ) ^2"
        )
        assert simplify(tokens, _SL, **limits).tokens == simplify(tokens, _SL, **limits).tokens

    @pytest.mark.parametrize(
        "call",
        [simplify, fold, lambda e: fold(e, mode="none")],
        ids=["simplify", "fold", "fold-none"],
    )
    def test_unchanged_expression_is_returned_itself(self, call):
        """An Expression that does not change comes back as itself. (detail)"""
        expr = Expression(["X_0"], _SL)
        assert call(expr) is expr

    @pytest.mark.parametrize("forked, categories", [(True, [UserWarning]), (False, [])], ids=["forked", "not-forked"])
    def test_warns_only_in_forked_process(self, monkeypatch, recwarn, forked, categories):
        """simplify warns in a forked process, still simplifies. (clause)"""
        monkeypatch.setattr(expression_simplifier, "_forked", forked)
        result = simplify(_t("X_0 * 1"), _SL)
        fork_warnings = [w for w in recwarn.list if "forked process" in str(w.message)]
        assert [w.category for w in fork_warnings] == categories
        assert list(result.tokens) == ["X_0"]

    @pytest.mark.slow
    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
    def test_warns_in_a_real_forked_child(self):
        """A real fork warns; the at-fork hook is registered at import. (implied)"""
        # A fresh interpreter, since conftest's own at-fork hook clears the flag in children of the
        # test process. The child stops at the warning before building an e-graph, so it cannot hang.
        code = (
            "import os, warnings\n"
            "from SRToolkit.utils.expression_simplifier import simplify\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    warnings.filterwarnings('error', message='.*forked process')\n"
            "    try:\n"
            "        simplify(['X_0', '+', 'X_0'])\n"
            "    except UserWarning:\n"
            "        os._exit(0)\n"
            "    os._exit(1)\n"
            "_, status = os.waitpid(pid, 0)\n"
            "raise SystemExit(os.waitstatus_to_exitcode(status))\n"
        )
        result = subprocess.run([sys.executable, "-c", code], timeout=60, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


class TestSimplifyLimits:
    @pytest.mark.slow
    @pytest.mark.skipif(sys.platform != "linux", reason="needs RLIMIT_AS")
    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("( 2 + ln ( 0 ) ) ^2", "(2+ln(0))^2"),
            ("( X_0 - 0 ) / ln ( ( 0 - X_1 ) * ( X_0 * ( C_1 * 2 ) ) )", "X_0/ln((0-X_1)*(X_0*(C_1*2)))"),
        ],
        ids=["one-step", "skipped-rule"],
    )
    def test_search_stays_small(self, expr, expected):
        """The default search peaks below 1.2 GB on inputs that once exhausted memory. (regression)"""
        # one-step: (2+ln(0))^2 made one unbounded exploring pass grow the e-graph to 2.2 GB (fixed
        # with DefaultRules' match_limit). skipped-rule: a rule the match limit skips counts as an
        # update, so the search ran on to max_nodes (fixed by stopping when a step adds no node).
        # A fresh interpreter, so the peak RSS is this call's. RLIMIT_AS only guards the machine: it
        # caps address space, which thread pools and allocators reserve unevenly across machines
        # (1.5 GB failed on CI runners for a call using 0.6 GB), so the check is on the peak RSS.
        code = (
            "import resource\n"
            "resource.setrlimit(resource.RLIMIT_AS, (4_000_000_000, 4_000_000_000))\n"
            "from SRToolkit.utils.expression_simplifier import simplify\n"
            f"print(simplify({expr!r}.split()))\n"
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)\n"
        )
        result = subprocess.run([sys.executable, "-c", code], timeout=60, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        output, peak_kib = result.stdout.split()
        assert output == expected
        assert int(peak_kib) < 1_200_000

    @pytest.mark.parametrize("n", [0, -1], ids=["zero", "negative"])
    def test_zero_iterations_only_folds(self, n):
        """max_iterations <= 0 applies no rule but still folds. (clause)"""
        assert _out("X_0 * 1", max_iterations=n) == _norm("X_0 * 1")
        assert _out("C * C * X_0 * 1", max_iterations=n, fold="default") == _norm("C * X_0 * 1")

    @pytest.mark.parametrize(
        "limits",
        [{"max_nodes": 1}, {"max_nodes": 0}, {"max_nodes": -1}, {"max_time": 0}],
        ids=["one-node", "zero-nodes", "negative-nodes", "zero-time"],
    )
    def test_first_step_runs_despite_limits(self, limits):
        """Limits are checked after each step, so step one runs. (clause)"""
        assert _out("X_0 * 1 + 0", **limits) == "X_0"

    @pytest.mark.parametrize(
        "limits, cost",
        [({}, 1), ({"max_nodes": 1}, 7), ({"max_time": 1000}, 1)],
        ids=["no-limit", "node-limit-reached", "time-limit-not-reached"],
    )
    def test_search_stops_only_at_a_reached_limit(self, limits, cost):
        """A reached limit stops the search; an unreached one does not. (clause)"""
        # (X_0 + X_1) - (X_1 + X_0) needs two steps to become 0; stopping after one leaves 7 tokens.
        result = simplify(_t("( X_0 + X_1 ) - ( X_1 + X_0 )"), _SL, **limits)
        assert _cost(result.tokens) == cost


class TestSimplifyFolding:
    def test_no_fold_by_default(self):
        """fold='none' by default keeps both bare constants. (clause)"""
        out = simplify(_t("C * C * X_0"), _SL)
        assert _cost(out.tokens) == 5
        assert out.tokens.count("C") == 2

    @settings(max_examples=15, deadline=None)
    @given(labelled_infix_expressions(), st.sampled_from(["default", "keep"]))
    def test_unaware_fold_equals_fold_after_simplify(self, expr, mode):
        """fold_aware=False is simplify, then fold. (clause)"""
        unaware = simplify(expr, _SL, fold=mode, fold_aware=False)
        assert unaware.tokens == fold(simplify(expr, _SL), mode=mode).tokens

    @settings(max_examples=15, deadline=None)
    @given(labelled_infix_expressions())
    def test_fold_aware_never_longer(self, expr):
        """fold_aware=True is never longer than False. (clause)"""
        aware = simplify(expr, _SL, fold="keep")
        unaware = simplify(expr, _SL, fold="keep", fold_aware=False)
        assert _cost(aware.tokens) <= _cost(unaware.tokens)

    def test_fold_aware_finds_shorter(self):
        """fold_aware finds C/sin(X_0) by regrouping. (clause)"""
        tokens = _t("( C / sin ( X_0 ) ) * C")
        assert _tree(list(simplify(tokens, _SL, fold="keep").tokens)) == _norm("C / sin ( X_0 )")

    def test_fold_aware_survives_iteration_limit(self):
        """fold_aware still applies when the last step found best. (implied)"""
        out = _out("C * sin ( X_0 ) * C * X_1 + X_0 * 1", fold="keep", max_iterations=1)
        assert out == _norm("C * sin ( X_0 ) * X_1 + X_0")

    def test_fold_aware_ignored_without_fold(self):
        """With fold='none', fold_aware changes nothing. (clause)"""
        tokens = _t("( C / sin ( X_0 ) ) * C")
        assert simplify(tokens, _SL, fold_aware=True).tokens == simplify(tokens, _SL, fold_aware=False).tokens

    def test_simplify_folds_more_than_fold_alone(self):
        """simplify gathers constants first, so more folds. (clause)"""
        tokens = _t("C * X_0 + C * X_0")
        assert _cost(simplify(tokens, _SL, fold="default").tokens) == 3
        assert _cost(fold(tokens, _SL, mode="default").tokens) == 7

    @pytest.mark.parametrize(
        "mode, expr, n_params, specs",
        [("keep", "C_1 * C * C * X_0", 2, (_SPEC,)), ("default", "C_1 * C * X_0", 1, ())],
        ids=["keep", "default"],
    )
    def test_fold_modes_handle_specs(self, mode, expr, n_params, specs):
        """keep keeps a spec'd label and its spec; default folds it. (clause)"""
        out = simplify(Expression(_t(expr), _SL, [_SPEC]), fold=mode)
        assert out.num_parameters == n_params
        assert out.free_constants == specs

    @pytest.mark.parametrize(
        "expr, mode, spec",
        [
            ("exp ( X_1 - 2 ) / ( C_1 * X_0 - C_1 ) + C", "default", False),
            ("( 2 - ( X_1 * C - ( X_1 + C ) ) ) / ( C + cos ( 2 ) * C )", "keep", False),
            ("cos ( exp ( C * 2 ) ) / ( ( ( C_1 - C ) / C ) - 1 )", "keep", True),
        ],
        ids=["shared-label", "copied-constant", "spec-and-copies"],
    )
    def test_fold_aware_not_longer_than_input(self, expr, mode, spec):
        """Fold-aware is not longer than the input or the unaware form. (regression)"""
        # Labels the cost cannot see once made the fold-aware form longer than the input.
        specs = [_SPEC] if spec else None
        aware = simplify(Expression(_t(expr), _SL, specs), fold=mode)
        plain = simplify(Expression(_t(expr), _SL, specs), fold=mode, fold_aware=False)
        assert _cost(aware.tokens) <= min(_cost(plain.tokens), _cost(_t(expr)))

    def test_more_steps_never_longer(self):
        """More iterations never give a longer fold-aware result. (regression)"""
        # The fold-aware search ran only on the last e-graph, which after a cheaper step holds only
        # that form, so one more step could give a longer result.
        expr = _t("C / ( C * X_0 ) + X_1 * X_0 / X_1")
        lengths = [_cost(simplify(expr, _SL, fold="keep", max_iterations=i).tokens) for i in range(1, 8)]
        assert lengths == sorted(lengths, reverse=True)
        assert lengths[-1] == 5  # C/X_0+X_0

    def test_tie_keeps_token_count_form(self):
        """On a tie the unaware form is kept, adding no label. (regression)"""
        expr = _t("C * ( X_0 + X_1 ) + C * X_0")
        assert simplify(expr, _SL, fold="keep").tokens == simplify(expr, _SL, fold="keep", fold_aware=False).tokens


class TestFold:
    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("C * C * X_0", "C * X_0"),
            ("sin ( C + 2 ) * X_0", "C * X_0"),
            ("exp ( C * C ) + X_0", "C + X_0"),
            ("( C + pi ) * X_0", "C * X_0"),
            ("C * C * X_0 + sin ( C + 2 )", "C * X_0 + C"),
        ],
        ids=["product", "with-number", "nested", "with-lit", "two-parts"],
    )
    def test_folds_largest_constant_parts(self, expr, expected):
        """Each largest constant part becomes one bare C. (clause)"""
        assert _fout(expr) == _norm(expected)

    @pytest.mark.parametrize(
        "expr",
        ["( 2 + pi ) * X_0", "sin ( X_0 ) * 2", "C * X_0 + C * X_0", "C * ( X_0 + 1 )", "C_1"],
        ids=["no-free-constant", "number-only", "no-algebra", "with-variable", "single-token"],
    )
    def test_other_parts_stay(self, expr):
        """Parts with a variable, no free constant or no operator stay. (clause)"""
        assert _fout(expr) == _norm(expr)

    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("sin ( C_1 ) * X_0 + cos ( C_1 ) * X_1", "sin ( C_1 ) * X_0 + cos ( C_1 ) * X_1"),
            ("C_1 * C * X_0", "C * X_0"),
            ("C_1 * C_1 * X_0", "C * X_0"),
        ],
        ids=["used-outside", "used-once", "used-twice-inside"],
    )
    def test_label_used_elsewhere_does_not_fold(self, expr, expected):
        """A part folds unless a label in it is used outside it. (clause)"""
        assert _fout(expr) == _norm(expected)

    @pytest.mark.parametrize(
        "expr, expected, value",
        [
            ("C_1 * C * X_0 + C_1 * X_1", "C * X_0 + C_1 * X_1", 2.0),
            ("C_1 * 2 + X_0", "C_1 * 2 + X_0", 9.81),
        ],
        ids=["used-outside-folds", "alone-stays"],
    )
    def test_fixed_label_folds_like_a_number(self, expr, expected, value):
        """A fixed label is a value: it folds only beside a free constant. (clause)"""
        g = Constant(label="C_1", value=value, fixed=True)
        out = fold(Expression(_t(expr), _SL, [g]), mode="default")
        assert _tree(list(out.tokens)) == _norm(expected)
        assert out.free_constants == (g,)

    @pytest.mark.parametrize(
        "spec, mode, expected, keeps_spec",
        [
            ("fixed", "keep", "C_1 * C * X_0", True),
            ("fixed", "default", "C * X_0", False),
            ("free", "keep", "C_1 * C * X_0", True),
            (None, "keep", "C * X_0", False),
            ("free", "keep", "C_1 * C * X_0 + C * X_1", True),
        ],
        ids=["fixed-keep", "fixed-default", "free-keep", "no-spec-keep", "free-keep-other-label-folds"],
    )
    def test_modes_with_specs(self, spec, mode, expected, keeps_spec):
        """keep never folds a label with a spec; default does. (clause)"""
        specs = {
            "fixed": [Constant(label="C_1", value=2.0, fixed=True)],
            "free": [Constant(label="C_1", bounds=(0, 1))],
            None: [],
        }[spec]
        text = "C_1 * C * X_0 + C_2 * C * X_1" if "X_1" in expected else "C_1 * C * X_0"
        out = fold(Expression(_t(text), _SL, specs), mode=mode)
        assert _tree(list(out.tokens)) == _norm(expected)
        assert out.free_constants == (tuple(specs) if keeps_spec else ())

    @pytest.mark.parametrize("text", ["C * C * X_0", "X_0 +"], ids=["no-fold", "unparsed"])
    def test_mode_none_returns_input_as_given(self, text):
        """mode='none' returns the tokens as given, unparsed. (clause)"""
        # Detail decision (the "unparsed" row): mode='none' does not parse, so bad tokens pass through.
        assert list(fold(_t(text), _SL, mode="none").tokens) == _t(text)

    @pytest.mark.parametrize(
        "arg, library, expected, specs",
        [
            (_t("K * K * X_0"), _KL, "K * X_0", ()),
            (Expression(_t("K_1 * X_0 + K * K"), _KL, [_K1]), None, "K_1 * X_0 + K", (_K1,)),
        ],
        ids=["tokens-with-library", "expression-in-library"],
    )
    def test_folds_in_given_library(self, arg, library, expected, specs):
        """Folds to the library's constant symbol, in that library. (clause)"""
        out = fold(arg, library, mode="keep")
        assert _tree(list(out.tokens), _KL) == _norm(expected, _KL)
        assert out.symbol_library is _KL
        assert out.free_constants == specs

    @settings(max_examples=50, deadline=None)
    @given(labelled_infix_expressions(), st.sampled_from(["none", "default", "keep"]))
    def test_parameter_count_never_grows(self, expr, mode):
        """Folding never adds parameters. (implied)"""
        assert fold(expr, _SL, mode=mode).num_parameters <= Expression(expr, _SL).num_parameters

    @pytest.mark.parametrize(
        "call, error, match",
        [
            (lambda: fold("X_0", _SL), TypeError, "expr"),
            (lambda: fold(42, _SL), TypeError, "expr"),
            (lambda: fold(None, _SL), TypeError, "expr"),
            (lambda: fold(["X_0", "+"], _SL), ExpressionParseError, "missing operand"),
            (lambda: fold(_t("C * X_7"), _SL1), ExpressionParseError, "X_7"),
            (lambda: fold(_t("foo ( C )"), _SL1), ExpressionParseError, "foo"),
            (lambda: fold(["X_0"], _SL, mode="all"), ValueError, "^mode must"),
            (lambda: fold(["X_0"], _SL, mode=None), TypeError, "^mode must be a str"),
        ],
        ids=[
            "string",
            "int",
            "none",
            "unparseable",
            "unknown-variable",
            "unknown-function",
            "unknown-mode",
            "none-mode",
        ],
    )
    def test_fold_invalid_input_raises(self, call, error, match):
        """Invalid expr or mode raises the documented error. (clause)"""
        # The unknown-variable and unknown-function rows are regressions: such a symbol was folded
        # away like a number instead of raising.
        with pytest.raises(error, match=match):
            call()


class TestRules:
    @pytest.mark.parametrize(
        "exclude, match_limit",
        [([], 10_000), (["powers", "division"], 10_000), ([], None)],
        ids=["none", "two-groups", "no-match-limit"],
    )
    def test_rules_round_trip_through_json(self, exclude, match_limit):
        """to_dict gives rules_class, exclude and match_limit; from_dict rebuilds it. (clause)"""
        rules = DefaultRules(exclude=exclude, match_limit=match_limit)
        as_dict = rules.to_dict()
        assert as_dict == {
            "rules_class": "SRToolkit.utils.expression_simplifier.DefaultRules",
            "exclude": exclude,
            "match_limit": match_limit,
        }
        back = SimplificationRules.from_dict(json.loads(json.dumps(as_dict)))
        assert type(back) is DefaultRules
        assert back.to_dict() == as_dict

    @pytest.mark.parametrize(
        "make_rules, expected",
        [
            (_Tuned, "_Tuned(depth=2, name='x')"),
            (lambda: DefaultRules(exclude=["powers"]), "DefaultRules(exclude=['powers'], match_limit=10000)"),
        ],
        ids=["custom", "default-rules"],
    )
    def test_repr_lists_settings(self, make_rules, expected):
        """repr is ClassName(key=value, ...) without rules_class. (clause)"""
        assert repr(make_rules()) == expected

    def test_dict_without_match_limit_uses_default(self):
        """A dict saved before match_limit existed loads with the default. (regression)"""
        assert DefaultRules.from_dict({"exclude": []}).match_limit == 10_000

    @pytest.mark.parametrize(
        "match_limit, simplified", [(1, False), (10_000, True), (None, True)], ids=["1", "default", "none"]
    )
    def test_match_limit_skips_busy_rules(self, match_limit, simplified):
        """A rule with more matches than match_limit is skipped; None skips none. (clause)"""
        # commutativity has two matches here, and only it can bring the two products together
        expr = _t("X_0 * X_1 + X_1 * X_0")
        out = list(simplify(expr, _SL, rules=DefaultRules(match_limit=match_limit)).tokens)
        assert (_cost(out) < _cost(expr)) is simplified

    def test_one_step_applies_identities_after_division(self):
        """One step saturates the identities together with division. (clause)"""
        assert _out("X_0 / X_0 * X_1", max_iterations=1) == "X_1"

    def test_custom_rules_replace_default(self):
        """Custom rules are used instead of the default ones. (clause)"""
        assert _out("sin ( X_0 ) - sin ( X_0 )", rules=_OnlyCancel()) == "0"
        assert _out("X_0 * 1 + 0", rules=_OnlyCancel()) == _norm("X_0 * 1 + 0")

    def test_custom_rules_can_use_relations(self):
        """A custom rule may require no_const after RELATIONS. (clause)"""
        assert _out("X_0 - X_0", rules=_CancelWithoutConst()) == "0"
        assert _out("C_1 - C_1", rules=_CancelWithoutConst()) == _norm("C_1 - C_1")

    @pytest.mark.parametrize(
        "bounds, expected",
        [((0, 1), "X_0"), ((0, 2), "C_1 * X_0"), (None, "C_1 * X_0")],
        ids=["matching-bounds", "other-bounds", "no-spec"],
    )
    def test_custom_rules_see_spec_bounds(self, bounds, expected):
        """A leaf carries the bounds of its constant's spec. (clause)"""
        specs = [] if bounds is None else [Constant(label="C_1", bounds=bounds)]
        out = simplify(Expression(_t("C_1 * X_0"), _SL, specs), rules=_DropUnitBounded())
        assert _tree(list(out.tokens)) == _norm(expected)

    @pytest.mark.parametrize(
        "call, error, match",
        [
            (lambda: DefaultRules(exclude=["nope"]), ValueError, "nope"),
            (lambda: SimplificationRules.from_dict({}), KeyError, "rules_class"),
            (
                lambda: SimplificationRules.from_dict({"rules_class": "no.such.Module"}),
                ImportError,
                r"rules class 'no\.such\.Module'",
            ),
            (lambda: SimplificationRules.from_dict({"rules_class": "builtins.dict"}), TypeError, "dict"),
            (lambda: _OnlyCancel.from_dict({}), NotImplementedError, "from_dict"),
            (lambda: DefaultRules.from_dict({}), KeyError, "exclude"),
            (lambda: DefaultRules.from_dict({"exclude": ["nope"]}), ValueError, "nope"),
            (lambda: DefaultRules(match_limit=0), ValueError, "^match_limit must"),
            (lambda: DefaultRules(match_limit=-1), ValueError, "^match_limit must"),
            (lambda: DefaultRules(match_limit=1.5), ValueError, "^match_limit must"),
            (lambda: DefaultRules(match_limit=True), ValueError, "^match_limit must"),
        ],
        ids=[
            "unknown-group",
            "no-rules-class",
            "unimportable",
            "not-rules",
            "not-overridden",
            "no-exclude",
            "from-dict-unknown-group",
            "zero-match-limit",
            "negative-match-limit",
            "float-match-limit",
            "bool-match-limit",
        ],
    )
    def test_rules_invalid_raises(self, call, error, match):
        """Bad groups and bad dicts raise the documented error. (clause)"""
        with pytest.raises(error, match=match):
            call()
