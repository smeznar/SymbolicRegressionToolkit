"""Spec tests for SRToolkit.utils.partial_expression, and the parts of expression_constraints that use it.

Expected values are worked out by hand from the drawn trees, or come from ``Node`` on finished trees.
"""

import pickle

import pytest
from hypothesis import given
from hypothesis import strategies as st
from strategies import expression_trees

from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_constraints import (
    ExpressionConstraint,
    allowed_symbols,
)
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.partial_expression import PartialExpression
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import CheckResult

LIB = SymbolLibrary.default_symbols(2)


def partial(text, notation="infix"):
    return PartialExpression.from_list(text.split(), LIB, notation)


def constants(symbol, operands):
    return (symbol == "C") + sum(operands)


class TestBuilding:
    def test_new_one_is_a_single_hole(self):
        """A new partial expression is one hole. (clause)"""
        new = PartialExpression(LIB)
        assert (str(new), new.num_holes, new.min_size, new.min_height) == ("?", 1, 1, 1)

    def test_uses_the_active_library(self):
        """Without a library, the active one is used. (clause)"""
        library = SymbolLibrary.default_symbols(3)
        with library:
            assert PartialExpression().symbol_library is library

    def test_library_with_the_hole_symbol_is_rejected(self):
        """A symbol "?" could not be told from a hole. (clause)"""
        library = SymbolLibrary.default_symbols(1)
        library.add_symbol("?", "fn", 5, "np.abs({})")
        for build in (lambda: PartialExpression(library), lambda: PartialExpression.from_list(["X_0"], library)):
            with pytest.raises(ValueError, match="stands for a hole"):
                build()

    @pytest.mark.parametrize(
        ("symbol", "expected"),
        [("X_1", "?+X_1*?"), ("sin", "?+sin(?)*?"), ("-", "?+(?-?)*?"), ("C_3", "?+C_3*?")],
        ids=["leaf", "function", "operator", "labelled-constant"],
    )
    def test_fill_middle_hole(self, symbol, expected):
        """Operands of the new symbol become holes where it was put. (clause)"""
        assert str(partial("? + ? * ?").fill(symbol, 1)) == expected

    def test_operands_are_numbered_from_the_filled_hole(self):
        """After filling hole 1 with an operator, 1 and 2 are its operands. (clause)"""
        filled = partial("? + ? * ?").fill("-", 1)
        assert str(filled.fill("X_0", 1).fill("X_1", 1).fill("2", 1)) == "?+(X_0-X_1)*2"

    def test_fill_leaves_the_original_unchanged(self):
        """One partial expression can be continued in several ways. (clause)"""
        start = partial("C + ?")
        assert [str(start.fill(s)) for s in ("C", "X_0")] == ["C+C", "C+X_0"]
        assert (str(start), start.count("C")) == ("C+?", 1)

    @pytest.mark.parametrize("symbol", ["(", "?", "unknown", "nan"])
    def test_fill_rejects_unknown_symbols(self, symbol):
        """Brackets, holes and unknown names are not symbols. (clause)"""
        with pytest.raises(ValueError, match="neither a symbol"):
            partial("?").fill(symbol)

    @pytest.mark.parametrize("hole", [-1, 2])
    def test_missing_hole_raises(self, hole):
        """Holes are 0 to num_holes - 1. (boundary)"""
        tree = partial("? + ?")
        for call in (lambda: tree.fill("C", hole), lambda: tree.ancestors(hole), lambda: tree.sibling(hole)):
            with pytest.raises(IndexError, match=f"no hole {hole}"):
                call()

    @pytest.mark.parametrize(
        ("text", "notation", "expected"),
        [
            ("+ * C", "prefix", "C*?+?"),
            ("- ? X_0", "prefix", "?-X_0"),
            ("+ + ? ? C", "prefix", "?+?+C"),
            ("", "prefix", "?"),
            ("? X_0 -", "postfix", "?-X_0"),
            ("( ? + C ) * ?", "infix", "(?+C)*?"),
        ],
        ids=["stops-early", "explicit-hole", "several-holes", "empty", "postfix", "infix"],
    )
    def test_from_list(self, text, notation, expected):
        """Prefix may stop early; every notation takes explicit holes. (clause)"""
        assert str(partial(text, notation)) == expected

    @pytest.mark.parametrize(
        ("text", "notation"),
        [("X_0 +", "infix"), ("X_0 C", "postfix"), ("+ C C C", "prefix"), ("unknown", "prefix"), ("", "infix")],
        ids=["infix-unfinished", "postfix-unfinished", "left-over", "unknown", "empty-infix"],
    )
    def test_from_list_rejects_malformed_tokens(self, text, notation):
        """Tokens without one clear tree raise. (clause)"""
        with pytest.raises(ExpressionParseError):
            partial(text, notation)

    @pytest.mark.parametrize(
        ("notation", "expected"),
        [("prefix", "* - ? C sin ?"), ("postfix", "? C - ? sin *")],
        ids=["prefix", "postfix"],
    )
    def test_to_list_with_holes(self, notation, expected):
        """Holes are written as "?" where they stand in the notation. (clause)"""
        assert partial("( ? - C ) * sin ( ? )").to_list(notation) == expected.split()

    @given(expression_trees(), st.sampled_from(["infix", "prefix", "postfix"]))
    def test_finished_expressions_match_their_tree(self, tree, notation):
        """Sizes, tokens and expression agree with Node in every notation. (property)"""
        built = PartialExpression.from_list(tree.to_list(LIB, notation), LIB, notation)
        assert (built.num_holes, built.min_size, built.min_height) == (0, len(tree), tree.height())
        assert built.to_list(notation) == tree.to_list(LIB, notation)
        assert built.to_expression() == Expression.from_tree(tree, LIB)

    def test_to_expression_takes_constant_specs(self):
        """Specs of labelled constants are passed on. (clause)"""
        spec = Constant("C_1", value=2.0)
        built = partial("C_1 + X_0").to_expression([spec])
        assert built.free_constants == (spec,)
        assert built.symbol_library is LIB

    def test_to_expression_needs_a_finished_expression(self):
        """Holes left raise. (clause)"""
        with pytest.raises(ValueError, match="not finished"):
            partial("C + ?").to_expression()

    @pytest.mark.parametrize(
        ("call", "error", "argument"),
        [
            (lambda: PartialExpression.from_list("X_0", LIB), TypeError, "tokens"),
            (lambda: PartialExpression.from_list([1], LIB), TypeError, "tokens"),
            (lambda: PartialExpression.from_list(["X_0"], LIB, notation="foo"), ValueError, "notation"),
            (lambda: partial("X_0").to_list("foo"), ValueError, "notation"),
            (lambda: partial("C + X_0").to_expression([Constant("C_1", value=2.0)]), ValueError, "free_constants"),
        ],
        ids=["string-tokens", "non-string-token", "from_list-notation", "to_list-notation", "unknown-constant"],
    )
    def test_invalid_arguments_raise(self, call, error, argument):
        """The error names the argument that is wrong. (clause)"""
        with pytest.raises(error, match=argument):
            call()


class TestReading:
    def test_sizes_count_a_hole_as_a_leaf(self):
        """min_size and min_height complete every hole with one leaf. (clause)"""
        tree = partial("sin ( ? ) + ?")
        assert (tree.num_holes, tree.min_size, tree.min_height) == (2, 4, 3)

    def test_count(self):
        """A group is counted together, each symbol once; labels are separate. (clause)"""
        tree = partial("C + C_1 * ( X_0 + ? )")
        assert [tree.count(s) for s in ("C", "+", ["C", "C_1"], ["+", "+"], "sin")] == [1, 2, 2, 2, 0]

    def test_counts(self):
        """Every symbol that occurs is listed, holes are not, and it is read-only. (clause)"""
        counts = PartialExpression.from_list(["C", "+", "C_1", "+", "?"]).counts
        assert counts == {"+": 2, "C": 1, "C_1": 1}
        with pytest.raises(TypeError):
            counts["C"] = 5

    def test_ancestors_and_sibling(self):
        """Every hole knows the symbols above it and its other operand. (clause)"""
        tree = partial("( X_0 * ? ) + sin ( ? - ? )")
        assert [tree.ancestors(h) for h in range(3)] == [("+", "*"), ("+", "sin", "-"), ("+", "sin", "-")]
        assert [tree.sibling(h) for h in range(3)] == ["X_0", None, None]
        assert (partial("? - cos ( C )").sibling(), partial("sin ( ? )").sibling()) == ("cos", None)
        assert (partial("?").ancestors(), partial("?").sibling()) == ((), None)


class TestAggregate:
    def test_operands_come_from_left_to_right(self):
        """combine gets the operands in order, () for a leaf, and hole for a hole. (clause)"""
        tree = partial("( C - ? ) / sin ( X_0 )")
        assert tree.aggregate(lambda s, c: (s, *c), "?") == ("/", ("-", ("C",), "?"), ("sin", ("X_0",)))
        assert partial("?").aggregate(constants, 7) == 7

    def test_only_the_new_node_and_those_above_it_are_computed(self):
        """After fill, the rest is remembered. (clause)"""
        calls = []

        def combine(symbol, children):
            calls.append(symbol)
            return constants(symbol, children)

        tree = partial("C * X_0 + sin ( ? )")
        assert tree.aggregate(combine, 0) == 1
        calls.clear()
        filled = tree.fill("C")
        assert (filled.aggregate(combine, 0), calls) == (2, ["C", "sin", "+"])
        calls.clear()
        assert (filled.aggregate(combine, 0), tree.aggregate(combine, 0), calls) == (2, 1, [])

    def test_functions_and_hole_values_do_not_mix(self):
        """Values are kept per function and hole value. (clause)"""

        class Counter:
            def __init__(self, symbol):
                self.symbol = symbol

            def count(self, symbol, children):
                return (symbol == self.symbol) + sum(children)

        tree, a, b = partial("C + C * ?"), Counter("C"), Counter("+")
        assert [tree.aggregate(a.count, 0), tree.aggregate(b.count, 0), tree.aggregate(a.count, 10)] == [2, 1, 12]

    def test_can_be_pickled_after_a_lambda(self):
        """Remembered results are left out, as they can belong to a function that cannot be pickled. (regression)"""
        tree = partial("sin ( ? ) + C")
        tree.aggregate(lambda symbol, operands: 0, 0)
        loaded = pickle.loads(pickle.dumps(tree))
        assert (str(loaded), loaded.num_holes) == ("sin(?)+C", 1)
        assert loaded.aggregate(lambda symbol, operands: 1 + sum(operands), 0) == 3


# ── allowed_symbols ──────────────────────────────────────────────────────────────────────────


class _MaxCount(ExpressionConstraint):
    """At most ``limit`` occurrences of ``symbol``."""

    def __init__(self, symbol, limit):
        self.symbol, self.limit = symbol, limit

    def partial_check(self, partial):
        return CheckResult(passed=partial.count(self.symbol) <= self.limit)


class _OnlyPreCheck(ExpressionConstraint):
    def pre_check(self, expr):
        return CheckResult(passed=False)


SMALL = SymbolLibrary.from_symbol_list(["+", "sin", "C"], num_variables=2)


class TestAllowedSymbols:
    def test_intersects_the_constraints(self):
        """A symbol must be allowed by all; no partial_check allows everything. (clause)"""
        tree = PartialExpression.from_list(["C", "+", "?"], SMALL)
        assert allowed_symbols([], tree) == allowed_symbols([_OnlyPreCheck()], tree) == set(SMALL)
        assert allowed_symbols([_MaxCount("C", 1), _MaxCount("+", 1)], tree) == {"sin", "X_0", "X_1"}
        # C+? fails already, whatever follows; on a single hole, each constraint excludes one symbol.
        assert allowed_symbols([_MaxCount("C", 0)], tree) == set()
        assert allowed_symbols([_MaxCount(s, 0) for s in SMALL], PartialExpression(SMALL)) == set()

    def test_base_partial_check_is_not_implemented(self):
        """Without an override the check passes and says so. (clause)"""
        result = _OnlyPreCheck().partial_check(PartialExpression(SMALL))
        assert (result.passed, result.implemented) == (True, False)

    @pytest.mark.parametrize("text, hole", [("X_0 + C", 0), ("X_0 + ?", 1), ("X_0 + ?", -1)])
    def test_allowed_symbols_missing_hole_raises(self, text, hole):
        """A hole that does not exist is an error, also without constraints. (regression)"""
        with pytest.raises(IndexError, match=f"no hole {hole}"):
            allowed_symbols([], partial(text), hole)
