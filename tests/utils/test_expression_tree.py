import warnings
from copy import copy

import pytest
from hypothesis import given
from hypothesis import strategies as st
from strategies import expression_trees

from SRToolkit.utils.expression_tree import (
    ExpressionParseError,
    Node,
    is_float,
    tokens_to_tree,
)
from SRToolkit.utils.symbol_library import SymbolLibrary


def leaf(symbol):
    return Node(symbol)


def op(symbol, left, right):
    return Node(symbol, left=left, right=right)


def fn(symbol, operand):
    return Node(symbol, left=operand)


X0, X1, X2 = leaf("X_0"), leaf("X_1"), leaf("X_2")


def prefix(tree):
    return tree.to_list(notation="prefix")


def recorded_warnings(call):
    """Run ``call`` with every warning recorded; return (result, warnings)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    return result, caught


@pytest.fixture
def sl():
    return SymbolLibrary.default_symbols(num_variables=3)


class TestExpressionParseError:
    def test_parse_error_is_a_value_error(self):
        """ExpressionParseError is a ValueError, so except ValueError works. (implied)"""
        assert issubclass(ExpressionParseError, ValueError)


class TestNode:
    def test_node_stores_symbol_and_children(self):
        """Node keeps symbol, left and right; a leaf has no children. (clause)"""
        a, b = Node("X_0"), Node("1")
        node = Node("+", left=a, right=b)
        assert (node.symbol, node.left, node.right) == ("+", a, b)
        assert Node("X_0").left is None and Node("X_0").right is None

    def test_node_children_are_keyword_only(self):
        """Positional children raise TypeError. (clause)"""
        with pytest.raises(TypeError):
            Node("+", Node("X_0"), Node("1"))


class TestNodeToList:
    @pytest.mark.parametrize(
        "tree, pre, post",
        [
            (op("-", op("-", X0, X1), X2), "- - X_0 X_1 X_2", "X_0 X_1 - X_2 -"),
            (op("-", X0, op("-", X1, X2)), "- X_0 - X_1 X_2", "X_0 X_1 X_2 - -"),
            (fn("^2", X0), "^2 X_0", "X_0 ^2"),
        ],
        ids=["left-nested", "right-nested", "postfix-fn"],
    )
    def test_to_list_prefix_and_postfix(self, tree, pre, post):
        """Prefix/postfix keep operand order and need no library. (clause)"""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert tree.to_list(notation="prefix") == pre.split()
            assert tree.to_list(notation="postfix") == post.split()

    @pytest.mark.parametrize(
        "tree, infix",
        [
            (op("+", X0, op("+", X1, X2)), "X_0 + ( X_1 + X_2 )"),
            (op("-", X0, op("-", X1, X2)), "X_0 - ( X_1 - X_2 )"),
            (op("*", op("+", X0, X1), X2), "( X_0 + X_1 ) * X_2"),
            (op("*", op("+", X0, op("*", X1, X2)), X2), "( X_0 + X_1 * X_2 ) * X_2"),
            (op("+", X0, op("*", X1, X2)), "X_0 + X_1 * X_2"),
            (op("/", X0, op("*", X1, X2)), "X_0 / ( X_1 * X_2 )"),
            (op("^", op("^", X0, X1), X2), "( X_0 ^ X_1 ) ^ X_2"),
            (op("^", X0, op("^", X1, X2)), "X_0 ^ ( X_1 ^ X_2 )"),
            (op("^", leaf("-2"), X0), "( -2 ) ^ X_0"),
            (fn("sin", op("+", X0, X1)), "sin ( X_0 + X_1 )"),
            (fn("^2", X0), "X_0 ^2"),
            (fn("^2", op("+", X0, X1)), "( X_0 + X_1 ) ^2"),
            (fn("^2", op("^", X0, X1)), "( X_0 ^ X_1 ) ^2"),
            (op("*", fn("u-", X0), X1), "u- ( X_0 ) * X_1"),
        ],
        ids=[
            "right-equal-add",
            "right-equal-sub",
            "left-lower",
            "left-lower-nested",
            "right-higher",
            "right-equal-div",
            "left-nested-power",
            "right-nested-power",
            "negative-base",
            "prefix-fn",
            "postfix-fn-leaf",
            "postfix-fn-sum",
            "postfix-fn-power",
            "prefix-fn-in-op",
        ],
    )
    def test_to_list_infix_writes_only_needed_brackets(self, sl, tree, infix):
        """Infix: only needed brackets, plus a ^ or negative base of ^. (clause)"""
        assert tree.to_list(sl) == infix.split()

    @pytest.mark.parametrize(
        "tree, infix",
        [
            (op("+", op("+", X0, X1), X2), "X_0 + X_1 + X_2"),
            (op("-", op("-", X0, X1), X2), "X_0 - X_1 - X_2"),
            (op("/", op("*", X0, X1), X2), "X_0 * X_1 / X_2"),
        ],
        ids=["add", "sub", "mul-div"],
    )
    def test_to_list_infix_omits_brackets_on_equal_precedence_left(self, sl, tree, infix):
        """An equal-precedence left operand is not bracketed. (clause)"""
        assert tree.to_list(sl) == infix.split()

    @given(tree=expression_trees(), notation=st.sampled_from(["infix", "prefix", "postfix"]))
    def test_to_list_round_trips_through_tokens_to_tree(self, tree, notation):
        """tokens_to_tree parses to_list output back into the same tree. (clause)"""
        library = SymbolLibrary.default_symbols(num_variables=2)
        tokens = tree.to_list(library, notation=notation)
        assert prefix(tokens_to_tree(tokens, library, notation=notation)) == prefix(tree)

    @pytest.mark.parametrize("activation", ["with", "set_default"])
    def test_to_list_uses_active_library(self, sl, activation):
        """None uses the active library, without a warning. (clause)"""
        tree = op("+", X0, op("*", X1, X2))
        if activation == "with":
            with sl:
                result, caught = recorded_warnings(tree.to_list)
        else:
            SymbolLibrary.set_default(sl)
            result, caught = recorded_warnings(tree.to_list)
        assert result == "X_0 + X_1 * X_2".split()
        assert not [w for w in caught if issubclass(w.category, UserWarning)]

    @pytest.mark.parametrize(
        "tree, infix",
        [
            (op("+", X0, op("*", X1, X2)), "X_0 + ( X_1 * X_2 )"),
            (op("+", op("*", X0, X1), X2), "( X_0 * X_1 ) + X_2"),
            (op("+", X0, leaf("1")), "X_0 + 1"),
            (fn("sin", X0), "sin ( X_0 )"),
            (fn("^2", X0), "( X_0 ) ^2"),
        ],
        ids=["right-compound", "left-compound", "leaves", "prefix-fn", "postfix-fn"],
    )
    def test_to_list_without_library_warns_and_brackets_compound_operands(self, tree, infix):
        """No library: UserWarning; compound operands, fn operands bracketed. (clause)"""
        with pytest.warns(UserWarning):
            assert tree.to_list() == infix.split()

    def test_to_list_warns_once_per_call(self):
        """Without a library, one call issues exactly one UserWarning. (implied)"""
        tree = op("+", X0, op("*", X1, fn("sin", X2)))
        _, caught = recorded_warnings(tree.to_list)
        assert len([w for w in caught if issubclass(w.category, UserWarning)]) == 1

    def test_to_list_infix_unknown_symbol_raises(self, sl):
        """Infix with a symbol not in the library raises. (clause)"""
        with pytest.raises(ExpressionParseError, match="foo"):
            op("+", X0, leaf("foo")).to_list(sl)

    def test_to_list_bad_notation_raises_value_error(self, sl):
        """An unknown notation raises ValueError naming it. (clause)"""
        with pytest.raises(ValueError, match="notation"):
            op("+", X0, X1).to_list(sl, notation="polish")

    def test_to_list_prefix_postfix_do_not_check_symbols(self):
        """Prefix/postfix write unknown symbols unchecked (accepted). (detail)"""
        tree = fn("foo", X0)
        assert tree.to_list(notation="prefix") == ["foo", "X_0"]
        assert tree.to_list(notation="postfix") == ["X_0", "foo"]


class TestNodeToLatex:
    @pytest.mark.parametrize(
        "tree, latex",
        [
            (op("+", X0, X1), r"$X_{0} + X_{1}$"),
            (fn("sin", X0), r"$\sin X_{0}$"),
            (op("/", X0, X1), r"$\frac{X_{0}}{X_{1}}$"),
            (fn("^2", X0), r"$X_{0}^2$"),
            (fn("u-", X0), r"$- X_{0}$"),
            (leaf("pi"), r"$\pi$"),
        ],
        ids=["op", "prefix-fn", "frac", "postfix-fn", "unary-minus", "literal"],
    )
    def test_to_latex_renders_symbols(self, sl, tree, latex):
        """Each symbol uses its latex_str; var/lit LaTeX is used as is. (clause)"""
        assert tree.to_latex(sl) == latex

    @pytest.mark.parametrize(
        "const, tree, latex",
        [
            ("C", leaf("C"), r"$C_{0}$"),
            ("C", leaf("C_5"), r"$C_{5}$"),
            ("C", op("+", leaf("C"), leaf("C")), r"$C_{0} + C_{1}$"),
            ("C", op("+", leaf("C"), leaf("C_0")), r"$C_{1} + C_{0}$"),
            ("C", op("+", op("+", leaf("C_1"), leaf("C")), leaf("C")), r"$C_{1} + C_{0} + C_{2}$"),
            ("C", op("+", op("+", leaf("C_1"), leaf("C")), leaf("C_1")), r"$C_{1} + C_{0} + C_{1}$"),
            ("K_a", op("+", leaf("K_a_0"), leaf("K_a")), r"${K_a}_{0} + {K_a}_{1}$"),
        ],
        ids=[
            "bare",
            "label",
            "two-bare",
            "bare-before-label",
            "bare-around-label",
            "repeated-label",
            "constant-name-with-underscore",
        ],
    )
    def test_to_latex_numbers_constants(self, const, tree, latex):
        """Labels keep their number; bare constants get the lowest free ones. (clause)"""
        library = SymbolLibrary.default_symbols(3, const_symbol=const)
        assert tree.to_latex(library) == latex

    @pytest.mark.parametrize(
        "tree, latex",
        [
            (op("*", op("+", X0, X1), X2), r"$(X_{0} + X_{1}) \cdot X_{2}$"),
            (op("-", X0, op("-", X1, X2)), r"$X_{0} - (X_{1} - X_{2})$"),
            (op("^", op("^", X0, X1), X2), r"$(X_{0}^{X_{1}})^{X_{2}}$"),
            (op("+", op("+", X0, X1), X2), r"$X_{0} + X_{1} + X_{2}$"),
            (op("/", op("+", X0, X1), op("-", X1, X2)), r"$\frac{X_{0} + X_{1}}{X_{1} - X_{2}}$"),
            (op("*", X0, fn("^2", X1)), r"$X_{0} \cdot X_{1}^2$"),
            (op("-", leaf("-2"), leaf("2")), r"$-2 - 2$"),
            (fn("sin", op("+", X0, X1)), r"$\sin (X_{0} + X_{1})$"),
            (fn("^2", fn("sin", X0)), r"$(\sin X_{0})^2$"),
            (fn("sin", leaf("-2")), r"$\sin (-2)$"),
            (fn("sin", leaf("2")), r"$\sin 2$"),
            (fn("sin", leaf("pi")), r"$\sin \pi$"),
            (fn("sin", leaf("C")), r"$\sin C_{0}$"),
            (fn("sqrt", op("+", X0, X1)), r"$\sqrt {X_{0} + X_{1}}$"),
            (op("^", leaf("-2"), X0), r"$(-2)^{X_{0}}$"),
            (op("-", X0, leaf("-2")), r"$X_{0} - (-2)$"),
            (op("^", fn("sin", X0), leaf("2")), r"$(\sin X_{0})^{2}$"),
            (op("^", fn("u-", X0), leaf("2")), r"$(- X_{0})^{2}$"),
            pytest.param(op("-", X0, fn("u-", X1)), r"$X_{0} - (- X_{1})$"),
        ],
        ids=[
            "left-lower",
            "right-equal",
            "left-nested-power",
            "left-equal",
            "inside-frac",
            "postfix-fn-operand",
            "only-right-negative",
            "fn-compound-operand",
            "fn-operand-of-postfix",
            "fn-negative-operand",
            "fn-number-operand",
            "fn-literal-operand",
            "fn-constant-operand",
            "fn-operand-in-braces",
            "negative-base",
            "negative-right-operand",
            "fn-base",
            "unary-minus-base",
            "unary-minus-right-operand",
        ],
    )
    def test_to_latex_brackets(self, sl, tree, latex):
        """Brackets as in infix to_list; fn operands, bases, negatives too. (clause)"""
        assert tree.to_latex(sl) == latex

    def test_to_latex_with_library_does_not_warn(self, sl):
        """An explicit library and no active one: no warning. (implied)"""
        _, caught = recorded_warnings(lambda: op("+", op("*", leaf("C"), X0), leaf("C_0")).to_latex(sl))
        assert caught == []

    def test_to_latex_uses_active_library(self, sl):
        """None uses the active library. (clause)"""
        with sl:
            assert op("+", leaf("1"), X0).to_latex() == r"$1 + X_{0}$"

    def test_to_latex_without_library_raises(self):
        """No library given or active raises RuntimeError. (clause)"""
        with pytest.raises(RuntimeError, match="SymbolLibrary"):
            op("+", leaf("1"), X0).to_latex()

    def test_to_latex_unknown_symbol_raises(self, sl):
        """A symbol not in the library raises ExpressionParseError. (clause)"""
        with pytest.raises(ExpressionParseError, match="foo"):
            op("+", X0, leaf("foo")).to_latex(sl)

    @pytest.mark.parametrize("number", ["1.5", "1e-3", "inf", "-2"])
    def test_to_latex_prints_numbers_verbatim(self, sl, number):
        """Numeric leaves are printed as written (accepted). (detail)"""
        assert leaf(number).to_latex(sl) == f"${number}$"


class TestNodeSize:
    @pytest.mark.parametrize(
        "tree, height, size",
        [
            (X0, 1, 1),
            (op("+", X0, leaf("1")), 2, 3),
            (fn("sin", op("+", X0, X1)), 3, 4),
            (op("+", X0, op("*", X1, fn("sin", X2))), 4, 6),
            (op("+", op("*", fn("sin", X2), X1), X0), 4, 6),
        ],
        ids=["leaf", "op", "fn-over-op", "right-deep", "left-deep"],
    )
    def test_height_and_len(self, tree, height, size):
        """Height is the longest root-leaf path; len counts all nodes. (clause)"""
        assert tree.height() == height
        assert len(tree) == size

    def test_height_and_len_of_a_deep_tree(self):
        """A tree deeper than Python's recursion limit has a height and a length. (regression)"""
        tree = Node("X_0")
        for _ in range(5000):
            tree = Node("+", left=tree, right=Node("C"))
        assert (tree.height(), len(tree)) == (5001, 10001)


class TestNodeStr:
    def test_str_joins_infix_tokens(self, sl):
        """str joins infix tokens: active library, else brackets all. (clause)"""
        tree = op("+", X0, op("*", X1, X2))
        with sl:
            assert str(tree) == "X_0+X_1*X_2"
        assert str(tree) == "X_0+(X_1*X_2)"

    def test_str_never_warns(self):
        """str issues no warning without a library. (clause)"""
        _, caught = recorded_warnings(lambda: str(op("+", X0, op("*", X1, X2))))
        assert caught == []


class TestNodeCopy:
    def test_copy_is_independent(self):
        """A copy has the same tokens; changing it leaves the original. (clause)"""
        original = op("+", leaf("X_0"), op("*", leaf("X_1"), leaf("X_2")))
        duplicate = copy(original)
        assert prefix(duplicate) == ["+", "X_0", "*", "X_1", "X_2"]
        duplicate.right.left.symbol = "C"
        duplicate.left = None
        assert prefix(original) == ["+", "X_0", "*", "X_1", "X_2"]


class TestIsFloat:
    @pytest.mark.parametrize(
        "element, expected",
        [
            ("1.5", True),
            (2, True),
            (1.0, True),
            ("1", True),
            ("-2", True),
            ("1e-3", True),
            ("inf", True),
            ("nan", True),
            ("X_0", False),
            ("C", False),
            ("", False),
            ("+", False),
        ],
        ids=[
            "str-float",
            "int",
            "float",
            "str-int",
            "negative",
            "exponent",
            "inf",
            "nan",
            "var",
            "const",
            "empty",
            "op",
        ],
    )
    def test_is_float(self, element, expected):
        """True exactly when float(element) succeeds. (clause)"""
        assert is_float(element) is expected

    @pytest.mark.parametrize(
        "element, expected",
        [(None, False), ([1.0], False), (1j, False), (True, True)],
        ids=["none", "list", "complex", "bool"],
    )
    def test_is_float_non_string_values(self, element, expected):
        """None, lists, complex give False; bool gives True (accepted). (detail)"""
        assert is_float(element) is expected


class TestTokensToTree:
    @pytest.mark.parametrize(
        "infix, pre",
        [
            ("X_0 + X_1 * X_2", "+ X_0 * X_1 X_2"),
            ("( X_0 + X_1 ) * X_2", "* + X_0 X_1 X_2"),
            ("X_0 - X_1 - X_2", "- - X_0 X_1 X_2"),
            ("X_0 ^ X_1 ^ X_2", "^ ^ X_0 X_1 X_2"),
            ("u- X_0 * X_1", "* u- X_0 X_1"),
            ("u- X_0 ^ 2", "^ u- X_0 2"),
            ("u- X_0 ^2", "u- ^2 X_0"),
            ("sin X_0 + X_1", "+ sin X_0 X_1"),
            ("sin ( X_0 ) ^2", "^2 sin X_0"),
            ("( X_0 + X_1 ) ^2", "^2 + X_0 X_1"),
            ("( ( X_0 ) )", "X_0"),
            ("1.5 * -2", "* 1.5 -2"),
            ("1e-3 + inf", "+ 1e-3 inf"),
            ("C + C_3", "+ C C_3"),
            ("2 * pi", "* 2 pi"),
        ],
        ids=[
            "precedence",
            "brackets",
            "left-assoc",
            "power-left-assoc",
            "prefix-fn-binds-tight",
            "prefix-fn-before-power",
            "postfix-fn-binds-tighter",
            "prefix-fn-no-brackets",
            "postfix-fn-on-call",
            "postfix-fn-on-group",
            "redundant-brackets",
            "negative-number",
            "exponent-and-inf",
            "constant-label",
            "literal-operand",
        ],
    )
    def test_infix_follows_conventions(self, sl, infix, pre):
        """Infix parses by the module-docstring conventions. (clause)"""
        assert prefix(tokens_to_tree(infix.split(), sl)) == pre.split()

    def test_function_fixity_follows_precedence_sign(self, sl):
        """Precedence 1 is prefix, 0 postfix, in parsing and writing. (boundary)"""
        sl.add_symbol("f", "fn", 1, "np.sin({})")
        sl.add_symbol("g", "fn", 0, "np.cos({})")
        assert prefix(tokens_to_tree(["f", "(", "X_0", ")"], sl)) == ["f", "X_0"]
        assert prefix(tokens_to_tree(["X_0", "g"], sl)) == ["g", "X_0"]
        assert fn("f", X0).to_list(sl) == ["f", "(", "X_0", ")"]
        assert fn("g", X0).to_list(sl) == ["X_0", "g"]
        # Binds more tightly than any binary operator, whatever its precedence value.
        assert prefix(tokens_to_tree(["f", "X_0", "*", "X_1"], sl)) == ["*", "f", "X_0", "X_1"]

    @pytest.mark.parametrize(
        "tokens, notation, pre",
        [
            ("( X_0 - X_1 ) - X_2", "infix", "- - X_0 X_1 X_2"),
            ("- - X_0 X_1 X_2", "prefix", "- - X_0 X_1 X_2"),
            ("X_0 X_1 - X_2 -", "postfix", "- - X_0 X_1 X_2"),
            ("sin X_0", "prefix", "sin X_0"),
            ("X_0 sin", "postfix", "sin X_0"),
            ("* pi X_0", "prefix", "* pi X_0"),
        ],
        ids=["infix", "prefix", "postfix", "prefix-fn", "postfix-fn", "literal"],
    )
    def test_notations_parse_to_same_tree(self, sl, tokens, notation, pre):
        """One expression in each notation parses to the same tree. (clause)"""
        assert prefix(tokens_to_tree(tokens.split(), sl, notation=notation)) == pre.split()

    def test_uses_active_library(self, sl):
        """None uses the active library. (clause)"""
        with sl:
            tree = tokens_to_tree(["X_0", "+", "X_1", "*", "X_2"])
        assert prefix(tree) == ["+", "X_0", "*", "X_1", "X_2"]

    def test_explicit_parameter_takes_precedence_over_context(self):
        """An explicit library beats the active one. (clause)"""
        context_sl = SymbolLibrary.default_symbols(num_variables=1)
        explicit_sl = SymbolLibrary.default_symbols(num_variables=3)
        with context_sl:
            tree = tokens_to_tree(["X_0", "+", "X_2"], explicit_sl)
        assert prefix(tree) == ["+", "X_0", "X_2"]

    def test_tokens_to_tree_no_active_context_raises(self):
        """No library given or active raises RuntimeError. (clause)"""
        with pytest.raises(RuntimeError, match="No active SymbolLibrary"):
            tokens_to_tree(["X_0", "+", "1"])

    @pytest.mark.parametrize(
        "tokens, notation",
        [
            (["X_0", "+", "sin", "(", "X_1", ")"], "infix"),
            (["+", "X_0", "sin", "X_1"], "prefix"),
            (["X_0", "X_1", "sin", "+"], "postfix"),
        ],
        ids=["infix", "prefix", "postfix"],
    )
    def test_tokens_not_mutated(self, sl, tokens, notation):
        """The input token list is left unchanged. (implied)"""
        before = list(tokens)
        tokens_to_tree(tokens, sl, notation=notation)
        assert tokens == before

    @pytest.mark.parametrize(
        "tokens, match",
        [
            ("X_0+1", "^tokens must be a list of token strings, got str"),
            (("X_0", "+", "1"), "^tokens must be a list of token strings, got tuple"),
            (["X_0", "+", 1.5], r"^tokens must .* \(float\)\. Write numbers as strings, e\.g\. '1\.5'"),
            (["X_0", "+", 2], r"Write numbers as strings, e\.g\. '2'"),
            (["X_0", "*", None], r"contains None \(NoneType\)\.$"),
        ],
        ids=["string", "tuple", "float-token", "int-token", "none-token"],
    )
    def test_non_string_tokens_raise_type_error(self, sl, tokens, match):
        """Non-list or non-string tokens raise TypeError. (clause, detail)"""
        with pytest.raises(TypeError, match=match):
            tokens_to_tree(tokens, sl)

    @pytest.mark.parametrize(
        "tokens, notation, match",
        [
            ("X_0 + foo", "infix", "foo"),
            ("X_0 +", "infix", "missing operand at the end"),
            ("X_0 X_1", "infix", "cannot follow an operand"),
            ("( X_0", "infix", "unclosed"),
            ("X_0 )", "infix", "unmatched"),
            ("( )", "infix", "missing operand before"),
            ("", "infix", "the expression is empty"),
            pytest.param("", "prefix", "the expression is empty"),
            ("", "postfix", None),
            ("+ X_0", "prefix", "missing an operand"),
            ("+ X_0 X_1 X_2", "prefix", None),
            pytest.param("X_0 X_1 X_2 +", "postfix", "operands left over"),
            ("X_0 + nan", "infix", "'nan' is not a number"),
            ("+ X_0 nan", "prefix", "'nan' is not a number"),
            ("X_0 nan +", "postfix", "'nan' is not a number"),
            ("X_0 ( X_1 )", "infix", "cannot follow an operand"),
            ("^2 X_0", "infix", "missing an operand"),
            ("X_0 sin X_1", "infix", "cannot follow an operand"),
            ("* X_0", "infix", "missing an operand"),
            ("sin", "prefix", "missing an operand"),
            ("+ X_0 foo", "prefix", "foo"),
            ("X_0 + X_1 )", "infix", "unmatched"),
        ],
        ids=[
            "unknown-token",
            "missing-operand",
            "adjacent-operands",
            "unclosed-bracket",
            "unopened-bracket",
            "empty-brackets",
            "empty-infix",
            "empty-prefix",
            "empty-postfix",
            "prefix-missing-operand",
            "prefix-leftover",
            "postfix-leftover",
            "nan-infix",
            "nan-prefix",
            "nan-postfix",
            "bracket-after-operand",
            "postfix-fn-without-operand",
            "prefix-fn-after-operand",
            "operator-without-left-operand",
            "prefix-fn-without-operand",
            "prefix-unknown-token",
            "unopened-bracket-after-operator",
        ],
    )
    def test_malformed_tokens_raise_parse_error(self, sl, tokens, notation, match):
        """Malformed tokens raise ExpressionParseError naming the problem. (detail)"""
        with pytest.raises(ExpressionParseError, match=match):
            tokens_to_tree(tokens.split(), sl, notation=notation)

    def test_bad_notation_raises_value_error(self, sl):
        """An unknown notation raises ValueError naming it. (clause)"""
        with pytest.raises(ValueError, match="notation"):
            tokens_to_tree(["X_0"], sl, notation="polish")
