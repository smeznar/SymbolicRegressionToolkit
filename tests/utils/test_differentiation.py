"""Spec tests for SRToolkit.utils.differentiation."""

import re

import numpy as np
import pytest

from SRToolkit.utils import Constant, Expression, SymbolLibrary, compile_expr, differentiate
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.types import FN_PREFIX, LEAF, OP_ADDITIVE, OP_MULTIPLICATIVE

SL = SymbolLibrary.default_symbols(2)
WITH_RULE = [t for t in SL if "derivative" in SL[t].extras]


def _with_symbol(library, token, symbol_type, precedence, python_str, rule=None):
    """A copy of the library with a symbol added, whose derivative rule is a string."""
    library = SymbolLibrary.from_dict(library.to_dict())
    extras = None if rule is None else {"derivative": rule.split()}
    library.add_symbol(token, symbol_type, precedence, python_str, extras=extras)
    return library


def evaluate(expr, X, constants):
    """Values of an expression, compiled from its tokens, whose constants are given by label."""
    f = compile_expr(list(expr.tokens), expr.symbol_library)
    return f(X, [constants[label] for label in expr.parameter_labels])


@pytest.mark.parametrize("token", WITH_RULE)
def test_matches_finite_differences(token):
    """First and second derivatives match finite differences. (clause)"""
    # Both operands depend on everything and stay in (0, 1), where every symbol is smooth.
    a, b = "( C_0 * X_0 * X_1 + 0.1 )".split(), "( X_0 / ( X_1 + C_1 ) + 0.2 )".split()
    if SL[token].type == "op":
        tokens = [*a, token, *b]
    else:
        inner = ["(", *a, "*", *b, ")"]
        tokens = [token, *inner] if SL[token].precedence > 0 else [*inner, token]
    expr = Expression(tokens, SL)
    X, constants, h = np.random.default_rng(0).uniform(0.2, 0.9, (50, 2)), {"C_0": 0.9, "C_1": 2.0}, 1e-6
    names = ["X_0", "X_1", "C_0", "C_1"]

    def numeric(f, name):
        def shifted(step):
            if name in constants:
                return evaluate(f, X, {**constants, name: constants[name] + step})
            return evaluate(f, X + step * (np.arange(2) == int(name[-1])), constants)

        return (shifted(h) - shifted(-h)) / (2 * h)

    # The first four are first derivatives; the second four are their derivatives by X_0, checked against
    # finite differences of the derivative by X_0.
    derivatives = differentiate(expr, [*names, *(["X_0", name] for name in names)])
    for name, first, second in zip(names, derivatives[:4], derivatives[4:]):
        np.testing.assert_allclose(evaluate(first, X, constants), numeric(expr, name), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(evaluate(second, X, constants), numeric(derivatives[0], name), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "tokens, wrt, expected",
    [
        ("X_0", "X_1", "0"),
        ("X_0 ^ 2", "X_0", "2*X_0^(2-1)"),  # no ln(X_0): stays defined for negative X_0
        ("X_0 / C", "X_0", "1/C_0"),
        ("X_1 - X_0", "X_0", "u-(1)"),
        ("floor ( X_1 ) * X_0", "X_0", "floor(X_1)"),  # floor has no rule, and needs none here
        ("C + C_1 * X_0 + C * X_0 * X_1", "X_0", "C_1+C_2*X_1"),  # the bare ones are C_0 and C_2
        ("0 ^ X_0", "X_0", "0^X_0*ln(0)"),  # only 0 - b becomes u- b
    ],
    ids=["zero", "power", "over-constant", "minus", "floor-without-rule", "bare-constants", "zero-base"],
)
def test_result_form(tokens, wrt, expected):
    """No 0 terms or factors of 1; bare constants get free labels. (clause)"""
    assert str(differentiate(tokens.split(), wrt, SL)) == expected


def test_list_of_wrt():
    """One derivative per entry; a list entry is a higher one. (clause)"""
    wrt = ["X_1", "X_0", ["X_0"], ["X_0", "X_1"], ["X_0", "X_0"]]
    assert [str(d) for d in differentiate("X_0 * X_1".split(), wrt, SL)] == ["X_0", "X_1", "X_1", "1", "0"]
    # C_1 is a constant of the expression, also when the first derivative no longer contains it.
    assert [str(d) for d in differentiate("C * X_0 + C".split(), [["X_0", "C_1"]], SL)] == ["0"]
    assert differentiate(["X_0"], [], SL) == []
    (third,) = differentiate("C * X_0 ^ 3".split(), [["C_0", "X_0", "X_0"]], SL)
    np.testing.assert_allclose(evaluate(third, np.array([[-2.0, 0.0], [3.0, 0.0]]), {}), [-12.0, 18.0])  # 6*X_0


@pytest.mark.parametrize(
    "make_library, tokens, wrt, expected",
    [
        (lambda: _with_symbol(SL, "C_0", "lit", LEAF, "3.0"), "C * X_0", "X_0", "C_1"),
        (lambda: SymbolLibrary.default_symbols(2, const_symbol="K"), "K * X_0", "X_0", "K_0"),
        (lambda: _with_symbol(SL, "v", "var", LEAF, None), "C * v", "v", "C_0"),
    ],
    ids=["label-is-a-symbol", "renamed-constant", "variable-name"],
)
def test_labels_and_variables_follow_the_library(make_library, tokens, wrt, expected):
    """New labels and variable names come from the library. (implied)"""
    assert str(differentiate(tokens.split(), wrt, make_library())) == expected


def test_remaining_constants_keep_their_specs():
    """The constants left in a derivative keep their specs. (clause)"""
    fixed, bounded = Constant(label="C_0", value=2.0, fixed=True), Constant(label="C_1", bounds=(0.0, 5.0))
    expr = Expression("sin ( C_0 * X_0 ) + C_1".split(), SL, [fixed, bounded])
    by_variable, by_constant = differentiate(expr, ["X_0", "C_0"])
    assert (str(by_variable), by_variable.free_constants) == ("cos(C_0*X_0)*C_0", (fixed,))
    assert (str(by_constant), by_constant.free_constants) == ("cos(C_0*X_0)*X_0", (fixed,))
    expr = Expression("C_0 * X_0 + C_1 * X_0 * X_1".split(), SL, [fixed, bounded])
    (mixed,) = differentiate(expr, [["X_0", "X_1"]])
    assert (str(mixed), mixed.free_constants) == ("C_1", (bounded,))


@pytest.mark.parametrize(
    "make_expr, active, given, used",
    [
        (lambda a: Expression(["f", "(", "X_0", ")"], a), "B", None, "A"),
        (lambda a: ["f", "(", "X_0", ")"], "B", None, "B"),
        (lambda a: Expression(["f", "(", "X_0", ")"], a), "A", "B", "B"),
    ],
    ids=["expression-library", "active-for-tokens", "given-wins"],
)
def test_library_used(make_expr, active, given, used):
    """The given library, else the expression's, else the active one. (clause)"""
    libraries = {
        "A": _with_symbol(SL, "f", "fn", FN_PREFIX, "({}) ** 2", "2 * {0} * d{0}"),
        "B": _with_symbol(SL, "f", "fn", FN_PREFIX, "({}) ** 3", "3 * {0} ^2 * d{0}"),
    }
    with libraries[active]:
        derivative = differentiate(make_expr(libraries["A"]), "X_0", libraries.get(given))
    assert str(derivative) == {"A": "2*X_0", "B": "3*X_0^2"}[used]
    assert derivative.symbol_library is libraries[used]


def test_input_is_not_changed():
    """The expression stays as it was, so a second call agrees. (implied)"""
    tokens, wrt = "C * sin ( X_0 ) + C".split(), ["X_0", "C_0", ["X_0", "X_0"]]
    expr = Expression(tokens, SL)
    tree = expr.tree
    first = differentiate(expr, wrt)
    assert tree.to_list(SL) == tokens
    assert differentiate(expr, wrt) == first


def test_missing_symbols_are_added_to_a_copy():
    """Symbols only the result needs are added, to a copy. (clause)"""
    library = SymbolLibrary(["*", "sin", "^"], num_variables=1)
    before = library.to_dict()
    first, second = differentiate(["sin", "(", "X_0", ")"], ["X_0", ["X_0", "X_0"]], library)
    assert set(first.symbol_library) - set(library) == {"cos"}
    assert set(second.symbol_library) - set(library) == {"u-"}  # not cos, which only the first derivative needs
    assert library.to_dict() == before


def test_extend_library_false_adds_nothing():
    """extend_library=False raises if the result needs a new symbol. (clause)"""
    library = SymbolLibrary(["*", "sin", "^"], num_variables=1)
    with pytest.raises(ValueError, match="cos"):
        differentiate(["sin", "(", "X_0", ")"], "X_0", library, extend_library=False)
    # Only the symbols of the result count, not all those of the rules (+ is in the rule of *).
    assert differentiate(["X_0", "*", "3"], "X_0", library, extend_library=False).symbol_library is library
    # The same for a higher derivative: the first one needs cos, the second does not.
    library = SymbolLibrary(["*", "sin", "u-"], num_variables=1)
    (second,) = differentiate(["sin", "(", "X_0", ")"], [["X_0", "X_0"]], library, extend_library=False)
    assert str(second) == "u-(sin(X_0))"
    assert second.symbol_library is library


@pytest.mark.parametrize(
    "symbols, tokens, names, expected",
    [
        (
            [("f", "fn", FN_PREFIX, "np.log1p(np.exp({}))", "d{0} / ( 1 + exp ( u- ( {0} ) ) )")],
            "f ( 2 * X_0 )",
            ["X_0"],
            lambda x, y: 2 / (1 + np.exp(-2 * x)),
        ),
        (
            [
                ("f", "fn", FN_PREFIX, "np.sinh({})", "g ( {0} ) * d{0}"),
                ("g", "fn", FN_PREFIX, "np.cosh({})", "f ( {0} ) * d{0}"),
            ],
            "f ( 2 * X_0 )",
            ["X_0", "X_0"],
            lambda x, y: 4 * np.sinh(2 * x),
        ),
        (
            [
                ("cos", "fn", FN_PREFIX, "np.cosh({})"),
                ("f", "fn", FN_PREFIX, "np.sinh({})", "cos ( {0} ) * d{0}"),
            ],
            "f ( X_0 )",
            ["X_0"],
            lambda x, y: np.cosh(x),
        ),
        (
            [("r", "op", OP_MULTIPLICATIVE, "({1}) / ({0})", "d{1} / {0} - {1} * d{0} / {0} ^ 2")],
            "X_0 r X_1",
            ["X_0"],
            lambda x, y: -y / x**2,
        ),
        (
            # + binds tighter than *, so the rule is 2 * ( {0} + 1 ) * d{0}.
            [
                ("+", "op", OP_MULTIPLICATIVE + 1, "{} + {}"),
                ("f", "fn", FN_PREFIX, "(({}) + 1) ** 2", "2 * {0} + 1 * d{0}"),
            ],
            "f ( X_0 )",
            ["X_0"],
            lambda x, y: 2 * x + 2,
        ),
        (
            [("-", "op", OP_ADDITIVE, "2 * (({}) - ({}))", "d{0} - d{1}")],
            "3 - X_0",
            ["X_0"],
            lambda x, y: np.full(2, -2.0),
        ),
    ],
    ids=["adds-predefined", "other-custom", "redefined-symbol", "operand-order", "own-precedence", "own-minus"],
)
def test_custom_rule(symbols, tokens, names, expected):
    """Own rules are read in the user's library, precedences too. (clause)"""
    library = SymbolLibrary(["*", "+"], num_variables=2)
    for symbol in symbols:
        library = _with_symbol(library, *symbol)
    (derivative,) = differentiate(tokens.split(), [names], library)
    X = np.array([[-1.0, 2.0], [0.5, 3.0]])
    np.testing.assert_allclose(evaluate(derivative, X, {}), expected(X[:, 0], X[:, 1]))


def test_uses_the_properties_of_custom_operators():
    """Identity and absorbing number of custom operators are used. (clause)"""
    library = SymbolLibrary(num_variables=2)
    library.add_symbol(
        "plus", "op", OP_ADDITIVE, "{} + {}", extras={"derivative": "d{0} plus d{1}".split(), "identity": 0}
    )
    rule = "( d{0} times {1} ) plus ( {0} times d{1} )".split()
    extras = {"derivative": rule, "identity": 1, "absorbing": 0}
    library.add_symbol("times", "op", OP_ADDITIVE + 1, "{} * {}", extras=extras)
    assert str(differentiate("X_0 times X_1 plus X_1".split(), "X_0", library)) == "X_1"


@pytest.mark.parametrize(
    "token, rule",
    [("f", None), ("f", "X_0"), ("f", "C"), ("f", "{0} +"), ("f", "nope ( {0} )"), ("floor", None)],
    ids=["no-rule", "variable", "free-constant", "does-not-parse", "unknown-symbol", "floor"],
)
def test_missing_or_unusable_rule_raises(token, rule):
    """The message names the symbol without a usable rule. (clause)"""
    library = _with_symbol(SL, "f", "fn", FN_PREFIX, "np.log1p(np.exp({}))", rule)
    with pytest.raises(ValueError, match=f"'{token}'"):
        differentiate([token, "(", "X_0", ")"], "X_0", library)


def _redefined_library():
    """``ln`` and ``+`` are redefined with their own rules, ``cos`` without one."""
    library = _with_symbol(SymbolLibrary.default_symbols(1), "ln", "fn", FN_PREFIX, "np.log(np.abs({}))", "d{0} / {0}")
    library = _with_symbol(library, "+", "op", OP_ADDITIVE, "2 * (({}) + ({}))", "d{0} + d{1}")
    return _with_symbol(library, "cos", "fn", FN_PREFIX, "np.cosh({})")


@pytest.mark.parametrize(
    "tokens, names, redefined",
    [
        ("sin ( X_0 )", ["X_0"], "cos"),
        ("2 ^ X_0", ["X_0"], "ln"),
        ("2 ^ ln ( X_0 )", ["X_0"], "ln"),  # the rule of ^ needs the predefined ln, not the one in the expression
        ("X_0 * X_0", ["X_0"], "+"),
    ],
    ids=["cos", "ln", "ln-also-in-expression", "plus"],
)
def test_needed_redefined_symbol_raises(tokens, names, redefined):
    """A predefined rule cannot use a redefined symbol. (clause)"""
    with pytest.raises(ValueError, match=re.escape(f"'{redefined}'")):
        differentiate(tokens.split(), [names], _redefined_library())


@pytest.mark.parametrize(
    "wrt",
    ["C", "X_9", "sin", ["X_0", "C"], [["X_0", "C"]]],
    ids=["bare-constant", "unknown-variable", "function", "in-list", "in-nested-list"],
)
def test_invalid_wrt_raises(wrt):
    """wrt must name a variable or a labelled constant of expr. (clause)"""
    with pytest.raises(ValueError, match="wrt"):
        differentiate(["C", "*", "X_0"], wrt, SL)


@pytest.mark.parametrize(
    "expr, error, match",
    [
        ("X_0", TypeError, "expr"),
        (None, TypeError, "expr"),
        (["X_0", "+"], ExpressionParseError, "missing operand"),
    ],
    ids=["string", "none", "does-not-parse"],
)
def test_invalid_expr_raises(expr, error, match):
    """expr must be an expression that can be parsed. (clause)"""
    with pytest.raises(error, match=match):
        differentiate(expr, "X_0", SL)


def test_predefined_rules_ignore_changed_precedences():
    """The rule of * holds also in a library where + binds tighter. (detail)"""
    library = SymbolLibrary(["*"], num_variables=1)
    library.add_symbol("+", "op", library["*"].precedence + 1, "{} + {}")
    derivative = differentiate(["X_0", "*", "X_0", "*", "X_0"], "X_0", library)
    np.testing.assert_allclose(compile_expr(derivative)(np.array([[2.0], [3.0]]), None), [12.0, 27.0])


@pytest.mark.parametrize(
    "tokens, names, expected",
    [
        ("X_0 ^ 2", ["X_0"], [-4.0, 6.0]),  # 2x; the rule of ^ mentions ln
        ("sin ( X_0 )", ["X_0", "X_0"], [np.sin(2), -np.sin(3)]),  # -sin(x); only the first derivative needs cos
        ("3 * X_0", ["X_0"], [3.0, 3.0]),  # the rule of * mentions +
        ("ln ( X_0 ) ^ 2", ["X_0"], [-np.log(2), 2 * np.log(3) / 3]),  # 2 ln|x| / x
        ("X_0 + 3", ["X_0"], [2.0, 2.0]),  # 1 + 0 is 2 with this +, so it is not simplified to 1
    ],
    ids=["power", "sin-twice", "product", "own-ln", "own-plus"],
)
def test_redefined_symbols(tokens, names, expected):
    """Redefined symbols only matter if the derivative uses them. (detail)"""
    (derivative,) = differentiate(tokens.split(), [names], _redefined_library())
    np.testing.assert_allclose(evaluate(derivative, np.array([[-2.0], [3.0]]), {}), expected)
