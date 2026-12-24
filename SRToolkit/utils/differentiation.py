"""Symbolic derivatives of expressions.

[differentiate][SRToolkit.utils.differentiation.differentiate] builds the derivative of an
expression from the ``"derivative"`` rules in the ``extras`` of its symbols (see
[symbol_library][SRToolkit.utils.symbol_library]). For ``sin`` the rule is ``cos ( {0} ) * d{0}``:
``{0}`` is replaced with the operand and ``d{0}`` with the derivative of the operand. To
differentiate expressions with a custom symbol, give it a rule: ``extras={"derivative": [...]}`` in
[add_symbol][SRToolkit.utils.symbol_library.SymbolLibrary.add_symbol].
"""

from copy import copy
from typing import overload

from .expression import Expression, _as_expression, _label_constants
from .expression_tree import ExpressionParseError, Node, is_float, tokens_to_tree
from .symbol_library import _DEFAULT_SYMBOLS, _PREDEFINED_EXTRAS, Symbol, SymbolLibrary
from .types import LEAF

_PLACEHOLDERS = ("{0}", "{1}", "d{0}", "d{1}")
_REDEFINED = "\0"  # before the token of a predefined symbol whose token means something else in the library


@overload
def differentiate(
    expr: list[str] | Expression, wrt: str, symbol_library: SymbolLibrary | None = None, extend_library: bool = True
) -> Expression: ...
@overload
def differentiate(
    expr: list[str] | Expression,
    wrt: list[str | list[str]],
    symbol_library: SymbolLibrary | None = None,
    extend_library: bool = True,
) -> list[Expression]: ...
def differentiate(
    expr: list[str] | Expression,
    wrt: str | list[str | list[str]],
    symbol_library: SymbolLibrary | None = None,
    extend_library: bool = True,
) -> Expression | list[Expression]:
    """Return the derivative of an expression by a variable or a constant, or a list of derivatives.

    Terms that are 0 and factors of 1 are left out; use
    [simplify][SRToolkit.utils.expression_simplifier.simplify] to simplify further. Bare constants get labels,
    in order, that ``expr`` does not use yet: ``C*X_0 + C_0`` becomes ``C_1*X_0 + C_0``.

    Args:
        expr: The expression, as a token list or an [Expression][SRToolkit.utils.expression.Expression].
        wrt: A variable of the library, or the label of a constant of ``expr`` (``"C_0"``, not ``"C"``). A list
            gives one derivative per entry; an entry that is itself a list is differentiated by each of its
            names in turn: ``["X_0", ["X_0", "X_1"]]`` gives the first derivative by ``X_0`` and the mixed one.
        symbol_library: The library ``expr`` is written in. ``None`` uses the expression's own library, or the
            active or default one for a token list.
        extend_library: Whether to add predefined symbols that the derivative needs and the library does not
            have, e.g. ``cos`` for ``sin``. ``False`` raises a ``ValueError`` instead.

    Returns:
        The derivative, or a list of them if ``wrt`` is a list. Each has the library of ``expr``, or a copy with
        the added symbols, and keeps the specs of its constants. It can have fewer constants than ``expr``, in
        another order: match fitted values by
        [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels].

    Raises:
        TypeError: If ``expr`` is neither a token list nor an ``Expression``.
        ExpressionParseError: If ``expr`` cannot be parsed.
        ValueError: If ``wrt`` names neither a variable of the library nor a constant of ``expr``; the
            derivative needs a symbol that the library redefines (``ln`` as a protected logarithm), or
            lacks while ``extend_library`` is ``False``; or a symbol applied to something that depends on
            ``wrt`` has no usable derivative rule (``floor``, ``ceil`` and custom symbols without one).

    Examples:
        >>> expr = ["C", "*", "X_0", "^2", "+", "C"]
        >>> print(differentiate(expr, "X_0"))
        C_0*(2*X_0)
        >>> print(*differentiate(expr, ["C_0", "C_1", ["X_0", "X_0"]]))
        X_0^2 1 C_0*2
        >>> sl = SymbolLibrary(["*", "sin"], num_variables=1)
        >>> derivative = differentiate(["sin", "(", "X_0", ")"], "X_0", sl)
        >>> print(derivative)
        cos(X_0)
        >>> "cos" in sl, "cos" in derivative.symbol_library
        (False, True)
    """
    expr = _label_constants(_as_expression(expr, symbol_library))
    library, tree = expr.symbol_library, expr.tree
    # One list of names per derivative: "X_0" -> [["X_0"]], ["X_0", ["X_0", "X_1"]] -> [["X_0"], ["X_0", "X_1"]].
    entries = [wrt] if isinstance(wrt, str) else wrt
    orders = [[entry] if isinstance(entry, str) else entry for entry in entries]
    for order in orders:
        for name in order:
            symbol = library.get(name)
            if (symbol is None or symbol.type != "var") and name not in expr.parameter_labels:
                raise ValueError(
                    f"wrt must be a variable of the symbol library or one of the constants "
                    f"{list(expr.parameter_labels)} of {str(expr)!r}, got {name!r}."
                )

    extended = _with_predefined(library)
    rules: dict[str, Node] = {}

    def derive(node: Node, name: str) -> Node:
        if node.left is None:
            return Node("1" if node.symbol == name else "0")
        operands = {"{0}": node.left, "d{0}": derive(node.left, name)}
        if node.right is not None:
            operands |= {"{1}": node.right, "d{1}": derive(node.right, name)}
        if all(_is_number(operands.get(d, Node("0")), 0) for d in ("d{0}", "d{1}")):
            return Node("0")
        if node.symbol not in rules:
            rules[node.symbol] = _rule_tree(extended[node.symbol], extended)
        return _substitute(rules[node.symbol], operands, extended)

    derivatives = []
    for order in orders:
        derivative = tree
        for name in order:
            derivative = derive(derivative, name)
        tokens = derivative.to_list(extended)
        redefined = [t.removeprefix(_REDEFINED) for t in dict.fromkeys(tokens) if t.startswith(_REDEFINED)]
        if redefined:
            raise ValueError(
                f"The derivative of {str(expr)!r} by {order} needs {redefined}, which the symbol library redefines."
            )
        missing = [t for t in dict.fromkeys(tokens) if t in extended.symbols and t not in library.symbols]
        if missing and not extend_library:
            raise ValueError(f"The derivative of {str(expr)!r} by {order} needs {missing}, not in the symbol library.")
        result_library = copy(library) if missing else library
        for token in missing:
            result_library.symbols[token] = extended[token]
        specs = [spec for spec in expr.free_constants if spec.label in tokens]
        derivatives.append(Expression(tokens, result_library, specs))
    return derivatives[0] if isinstance(wrt, str) else derivatives


def _with_predefined(library: SymbolLibrary) -> SymbolLibrary:
    # A copy of the library with the predefined symbols it does not have, which rules may use. Those it
    # redefines are added under another token, for the predefined rules.
    extended = copy(library)
    for default in _DEFAULT_SYMBOLS:
        if default.token not in library.symbols:
            extended.symbols[default.token] = default
        elif not _is_predefined(default.token, library):
            extended.symbols[_REDEFINED + default.token] = default
    return extended


def _partial_derivatives(symbol: Symbol, library: SymbolLibrary) -> list[Expression]:
    # The derivatives of symbol by each of its operands, as expressions of the operands: {0} is column 0
    # of X and {1} column 1. ValueError if the symbol's rule cannot be used.
    extended = _with_predefined(library)
    rule = _rule_tree(symbol, extended)
    operands = _PLACEHOLDERS[: 1 if symbol.type == "fn" else 2]
    for k, operand in enumerate(operands):
        extended.symbols[operand] = Symbol(operand, "var", LEAF, f"X[:, {k}]")
    partials = []
    for operand in operands:
        derivatives = {f"d{other}": Node("1" if other == operand else "0") for other in operands}
        partials.append(Expression(_substitute(rule, derivatives, extended).to_list(extended), extended))
    return partials


def _is_number(node: Node, value: float | None) -> bool:
    return is_float(node.symbol) and float(node.symbol) == value


def _is_predefined(token: str, library: SymbolLibrary) -> bool:
    # Whether the operator or function computes what the predefined one with its token does.
    symbol = library.symbols.get(token)
    return symbol is not None and (symbol.token, symbol.type, symbol.python_str) in _PREDEFINED_EXTRAS


def _rule_tree(symbol: Symbol, library: SymbolLibrary) -> Node:
    # The parsed derivative rule of symbol; ValueError if there is none or it cannot be used with library.
    extras = symbol.extras or {}
    rule = extras.get("derivative")
    if rule is None:
        raise ValueError(f"Symbol '{symbol.token}' has no derivative rule; give it one in extras['derivative'].")
    if rule == _PREDEFINED_EXTRAS.get((symbol.token, symbol.type, symbol.python_str), {}).get("derivative"):
        # Written with the predefined symbols and precedences, whatever the library has.
        rule = [_REDEFINED + t if _REDEFINED + t in library.symbols else t for t in rule]
        predefined = SymbolLibrary.default_symbols(0, const_symbol=None)
        predefined.symbols |= {t: s for t, s in library.symbols.items() if t.startswith(_REDEFINED)}
        library = predefined
    names = [t for t in rule if t not in ("(", ")", *_PLACEHOLDERS) and not is_float(t)]
    leaves = [t for t in names if (s := library.get(t)) is not None and s.type in ("var", "const")]
    if leaves:
        raise ValueError(f"The derivative rule of '{symbol.token}' contains the variables or free constants {leaves}.")
    library = copy(library)
    for placeholder in _PLACEHOLDERS:
        library.symbols[placeholder] = Symbol(placeholder, "var", LEAF, "")
    try:
        return tokens_to_tree(list(rule), library)
    except ExpressionParseError as e:
        raise ValueError(f"The derivative rule of '{symbol.token}' cannot be parsed: {e}") from None


def _substitute(rule: Node, operands: dict[str, Node], library: SymbolLibrary) -> Node:
    # The rule with its placeholders replaced, without the 0 terms and factors of 1 this gives.
    if rule.left is None:
        return operands.get(rule.symbol, rule)
    left = _substitute(rule.left, operands, library)
    if rule.right is None:
        return Node(rule.symbol, left=left)
    right = _substitute(rule.right, operands, library)

    extras = library[rule.symbol].extras or {}
    identity, absorbing = extras.get("identity"), extras.get("absorbing")
    if _is_number(right, identity) or _is_number(right, extras.get("right_identity")) or _is_number(left, absorbing):
        return left
    if _is_number(left, identity) or _is_number(right, absorbing):
        return right
    # No property covers a 0 on the left of / and -.
    if _is_number(left, 0) and _is_predefined(rule.symbol, library):
        token = library[rule.symbol].token
        if token == "/":
            return left
        if token == "-" and _is_predefined("u-", library):
            return Node("u-", left=right)
    return Node(rule.symbol, left=left, right=right)
