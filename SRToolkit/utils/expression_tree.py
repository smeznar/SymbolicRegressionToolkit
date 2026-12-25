"""Expression trees and conversions between token lists, trees and LaTeX.

[Node][SRToolkit.utils.expression_tree.Node] is a binary expression tree, built from tokens by
[tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree] and written back out by
[Node.to_list][SRToolkit.utils.expression_tree.Node.to_list]. Functions elsewhere accept an
expression as a token list or an [Expression][SRToolkit.utils.expression.Expression], which
parses its tokens into a tree once; wrap a tree with
[Expression.from_tree][SRToolkit.utils.expression.Expression.from_tree] to pass it to them.

**Notations.** A token list is in one of three notations. For ``(X_0 - X_1) - X_2``:

- infix: ``( X_0 - X_1 ) - X_2``, the usual written form, with brackets;
- prefix: ``- - X_0 X_1 X_2``, each operator before its operands;
- postfix: ``X_0 X_1 - X_2 -``, each operator after its operands.

Operands keep their left-to-right order in all three, so postfix is not reversed prefix.

**Infix conventions**, some of which differ from usual mathematical notation:

- A function with positive precedence is written before its operand (``sin ( X_0 )``), one with
  zero or negative precedence after it (``X_0 ^2``).
- A prefix function written without brackets applies to the operand that follows it, more
  tightly than any binary operator: ``u- X_0 * X_1`` is ``(-X_0) * X_1``, and ``u- X_0 ^ 2`` is
  ``(-X_0)^2``, not ``-(X_0^2)`` as in mathematics. A postfix function binds more tightly still:
  ``u- X_0 ^2`` is ``-(X_0^2)``, and it applies to a whole bracketed call: ``sin ( X_0 ) ^2`` is
  ``(sin X_0)^2``.
- Binary operators are left-associative, ``^`` included: ``X_0 ^ X_1 ^ X_2`` is
  ``(X_0^X_1)^X_2``, whereas mathematics reads it as ``X_0^(X_1^X_2)``. Write brackets where
  these conventions differ from what you mean.
- Numbers are any token ``float()`` accepts (``1.5``, ``-2``, ``1e-3``, ``inf``), except ``nan``.

When writing infix, ``Node.to_list`` adds only the brackets needed to read the tokens back into
the same tree, plus those around a ``^`` or a negative number as the base of ``^``
(``( X_0 ^ X_1 ) ^ X_2``, ``( -2 ) ^ X_0``), which a reader would otherwise take as
``X_0 ^ ( X_1 ^ X_2 )`` and ``-(2 ^ X_0)``. A prefix function always brackets its operand
(``sin ( X_0 )``).
"""

import itertools
import math
import string
import warnings
from collections.abc import Iterator
from copy import copy
from functools import cache
from typing import Any

from SRToolkit.utils.symbol_library import SymbolLibrary


class ExpressionParseError(ValueError):
    """Raised when tokens or a tree do not form a valid expression.

    [tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree] raises it for a malformed
    token list; [Node.to_list][SRToolkit.utils.expression_tree.Node.to_list] and
    [Node.to_latex][SRToolkit.utils.expression_tree.Node.to_latex] for a symbol missing from the
    library. [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] marks such expressions as
    ``invalid``.

    Examples:
        >>> try:
        ...     tokens_to_tree(["(", "X_0", "+", "X_1"], SymbolLibrary.default_symbols())
        ... except ExpressionParseError as e:
        ...     print(e)
        Error while parsing expression (X_0+X_1: unclosed '('.
    """


class Node:
    """A node of a binary expression tree; a node with its descendants is an expression.

    A binary operator (``"op"``) has both children, a function (``"fn"``) only ``left``, and a
    leaf (variable, constant or number) neither. The children are keyword-only.

    Args:
        symbol: The token at this node, e.g. ``"+"``, ``"sin"``, ``"X_0"`` or ``"1.5"``.
        left: Left operand of an operator, or the operand of a function.
        right: Right operand of an operator.

    Attributes:
        symbol: The token at this node.
        left: Left child, or ``None``.
        right: Right child, or ``None``.

    Examples:
        >>> node = Node("-", left=Node("X_0"), right=Node("1"))
        >>> node.to_list(SymbolLibrary.default_symbols())
        ['X_0', '-', '1']
    """

    def __init__(self, symbol: str, *, left: "Node | None" = None, right: "Node | None" = None) -> None:
        self.symbol = symbol
        self.right = right
        self.left = left

    def to_list(self, symbol_library: SymbolLibrary | None = None, notation: str = "infix") -> list[str]:
        """Return the tree rooted at this node as a list of tokens.

        See the module docstring for the three notations and the brackets written in infix.

        Args:
            symbol_library: Library giving the symbols' types and precedences, needed for infix.
                ``None`` uses the active library; if there is none, a ``UserWarning`` is issued,
                every compound operand of a binary operator is bracketed and a function always
                brackets its operand (``( X_0 ) ^2``).
            notation: ``"infix"``, ``"prefix"`` or ``"postfix"``.

        Returns:
            The tokens of the expression, which
            [tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree] parses back into the
            same tree.

        Raises:
            ValueError: If ``notation`` is not one of the accepted values.
            ExpressionParseError: If, in infix, a symbol is neither a number nor in the library.

        See Also:
            - [tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree]: the inverse,
              tokens to tree.

        Examples:
            >>> node = Node("-", left=Node("X_0"), right=Node("sin", left=Node("X_1")))
            >>> node.to_list(SymbolLibrary.default_symbols())
            ['X_0', '-', 'sin', '(', 'X_1', ')']
            >>> node.to_list(notation="prefix")
            ['-', 'X_0', 'sin', 'X_1']
            >>> node.to_list(notation="postfix")
            ['X_0', 'X_1', 'sin', '-']
        """
        if notation in ("prefix", "postfix"):
            left = [] if self.left is None else self.left.to_list(notation=notation)
            right = [] if self.right is None else self.right.to_list(notation=notation)
            return [self.symbol] + left + right if notation == "prefix" else left + right + [self.symbol]
        if notation != "infix":
            raise ValueError(f"notation must be 'infix', 'prefix' or 'postfix', got {notation!r}.")
        if symbol_library is None:
            try:
                symbol_library = SymbolLibrary.get_active()
            except RuntimeError:
                warnings.warn(
                    "Symbol library not provided. Generated expression may contain unnecessary parentheses and"
                    " have other issues.",
                    stacklevel=2,
                )
        return self._infix(symbol_library)

    def _infix(self, symbol_library: SymbolLibrary | None) -> list[str]:
        # Infix tokens; with no library, every compound operand and every function operand is bracketed.
        left = [] if self.left is None else self.left._infix(symbol_library)
        right = [] if self.right is None else self.right._infix(symbol_library)

        if symbol_library is None:
            if self.left is None and self.right is None:
                return [self.symbol]
            if self.right is None:
                if self.symbol[0] == "^":
                    return ["("] + left + [")", self.symbol]
                return [self.symbol, "("] + left + [")"]
            if len(left) > 1:
                left = ["("] + left + [")"]
            if len(right) > 1:
                right = ["("] + right + [")"]
            return left + [self.symbol] + right

        if is_float(self.symbol):
            return [self.symbol]
        symbol = symbol_library.get(self.symbol)
        if symbol is None:
            raise ExpressionParseError(f"Invalid symbol type for symbol {self.symbol}.")
        if symbol.type == "fn":
            if symbol.precedence > 0:
                return [self.symbol, "("] + left + [")"]
            if len(left) > 1:
                left = ["("] + left + [")"]
            return left + [self.symbol]
        if symbol.type == "op":
            # Operators are left-associative, so only a right operand of equal precedence needs
            # brackets. A ^ or a negative number as the base of ^ gets them too, because readers
            # take a ^ b ^ c as a ^ (b ^ c) and -2 ^ x as -(2 ^ x).
            left_child = None if self.left is None else symbol_library.get(self.left.symbol)
            if left_child is not None and -1 < left_child.precedence <= symbol.precedence:
                if left_child.precedence < symbol.precedence or self.symbol == "^":
                    left = ["("] + left + [")"]
            elif self.symbol == "^" and len(left) == 1 and is_float(left[0]) and left[0].startswith("-"):
                left = ["("] + left + [")"]
            right_child = None if self.right is None else symbol_library.get(self.right.symbol)
            if right_child is not None and -1 < right_child.precedence <= symbol.precedence:
                right = ["("] + right + [")"]
            return left + [self.symbol] + right
        return [self.symbol]

    def to_latex(self, symbol_library: SymbolLibrary | None = None) -> str:
        r"""Return the tree rooted at this node as a LaTeX string.

        A labelled constant shows its label's number (``C_5`` gives ``C_{5}``); bare constants
        get, in order of appearance, the lowest numbers no label uses, so the numbers are not
        parameter indices. Brackets are plain ``(...)``. Operator operands are bracketed as in infix
        [to_list][SRToolkit.utils.expression_tree.Node.to_list], and also when negative as a right
        operand (``X_{0} - (-2)``). A base, and a function's operand, are bracketed unless they are
        a single symbol or a non-negative number (``(\sin X_{0})^{2}``, ``\sin X_{0}``). An operand the
        template already wraps in braces is not bracketed (``\sqrt {X_{0} + X_{1}}``).

        Args:
            symbol_library: Library giving each symbol's LaTeX (its ``latex_str``). ``None`` uses
                the active library.

        Returns:
            A LaTeX string of the form ``$...$``.

        Raises:
            ExpressionParseError: If a symbol is neither a number nor in the library.
            RuntimeError: If ``symbol_library`` is ``None`` and no library is active.

        See Also:
            - [Expression.to_latex][SRToolkit.utils.expression.Expression.to_latex]: the same,
              cached on an expression.

        Examples:
            >>> node = Node("+", left=Node("1"), right=Node("*", left=Node("X_1"), right=Node("X_0")))
            >>> print(node.to_latex(SymbolLibrary.default_symbols()))
            $1 + X_{1} \cdot X_{0}$
            >>> node = Node("+", left=Node("*", left=Node("C"), right=Node("X_0")), right=Node("C_0"))
            >>> print(node.to_latex(SymbolLibrary.default_symbols()))
            $C_{1} \cdot X_{0} + C_{0}$
        """
        if symbol_library is None:
            symbol_library = SymbolLibrary.get_active()
        used = {label.rpartition("_")[2] for label in _parameter_labels(self, symbol_library) if label is not None}
        bare_numbers = (str(n) for n in itertools.count() if str(n) not in used)
        return f"${self.__to_latex_rec(symbol_library, bare_numbers)}$"

    def __to_latex_rec(self, symbol_library: SymbolLibrary, bare_numbers: Iterator[str]) -> str:
        left = "" if self.left is None else self.left.__to_latex_rec(symbol_library, bare_numbers)
        right = "" if self.right is None else self.right.__to_latex_rec(symbol_library, bare_numbers)

        if is_float(self.symbol):
            return self.symbol
        # to_latex's to_list pre-pass (in _parameter_labels) has already rejected unknown symbols.
        symbol = symbol_library[self.symbol]
        if symbol.type == "const":
            # A labelled constant shows its label's number, a bare one the next unused number.
            labelled = self.symbol not in symbol_library.symbols
            number = self.symbol.rpartition("_")[2] if labelled else next(bare_numbers)
            return symbol.latex_str.format(number)
        elif symbol.type in ["var", "lit"]:
            return symbol.latex_str
        elif symbol.type == "fn":
            template = symbol.latex_str
            grouped, _ = (_latex_placeholders(template) or ((False, False),))[0]
            if self.left is not None and not grouped and not _is_latex_atom(self.left, symbol_library):
                left = f"({left})"
            return template.format(left)
        # An operator.
        template = symbol.latex_str
        placeholders = _latex_placeholders(template) + ((False, False),) * 2
        precedence = symbol.precedence
        if self.left is not None and self._latex_needs_brackets(
            self.left, placeholders[0], precedence, False, symbol_library
        ):
            left = f"({left})"
        if self.right is not None and self._latex_needs_brackets(
            self.right, placeholders[1], precedence, True, symbol_library
        ):
            right = f"({right})"
        return template.format(left, right)

    @staticmethod
    def _latex_needs_brackets(
        child: "Node",
        placeholder: tuple[bool, bool],
        precedence: int,
        is_right: bool,
        symbol_library: SymbolLibrary,
    ) -> bool:
        grouped, is_base = placeholder
        if grouped:
            # The template already groups this operand in braces (\frac{..}{..}, ^{..}).
            return False
        if is_base:
            # Anything but an atom must be bracketed as the base of a super- or subscript.
            return not _is_latex_atom(child, symbol_library)
        if is_float(child.symbol) or child.symbol == "u-":
            # Only a negative right operand is bracketed: X_{0} - (-2), X_{0} - (- X_{1}).
            return is_right and (child.symbol == "u-" or child.symbol.startswith("-"))
        child_symbol = symbol_library.get(child.symbol)
        if child_symbol is None or child_symbol.type != "op":
            return False
        child_precedence = child_symbol.precedence
        # Operators are left-associative, so an operand of equal precedence on the right was
        # grouped explicitly: a - (b + c).
        return child_precedence < precedence or (is_right and child_precedence == precedence)

    def height(self) -> int:
        """Return the height of the tree rooted at this node.

        Returns:
            The number of nodes on the longest path from this node to a leaf; 1 for a leaf.

        Examples:
            >>> Node("+", left=Node("X_0"), right=Node("1")).height()
            2
        """
        height, level = 0, [self]
        while level:
            height += 1
            level = [child for node in level for child in (node.left, node.right) if child is not None]
        return height

    def __len__(self) -> int:
        """Return the number of nodes in the tree rooted at this node.

        Returns:
            The node count, including this node.

        Examples:
            >>> len(Node("+", left=Node("X_0"), right=Node("1")))
            3
        """
        size, level = 0, [self]
        while level:
            size += len(level)
            level = [child for node in level for child in (node.left, node.right) if child is not None]
        return size

    def __str__(self) -> str:
        """Return the infix tokens of the expression joined without spaces.

        Uses the active library if there is one; otherwise brackets as
        [to_list][SRToolkit.utils.expression_tree.Node.to_list] does without a library. Never warns.

        Examples:
            >>> str(Node("+", left=Node("X_0"), right=Node("1")))
            'X_0+1'
        """
        try:
            symbol_library = SymbolLibrary.get_active()
        except RuntimeError:
            symbol_library = None
        return "".join(self._infix(symbol_library))

    def __copy__(self) -> "Node":
        """Return a deep copy of the tree rooted at this node.

        Returns:
            An independent copy: changing it leaves the original untouched.
        """
        if self.left is not None:
            left = copy(self.left)
        else:
            left = None
        if self.right is not None:
            right = copy(self.right)
        else:
            right = None
        return Node(copy(self.symbol), left=left, right=right)


@cache
def _latex_placeholders(template: str) -> tuple[tuple[bool, bool], ...]:
    # For each {} placeholder in a LaTeX template, in order: whether the template wraps it in
    # braces (so it is already grouped), and whether it is the base of a super- or subscript.
    # Cached, since each symbol has one fixed template; a tuple, so callers cannot change it.
    # Formatter.parse splits the literal text at every escaped brace, so join it back up:
    # texts[i] is the text before placeholder i and texts[i + 1] the text after it.
    texts = [""]
    for literal, field, _, _ in string.Formatter().parse(template):
        texts[-1] += literal
        if field is not None:
            texts.append("")
    return tuple(
        (texts[i].endswith("{") and texts[i + 1].startswith("}"), texts[i + 1].lstrip().startswith(("^", "_")))
        for i in range(len(texts) - 1)
    )


def _is_latex_atom(node: Node, symbol_library: SymbolLibrary) -> bool:
    if is_float(node.symbol):
        return not node.symbol.startswith("-")
    symbol = symbol_library.get(node.symbol)
    return symbol is not None and symbol.type in ["var", "const", "lit"]


def is_float(element: Any) -> bool:
    """Return whether ``element`` is a number, such as a numeric literal token.

    Args:
        element: The value to test, usually a token.

    Returns:
        ``True`` if ``float(element)`` succeeds, so numeric strings such as ``"1e-3"`` and
        ``"nan"`` count; ``False`` otherwise. Note that ``tokens_to_tree`` rejects ``nan`` tokens.

    Examples:
        >>> is_float("1.5")
        True
        >>> is_float(2)
        True
        >>> is_float("X_0")
        False
    """
    try:
        float(element)
        return True
    except (ValueError, TypeError):
        return False


def _check_tokens(tokens: Any, name: str) -> None:
    """Raise ``TypeError`` unless ``tokens`` is a list of strings, naming the parameter ``name``.

    Raises:
        TypeError: If ``tokens`` is not a list of strings.
    """
    if not isinstance(tokens, list):
        raise TypeError(f"{name} must be a list of token strings, got {type(tokens).__name__}.")
    for token in tokens:
        if not isinstance(token, str):
            hint = ""
            if not isinstance(token, bool) and is_float(token):
                hint = f" Write numbers as strings, e.g. {str(token)!r}."
            raise TypeError(
                f"{name} must contain only token strings, but contains {token!r} ({type(token).__name__}).{hint}"
            )


def _constant_indices(tokens: list[str], symbol_library: SymbolLibrary) -> list[int]:
    """Return the parameter index of each free constant in ``tokens``, in token order.

    Parameters are numbered by first appearance: each bare constant (``C``) is a new parameter, a
    labelled constant (``C_5``) gets one at its first occurrence and keeps it. The numbering is
    the same in every notation. The single definition of the order, shared by the compiler and
    ``_parameter_labels``.
    """
    slots: dict[str, int] = {}
    indices: list[int] = []
    num_parameters = 0
    for token in tokens:
        symbol = symbol_library.get(token)
        if symbol is None or symbol.type != "const":
            continue
        if token in symbol_library.symbols:
            indices.append(num_parameters)
            num_parameters += 1
        else:
            if token not in slots:
                slots[token] = num_parameters
                num_parameters += 1
            indices.append(slots[token])
    return indices


def _parameter_labels(expr: "list[str] | Node", symbol_library: SymbolLibrary) -> list[str | None]:
    """Return the label of each free parameter, or ``None`` for a bare constant.

    In the order of the parameter vector (see
    [Expression.parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels]). A
    label is one parameter however often it occurs; each bare ``C`` is its own. Reads the tokens
    (a tree is written out first) without parsing or checking them.
    """
    tokens = expr.to_list(symbol_library=symbol_library) if isinstance(expr, Node) else expr
    constants = [token for token in tokens if (s := symbol_library.get(token)) is not None and s.type == "const"]
    indices = _constant_indices(tokens, symbol_library)
    labels: list[str | None] = [None] * len(set(indices))
    for token, index in zip(constants, indices):
        if token not in symbol_library.symbols:
            labels[index] = token
    return labels


def tokens_to_tree(tokens: list[str], symbol_library: SymbolLibrary | None = None, notation: str = "infix") -> Node:
    """Parse a token list into an expression tree.

    Infix follows the conventions in the
    [module docstring][SRToolkit.utils.expression_tree], some of which differ from usual
    mathematical notation (``^`` is left-associative, for one).

    Args:
        tokens: The tokens of the expression, numbers included as strings (``"1.5"``).
        symbol_library: Library giving the symbols' types and precedences. ``None`` uses the
            active library.
        notation: Notation of ``tokens``: ``"infix"``, ``"prefix"`` or ``"postfix"``.

    Returns:
        The root [Node][SRToolkit.utils.expression_tree.Node] of the tree.

    Raises:
        TypeError: If ``tokens`` is not a list of strings.
        ExpressionParseError: If a token is not in the library, or the tokens are not a
            well-formed expression (a missing operand, unbalanced brackets, ...).
        ValueError: If ``notation`` is not one of the accepted values.
        RuntimeError: If ``symbol_library`` is ``None`` and no library is active.

    See Also:
        - [Node.to_list][SRToolkit.utils.expression_tree.Node.to_list]: the inverse, tree to
          tokens.
        - [Expression][SRToolkit.utils.expression.Expression]: parses once and caches the tree.

    Examples:
        >>> sl = SymbolLibrary.default_symbols()
        >>> tokens_to_tree(["X_0", "-", "sin", "(", "X_1", ")"], sl).to_list(notation="prefix")
        ['-', 'X_0', 'sin', 'X_1']
        >>> tokens_to_tree(["-", "X_0", "1"], sl, notation="prefix").to_list(sl)
        ['X_0', '-', '1']
        >>> tokens_to_tree(["X_0", "1", "-"], sl, notation="postfix").to_list(sl)
        ['X_0', '-', '1']
    """
    _check_tokens(tokens, "tokens")
    if symbol_library is None:
        symbol_library = SymbolLibrary.get_active()

    if notation == "infix":
        return _infix_to_tree(tokens, symbol_library)
    elif notation in ("prefix", "postfix"):
        return _prefix_postfix_to_tree(tokens, symbol_library, notation)
    else:
        raise ValueError(f"notation must be 'infix', 'prefix' or 'postfix', got {notation!r}.")


def _infix_to_tree(tokens: list[str], sl: SymbolLibrary) -> Node:
    """Parse infix tokens with the shunting-yard algorithm, rejecting malformed input.

    Tracks whether an operand or an operator comes next, so malformed input is rejected rather
    than silently repaired.

    Returns:
        The root of the tree.

    Raises:
        ExpressionParseError: If a token is unknown or the tokens are malformed.
    """  # noqa: DOC501 (it raises error(...), an ExpressionParseError)
    expr_str = "".join(tokens)

    def error(reason: str) -> ExpressionParseError:
        return ExpressionParseError(f"Error while parsing expression {expr_str}: {reason}.")

    operator_stack: list[str] = []
    out_stack: list[Node] = []

    def reduce() -> None:
        # The state checks below guarantee that the operands are on the stack.
        symbol = operator_stack.pop()
        if sl[symbol].type == "fn":
            out_stack.append(Node(symbol, left=out_stack.pop()))
        else:
            right = out_stack.pop()
            out_stack.append(Node(symbol, right=right, left=out_stack.pop()))

    expect_operand = True

    def push_operand(token: str) -> None:
        nonlocal expect_operand
        if not expect_operand:
            raise error(f"operand '{token}' cannot follow an operand")
        out_stack.append(Node(token))
        expect_operand = False

    for token in tokens:
        symbol = sl.get(token)
        token_type = None if symbol is None else symbol.type
        if token == "(":
            if not expect_operand:
                raise error("'(' cannot follow an operand")
            operator_stack.append(token)
        elif token == ")":
            if expect_operand:
                raise error("missing operand before ')'")
            while len(operator_stack) > 0 and operator_stack[-1] != "(":
                reduce()
            if len(operator_stack) == 0:
                raise error("unmatched ')'")
            operator_stack.pop()
            if len(operator_stack) > 0 and operator_stack[-1] != "(" and sl[operator_stack[-1]].type == "fn":
                reduce()
        elif token_type in ["var", "const", "lit"]:
            push_operand(token)
        elif is_float(token):
            if math.isnan(float(token)):
                raise error(f"'{token}' is not a number")
            push_operand(token)
        elif symbol is not None and symbol.type == "fn" and symbol.precedence <= 0:
            if expect_operand:
                raise error(f"function '{token}' is missing an operand")
            out_stack.append(Node(token, left=out_stack.pop()))
        elif token_type == "fn":
            if not expect_operand:
                raise error(f"function '{token}' cannot follow an operand")
            operator_stack.append(token)
        elif symbol is not None and symbol.type == "op":
            if expect_operand:
                raise error(f"operator '{token}' is missing an operand")
            # A prefix function on the stack has its operand complete, and binds more tightly than
            # any binary operator regardless of its precedence value.
            while (
                len(operator_stack) > 0
                and operator_stack[-1] != "("
                and (sl[operator_stack[-1]].type == "fn" or sl[operator_stack[-1]].precedence >= symbol.precedence)
            ):
                reduce()
            operator_stack.append(token)
            expect_operand = True
        else:
            raise ExpressionParseError(
                f'Invalid symbol "{token}" in expression {expr_str}. Did you add token "{token}" to the symbol library?'
            )

    if expect_operand:
        raise error("the expression is empty" if len(tokens) == 0 else "missing operand at the end")
    while len(operator_stack) > 0:
        if operator_stack[-1] == "(":
            raise error("unclosed '('")
        reduce()
    return out_stack[0]


def _prefix_postfix_to_tree(tokens: list[str], sl: SymbolLibrary, notation: str) -> Node:
    """Parse prefix or postfix tokens with one stack pass.

    Prefix is scanned right-to-left and postfix left-to-right, and a binary operator pops its
    operands in the opposite order (prefix: left then right; postfix: right then left). Both flips
    are needed because operands keep their order in both notations: postfix is not reversed
    prefix, and reversing alone would swap the operands of ``-``, ``/`` and ``^``.

    Returns:
        The root of the tree.

    Raises:
        ExpressionParseError: If a token is unknown or the tokens are malformed.
    """
    expr_str = "".join(tokens)
    out_stack: list[Node] = []
    for token in reversed(tokens) if notation == "prefix" else tokens:
        symbol = sl.get(token)
        token_type = None if symbol is None else symbol.type
        if token_type in ["var", "const", "lit"]:
            out_stack.append(Node(token))
        elif is_float(token):
            if math.isnan(float(token)):
                raise ExpressionParseError(f"Error while parsing expression {expr_str}: '{token}' is not a number.")
            out_stack.append(Node(token))
        elif token_type == "fn":
            if len(out_stack) < 1:
                raise ExpressionParseError(
                    f"Error while parsing expression {expr_str}: function '{token}' is missing an operand."
                )
            out_stack.append(Node(token, left=out_stack.pop()))
        elif token_type == "op":
            if len(out_stack) < 2:
                raise ExpressionParseError(
                    f"Error while parsing expression {expr_str}: operator '{token}' is missing an operand."
                )
            if notation == "prefix":
                left = out_stack.pop()
                right = out_stack.pop()
            else:
                right = out_stack.pop()
                left = out_stack.pop()
            out_stack.append(Node(token, right=right, left=left))
        else:
            raise ExpressionParseError(
                f'Invalid symbol "{token}" in expression {expr_str}. Did you add token "{token}" to the symbol library?'
            )
    if len(out_stack) != 1:
        reason = "the expression is empty" if len(tokens) == 0 else "operands left over"
        raise ExpressionParseError(f"Error while parsing expression {expr_str}: {reason}.")
    return out_stack[0]
