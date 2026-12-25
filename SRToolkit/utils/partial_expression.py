"""Unfinished expressions: expression trees in which some operands are still open.

Some approaches build an expression one symbol at a time. A
[PartialExpression][SRToolkit.utils.partial_expression.PartialExpression] is such an expression on
the way: a tree with **holes**, positions where a symbol, with everything below it, is still to be
chosen. It is written like an expression, with ``?`` for a hole: ``C*X_0+sin(?)``.

**Filling holes.** A new partial expression is a single hole.
[fill][SRToolkit.utils.partial_expression.PartialExpression.fill] puts a symbol into a hole, and the
operands of that symbol become new holes. It returns a new partial expression and leaves the old one
as it was, so a search can go back to it or continue it in several ways.

**Numbering.** Holes are numbered 0, 1, 2, ... from left to right in the current tree. When hole ``k``
is filled, the operands of the new symbol are numbered from ``k`` on, and the holes after it are
renumbered to follow them. Always filling hole 0 writes the expression in prefix order.

**Collecting information.** [aggregate][SRToolkit.utils.partial_expression.PartialExpression.aggregate]
collects information about the expression from its leaves up to its root, such as its unit or the
number of its constants. It does not evaluate the expression. The results of all nodes are
remembered, and only those above a filled hole are computed again. This makes it the fast way to write
a [partial_check][SRToolkit.utils.expression_constraints.ExpressionConstraint.partial_check].

To collect several pieces of information, return them together, e.g. as a ``NamedTuple``. This finds a
``+`` with ``X_0`` inside a ``sin`` on its left and a constant on its right:

    >>> from typing import NamedTuple
    >>> class Info(NamedTuple):
    ...     has_x: bool = False
    ...     has_constant: bool = False
    ...     has_sin_of_x: bool = False
    ...     found: bool = False
    >>> def find(symbol, operands):
    ...     has_x = symbol == "X_0" or any(o.has_x for o in operands)
    ...     has_constant = symbol == "C" or any(o.has_constant for o in operands)
    ...     has_sin_of_x = (symbol == "sin" and has_x) or any(o.has_sin_of_x for o in operands)
    ...     found = any(o.found for o in operands)
    ...     if symbol == "+":
    ...         left, right = operands
    ...         found = found or (left.has_sin_of_x and right.has_constant)
    ...     return Info(has_x, has_constant, has_sin_of_x, found)
    >>> tokens = ["sin", "(", "X_0", ")", "+", "?"]
    >>> partial = PartialExpression.from_list(tokens, SymbolLibrary.default_symbols(1))
    >>> partial.aggregate(find, hole_value=Info()).found
    False
    >>> partial.fill("C").aggregate(find, hole_value=Info()).found
    True
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

from .expression import Expression
from .expression_tree import ExpressionParseError, Node, _check_tokens, is_float, tokens_to_tree
from .free_constants import Constant
from .symbol_library import SymbolLibrary
from .types import FN, LEAF, LIT, OP

HOLE = "?"
"""The token that stands for a hole in a list of tokens."""

_ARITY = {OP: 2, FN: 1}


class _Node:
    """A node that never changes, so trees can share it; a hole is ``None``."""

    def __init__(self, symbol: str, children: tuple[_Node | None, ...]) -> None:
        self.symbol = symbol
        self.children = children
        self.num_holes: int = sum(1 if c is None else c.num_holes for c in children)
        self.size: int = 1 + sum(1 if c is None else c.size for c in children)
        self.height: int = 1 + max((1 if c is None else c.height for c in children), default=0)
        self.results: dict[tuple[Callable, Any], Any] = {}  # of aggregate, for this node

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "results": {}}  # their keys can be functions that do not pickle


def _library_with_hole(symbol_library: SymbolLibrary) -> SymbolLibrary:
    """Return a copy of the library in which a hole is a leaf, to parse and write tokens with holes."""
    library = copy.copy(symbol_library)
    library.add_symbol(HOLE, LIT, LEAF, "np.nan")
    return library


class PartialExpression:
    """An unfinished expression: an expression tree with holes. It never changes.

    A new one is a single hole. See the
    [module docstring][SRToolkit.utils.partial_expression] for how holes are filled and numbered.

    Args:
        symbol_library: The symbols the expression is written in. ``None`` uses the active library,
            or the default one if there is none.

    Attributes:
        symbol_library: The symbol library.

    Raises:
        ValueError: If the library has a symbol ``"?"``, which stands for a hole.

    See Also:
        - [allowed_symbols][SRToolkit.utils.expression_constraints.allowed_symbols]: the symbols that
          constraints allow in a hole.

    Examples:
        >>> partial = PartialExpression(SymbolLibrary.default_symbols(2))
        >>> partial = partial.fill("+").fill("X_0")
        >>> print(partial)
        X_0+?
        >>> print(partial.fill("sin"), partial.fill("C"))
        X_0+sin(?) X_0+C
    """

    def __init__(self, symbol_library: SymbolLibrary | None = None) -> None:
        self.symbol_library = SymbolLibrary.get_or_default() if symbol_library is None else symbol_library
        if HOLE in self.symbol_library:
            raise ValueError(
                f"The symbol library has a symbol {HOLE!r}, which stands for a hole in a partial expression."
            )
        self._root: _Node | None = None
        self._counts: dict[str, int] = {}

    @classmethod
    def from_list(
        cls, tokens: list[str], symbol_library: SymbolLibrary | None = None, notation: str = "infix"
    ) -> PartialExpression:
        """Build a partial expression from tokens, with ``"?"`` for a hole.

        In prefix notation the tokens may stop early: the operands that are still missing are holes.
        In infix and postfix notation every hole must be written, because the tree of an unfinished
        expression is not known there (``X_0 + X_1`` changes its tree when ``* X_2`` follows).

        Args:
            tokens: The tokens.
            symbol_library: As for the constructor.
            notation: ``"infix"``, ``"prefix"`` or ``"postfix"``.

        Returns:
            The partial expression.

        Raises:
            TypeError: If ``tokens`` is not a list of strings.
            ExpressionParseError: If a token is not in the library, or the tokens are not well-formed.
            ValueError: If ``notation`` is not one of the accepted values, or the library has a symbol ``"?"``.

        Examples:
            >>> library = SymbolLibrary.default_symbols(2)
            >>> print(PartialExpression.from_list(["+", "*", "C"], library, notation="prefix"))
            C*?+?
            >>> print(PartialExpression.from_list(["X_0", "-", "?"], library))
            X_0-?
        """
        _check_tokens(tokens, "tokens")
        partial = cls(symbol_library)
        if notation != "prefix":  # prefix lists the symbols in the order in which fill needs them
            library = _library_with_hole(partial.symbol_library)
            tokens = tokens_to_tree(tokens, library, notation).to_list(notation="prefix")
        hole = 0  # the next one to fill; those before it stay open
        for token in tokens:
            if hole == partial.num_holes:
                raise ExpressionParseError(f"Error while parsing expression {''.join(tokens)}: operands left over.")
            if token == HOLE:
                hole += 1
                continue
            try:
                partial = partial.fill(token, hole)
            except ValueError as e:
                raise ExpressionParseError(f"Error while parsing expression {''.join(tokens)}: {e}") from None
        return partial

    @property
    def num_holes(self) -> int:
        """The number of holes; 0 if the expression is finished."""
        return 1 if self._root is None else self._root.num_holes

    @property
    def min_size(self) -> int:
        """The smallest number of nodes the finished expression can have: every hole becomes one leaf."""
        return 1 if self._root is None else self._root.size

    @property
    def min_height(self) -> int:
        """The smallest height the finished expression can have; a single leaf has height 1."""
        return 1 if self._root is None else self._root.height

    @property
    def counts(self) -> Mapping[str, int]:
        """How often each symbol occurs so far, read-only; symbols that do not occur are left out."""
        return MappingProxyType(self._counts)

    def count(self, symbols: str | Iterable[str]) -> int:
        """Return how often a symbol, or the symbols of a group together, occur so far.

        Args:
            symbols: A symbol, or several.

        Returns:
            The number of occurrences. Labelled constants such as ``C_1`` are symbols of their own.
        """
        return sum(self._counts.get(s, 0) for s in ({symbols} if isinstance(symbols, str) else set(symbols)))

    def ancestors(self, hole: int = 0) -> tuple[str, ...]:
        """Return the symbols above a hole.

        Args:
            hole: The number of the hole.

        Returns:
            The symbols from the root to the parent of the hole; empty if the hole is the root.

        Raises:
            IndexError: If there is no such hole.

        Examples:
            >>> tokens = ["X_0", "+", "sin", "(", "?", ")"]
            >>> PartialExpression.from_list(tokens, SymbolLibrary.default_symbols(1)).ancestors()
            ('+', 'sin')
        """
        return tuple(node.symbol for node, _ in self._path(hole))

    def sibling(self, hole: int = 0) -> str | None:
        """Return the symbol of the other operand of a hole's parent.

        Args:
            hole: The number of the hole.

        Returns:
            The symbol at the root of the other operand; ``None`` if that is a hole too, or if there
            is no other operand.

        Raises:
            IndexError: If there is no such hole.
        """
        path = self._path(hole)
        if not path or len(path[-1][0].children) < 2:
            return None
        parent, position = path[-1]
        other = parent.children[1 - position]
        return None if other is None else other.symbol

    def fill(self, symbol: str, hole: int = 0) -> PartialExpression:
        """Return the partial expression with a symbol in a hole; the operands of the symbol are new holes.

        Args:
            symbol: A symbol of the library (labelled constants included) or a number.
            hole: The number of the hole.

        Returns:
            A new partial expression.

        Raises:
            ValueError: If ``symbol`` is neither in the library nor a number.
            IndexError: If there is no such hole.
        """
        known = self.symbol_library.get(symbol)
        if known is None and (not is_float(symbol) or math.isnan(float(symbol))):
            raise ValueError(f"{symbol!r} is neither a symbol of the symbol library nor a number.")
        node = _Node(symbol, (None,) * (0 if known is None else _ARITY.get(known.type, 0)))
        for parent, position in reversed(self._path(hole)):
            node = _Node(parent.symbol, (*parent.children[:position], node, *parent.children[position + 1 :]))
        filled = type(self)(self.symbol_library)
        filled._root = node
        filled._counts = {**self._counts, symbol: self._counts.get(symbol, 0) + 1}
        return filled

    def aggregate[R](self, combine: Callable[[str, tuple[R, ...]], R], hole_value: R) -> R:
        """Collect information about the expression, such as its number of constants, from the leaves up to the root.

        ``combine`` is called for a node after all nodes below it. Its results are remembered, also
        for the partial expressions made from this one with ``fill``, where only the new node and the
        nodes above it are computed. Therefore ``combine`` must depend only on its arguments and on
        data that does not change, and must not change the results it is given.

        To profit from the remembered results, pass the same function every time, e.g. a method. A
        ``lambda`` written in the call is a new function each time, so everything is computed again.

        Args:
            combine: ``combine(symbol, operands)`` returns the result for a node from its symbol and the
                results for its operands, from left to right (``()`` for a leaf).
            hole_value: The result to use for every hole; must be hashable.

        Returns:
            The result for the root.

        Examples:
            >>> def constants(symbol, operands):
            ...     return (symbol == "C") + sum(operands)
            >>> library = SymbolLibrary.default_symbols(1)
            >>> partial = PartialExpression.from_list(["C", "*", "(", "?", "+", "C", ")"], library)
            >>> partial.aggregate(constants, hole_value=0)
            2
        """
        key = (combine, hole_value)  # the results depend on both

        def result(node: _Node | None) -> R:
            if node is None:
                return hole_value
            if key not in node.results:
                node.results[key] = combine(node.symbol, tuple(result(child) for child in node.children))
            return node.results[key]

        return result(self._root)

    def to_list(self, notation: str = "infix") -> list[str]:
        """Return the tokens, with ``"?"`` for a hole.

        Args:
            notation: ``"infix"``, ``"prefix"`` or ``"postfix"``.

        Returns:
            The tokens, with the brackets of
            [Node.to_list][SRToolkit.utils.expression_tree.Node.to_list] in infix.

        Raises:
            ValueError: If ``notation`` is not one of the accepted values.
        """
        return self._to_node(self._root).to_list(_library_with_hole(self.symbol_library), notation)

    def to_expression(self, free_constants: Sequence[Constant] | None = None) -> Expression:
        """Return the finished expression.

        Args:
            free_constants: Specs of labelled constants, as for
                [Expression][SRToolkit.utils.expression.Expression].

        Returns:
            The expression.

        Raises:
            ValueError: If there are holes left, or ``free_constants`` does not fit the expression.
        """
        if self.num_holes > 0:
            raise ValueError(f"The expression is not finished: {self}.")
        return Expression.from_tree(self._to_node(self._root), self.symbol_library, free_constants)

    def __str__(self) -> str:
        """Return the infix tokens joined without spaces, with ``"?"`` for a hole."""
        return "".join(self.to_list())

    def __repr__(self) -> str:
        return f"PartialExpression({str(self)!r})"

    def _path(self, hole: int) -> list[tuple[_Node, int]]:
        """Return the nodes from the root to the parent of a hole, each with the operand that leads to it."""
        if not 0 <= hole < self.num_holes:
            raise IndexError(f"There is no hole {hole}; the expression has {self.num_holes}.")
        path = []
        node = self._root
        while node is not None:
            for position, child in enumerate(node.children):
                inside = 1 if child is None else child.num_holes
                if hole < inside:
                    break
                hole -= inside
            path.append((node, position))
            node = child
        return path

    def _to_node(self, node: _Node | None) -> Node:
        """Return a subtree as a ``Node``, with ``"?"`` leaves for holes."""
        if node is None:
            return Node(HOLE)
        operands = [self._to_node(child) for child in node.children]
        left = operands[0] if len(operands) > 0 else None
        right = operands[1] if len(operands) > 1 else None
        return Node(node.symbol, left=left, right=right)
