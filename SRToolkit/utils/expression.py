"""The [Expression][SRToolkit.utils.expression.Expression] class: an expression with its free-constant specs.

An ``Expression`` is the form that functions accept besides token lists. It holds the tokens, the
symbol library they are written in and the specs of its labelled constants (see
[free_constants][SRToolkit.utils.free_constants]), and computes its tree and other facts once, so an
expression used several times is parsed once. [canonicalise][SRToolkit.utils.expression.canonicalise]
rewrites how an expression's constants are written.

A function given an ``Expression`` and ``symbol_library=None`` uses the expression's own library; a
function given another library reads the expression's tokens in that library (it is rebuilt there).
Functions that rewrite an expression
([simplify][SRToolkit.utils.expression_simplifier.simplify],
[fold][SRToolkit.utils.expression_simplifier.fold], ``canonicalise``) return an ``Expression`` in
its library, the given one itself if nothing changes. Stored results are tokens:
[ModelResult.expr][SRToolkit.utils.types.ModelResult] and saved files hold tokens, with the specs
alongside.
"""

import itertools
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from .expression_tree import (
    ExpressionParseError,
    Node,
    _check_tokens,
    _constant_indices,
    _parameter_labels,
    tokens_to_tree,
)
from .free_constants import Constant, _check_default_constant, _spec_key, _specs_by_label
from .symbol_library import SymbolLibrary


class Expression:
    """An immutable expression in a symbol library, with its free-constant specs.

    An expression holds its infix tokens, the library they are written in and the specs of its
    labelled constants. Build one from tokens or with
    [from_tree][SRToolkit.utils.expression.Expression.from_tree]. Functions that take an expression
    accept a token list (an expression without specs) or an ``Expression``, so an expression used
    several times is parsed once.

    Built without parsing: a malformed expression can be built;
    [parses][SRToolkit.utils.expression.Expression.parses] is ``False`` and
    [tree][SRToolkit.utils.expression.Expression.tree] raises.

    Args:
        tokens: The expression as a list or tuple of infix token strings.
        symbol_library: The library the tokens are written in. ``None`` uses the active or default
            library, fixed when the expression is built.
        free_constants: A sequence of [Constant][SRToolkit.utils.free_constants.Constant] specs of
            labelled constants of the expression, in any order. ``None`` or empty: none; every
            parameter is fitted under the default spec given to
            [resolve][SRToolkit.utils.expression.Expression.resolve].

    Raises:
        TypeError: If ``tokens`` is not a list or tuple of token strings, or ``free_constants`` is
            not a sequence of ``Constant``.
        ValueError: If a spec has no label, two specs share a label, or a spec's label is not a
            labelled constant of the expression.

    See Also:
        - [Constant][SRToolkit.utils.free_constants.Constant]: the spec type of ``free_constants``.
        - [canonicalise][SRToolkit.utils.expression.canonicalise]: one form for the constants.
        - [PartialExpression][SRToolkit.utils.partial_expression.PartialExpression]: an unfinished
          expression, built one symbol at a time.

    Examples:
        >>> sl = SymbolLibrary.default_symbols(2)
        >>> g = Constant(label="C_0", value=9.81, fixed=True)
        >>> expr = Expression(["C", "*", "X_1", "+", "C_0", "*", "X_0", "-", "C_0"], sl, [g])
        >>> expr.num_parameters, expr.parameter_labels, expr.variables
        (2, (None, 'C_0'), ('X_1', 'X_0'))
        >>> expr.free_constants
        (Constant(label='C_0', prior=None, bounds=None, value=9.81, fixed=True),)
        >>> Expression(["X_0", "+"], sl).parses
        False

    Notes:
        Two expressions are equal, and hash equally, if their tokens are equal and their specs are
        equal as values, in any order, whatever their libraries. An expression never equals a token
        list. ``str`` joins the tokens with no separator (``sin(X_0)``).
    """

    __slots__ = (
        "_tokens",
        "_symbol_library",
        "_free_constants",
        "_spec_key",
        "_tree",
        "_parse_error",
        "_parameter_labels",
        "_variables",
        "_latex",
    )

    def __init__(
        self,
        tokens: list[str] | tuple[str, ...],
        symbol_library: SymbolLibrary | None = None,
        free_constants: Sequence[Constant] | None = None,
    ) -> None:
        if isinstance(tokens, tuple):
            tokens = list(tokens)
        _check_tokens(tokens, "tokens")
        self._tokens = tuple(tokens)
        self._symbol_library = SymbolLibrary.get_or_default() if symbol_library is None else symbol_library
        if free_constants is not None and (
            isinstance(free_constants, Constant) or not isinstance(free_constants, Sequence)
        ):
            raise TypeError(f"free_constants must be a sequence of Constant, got {type(free_constants).__name__}.")
        for spec in free_constants or ():
            if not isinstance(spec, Constant):
                hint = " Build specs from dicts with Constant.from_dict." if isinstance(spec, dict) else ""
                raise TypeError(f"free_constants must contain only Constant, but contains {type(spec).__name__}.{hint}")
        self._free_constants = tuple(free_constants or ())
        self._spec_key: str | None = None
        self._tree: Node | None = None
        self._parse_error: ExpressionParseError | None = None
        self._parameter_labels: tuple[str | None, ...] | None = None
        self._variables: tuple[str, ...] | None = None
        self._latex: str | None = None
        if self._free_constants:
            _specs_by_label(self._free_constants, self.parameter_labels)

    @classmethod
    def from_tree(
        cls,
        tree: Node,
        symbol_library: SymbolLibrary | None = None,
        free_constants: Sequence[Constant] | None = None,
    ) -> "Expression":
        """Build an expression from a tree.

        Equal to the expression built from
        [tree.to_list(symbol_library)][SRToolkit.utils.expression_tree.Node.to_list].

        Args:
            tree: The expression tree.
            symbol_library: As for the constructor.
            free_constants: As for the constructor.

        Returns:
            The expression.

        Raises:
            TypeError: If ``tree`` is not a [Node][SRToolkit.utils.expression_tree.Node], or
                ``free_constants`` is not a sequence of ``Constant``.
            ExpressionParseError: If a symbol of the tree is neither a number nor in the library.
            ValueError: As for the constructor.

        See Also:
            - [tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree]: the reverse direction.

        Examples:
            >>> tree = Node("+", left=Node("X_0"), right=Node("1"))
            >>> Expression.from_tree(tree, SymbolLibrary.default_symbols(1)).tokens
            ('X_0', '+', '1')
        """
        if not isinstance(tree, Node):
            raise TypeError(f"tree must be a Node, got {type(tree).__name__}.")
        if symbol_library is None:
            symbol_library = SymbolLibrary.get_or_default()
        return cls(tree.to_list(symbol_library), symbol_library, free_constants)

    @property
    def tokens(self) -> tuple[str, ...]:
        """The infix tokens."""
        return self._tokens

    @property
    def symbol_library(self) -> SymbolLibrary:
        """The symbol library the tokens are written in."""
        return self._symbol_library

    @property
    def free_constants(self) -> tuple[Constant, ...]:
        """The specs of labelled constants, in the given order, as a tuple; empty if there are none."""
        return self._free_constants

    @property
    def tree(self) -> Node:
        """The expression tree, shared by every user of the expression, so do not change it.

        Raises:
            ExpressionParseError: If the tokens are not a well-formed expression.
        """
        if self._tree is None:
            if self._parse_error is None:
                try:
                    self._tree = tokens_to_tree(list(self._tokens), self._symbol_library)
                except ExpressionParseError as e:
                    self._parse_error = ExpressionParseError(*e.args)  # kept without traceback or context
            if self._parse_error is not None:
                # A new error each time, so one raise does not change what a later one carries.
                raise ExpressionParseError(*self._parse_error.args) from None
        return self._tree  # type: ignore[return-value]

    @property
    def parses(self) -> bool:
        """Whether the tokens are a well-formed expression."""
        return self.parse_error is None

    @property
    def parse_error(self) -> ExpressionParseError | None:
        """The ``ExpressionParseError`` the tokens raise, or ``None`` if they parse."""
        try:
            self.tree
        except ExpressionParseError as e:
            return e
        return None

    @property
    def parameter_labels(self) -> tuple[str | None, ...]:
        """The label of each parameter (fixed constants included), or ``None`` for a bare constant.

        The fitted values of an expression
        ([ModelResult.parameters][SRToolkit.utils.types.ModelResult], the ``C`` argument of
        [compile_expr][SRToolkit.utils.expression_compiler.compile_expr]) are a flat array; this
        says which constant each entry belongs to, in the order of that array. A label is one entry
        however often it occurs; each bare ``C`` is its own entry.

        Examples:
            >>> expr = Expression(["C", "*", "X_0", "+", "C_5", "*", "X_1", "+", "C", "*", "C_5"])
            >>> expr.parameter_labels
            (None, 'C_5', None)
        """
        if self._parameter_labels is None:
            self._parameter_labels = tuple(_parameter_labels(list(self._tokens), self._symbol_library))
        return self._parameter_labels

    @property
    def num_parameters(self) -> int:
        """The number of free parameters (fixed constants included), the length of the parameter vector."""
        return len(self.parameter_labels)

    @property
    def variables(self) -> tuple[str, ...]:
        """The variable tokens the expression uses, each once, in order of first appearance."""
        if self._variables is None:
            sl = self._symbol_library
            self._variables = tuple(
                dict.fromkeys(t for t in self._tokens if (s := sl.get(t)) is not None and s.type == "var")
            )
        return self._variables

    def resolve(self, default_constant: Constant) -> tuple[Constant, ...]:
        """Return one complete spec per parameter.

        Each labelled constant with a spec gets that spec, with a ``prior`` or ``bounds`` of
        ``None`` taken from ``default_constant``. Every other parameter (each bare ``C``, and
        labelled constants without a spec) gets ``default_constant`` itself. Use it to see what an
        expression is fitted under, e.g. to resample the constants of a saved result.

        Args:
            default_constant: The default spec, e.g. from
                [uniform_default][SRToolkit.utils.free_constants.uniform_default].

        Returns:
            One spec per parameter, in the order of
            [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels]; ``label``
            is ``None`` for every parameter that uses the default spec. Empty if the expression has
            no parameters.

        Raises:
            ValueError: If ``default_constant`` does not have ``prior`` and ``bounds`` set and no
                ``label``, ``value`` or ``fixed``, or a spec that is not fixed has a ``value``
                outside the bounds it takes from ``default_constant``.

        See Also:
            - [uniform_default][SRToolkit.utils.free_constants.uniform_default]: a default spec.

        Examples:
            >>> from SRToolkit.utils.free_constants import uniform_default
            >>> spec = Constant(label="C_1", value=2.0, fixed=True)
            >>> expr = Expression(["C", "*", "X_0", "+", "C_1"], free_constants=[spec])
            >>> [(s.label, s.value, s.bounds) for s in expr.resolve(uniform_default((-5.0, 5.0)))]
            [(None, None, (-5.0, 5.0)), ('C_1', 2.0, (-5.0, 5.0))]
        """
        _check_default_constant(default_constant)
        d = default_constant
        specs = {spec.label: spec for spec in self._free_constants}
        resolved = []
        for label in self.parameter_labels:
            given = specs.get(label)
            if given is None:
                resolved.append(d)
                continue
            try:
                resolved.append(
                    replace(
                        given,
                        prior=d.prior if given.prior is None else given.prior,
                        bounds=d.bounds if given.bounds is None else given.bounds,
                    )
                )
            except ValueError as e:  # a free value outside the inherited bounds
                raise ValueError(f"'free_constants': {e}") from None
        return tuple(resolved)

    def to_latex(self) -> str:
        """Return the expression as a LaTeX string.

        Constants are numbered as in [Node.to_latex][SRToolkit.utils.expression_tree.Node.to_latex],
        but symbols are written with the expression's own library, so no active library is needed.

        Returns:
            A LaTeX string of the form ``$...$``.

        Raises:
            ExpressionParseError: If the tokens are not a well-formed expression.
        """
        if self._latex is None:
            self._latex = self.tree.to_latex(self._symbol_library)
        return self._latex

    def _key(self) -> tuple[tuple[str, ...], str]:
        # Tokens and spec key: what equality and hashing compare.
        if self._spec_key is None:
            self._spec_key = _spec_key(self._free_constants)
        return self._tokens, self._spec_key

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Expression) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        if self._free_constants:
            return f"Expression({list(self._tokens)!r}, free_constants={self._free_constants!r})"
        return f"Expression({list(self._tokens)!r})"

    def __str__(self) -> str:
        return "".join(self._tokens)

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (list(self._tokens), self._symbol_library, self._free_constants or None)


def canonicalise(
    expr: list[str] | tuple[str, ...] | Expression, symbol_library: SymbolLibrary | None = None
) -> Expression:
    """Rewrite the free constants of an expression in a canonical way.

    A parameter that occurs once is written bare (``C``, the library's constant symbol); one that
    occurs more than once is labelled, numbered by its 0-based position in the parameter vector (see
    [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels]). Expressions that
    differ only in how their constants are written then have one form. The parameter vector keeps
    its length and order, and applying the rewrite again changes nothing.

    Args:
        expr: The expression, as a token list or an
            [Expression][SRToolkit.utils.expression.Expression] without specs.
        symbol_library: Symbol library used to recognise constants. ``None`` uses the expression's
            own library, or the active or default one for a token list.

    Returns:
        The canonical expression, in ``symbol_library`` if given, else in the library of ``expr``.
        An ``Expression`` that does not change is returned itself.

    Raises:
        TypeError: If ``expr`` is neither a list or tuple of token strings nor an ``Expression``.
        ValueError: If ``expr`` has specs: the rewrite drops the labels they refer to.

    See Also:
        - [simplify][SRToolkit.utils.expression_simplifier.simplify]: rewrites the whole expression
          to a simpler form.
        - [Expression.parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels]: the
          parameter order the labels follow.

    Examples:
        >>> str(canonicalise(["C_0", "*", "X_0", "+", "C_1", "*", "X_1"]))
        'C*X_0+C*X_1'
        >>> str(canonicalise(["C", "*", "X_0", "+", "C_5", "*", "X_1", "+", "C_5"]))
        'C*X_0+C_1*X_1+C_1'
    """
    expr = _as_expression(expr, symbol_library)
    if expr.free_constants:
        raise ValueError("canonicalise drops the labels that the specs of expr refer to; give it one without specs.")
    sl = expr.symbol_library
    tokens = list(expr.tokens)
    symbol = sl.constant_symbol
    indices = _constant_indices(tokens, sl)
    names = _constant_names(sl, len(set(indices)))
    counts = Counter(indices)
    occurrences = iter(indices)
    result = []
    for token in tokens:
        if (s := sl.get(token)) is not None and s.type == "const":
            index = next(occurrences)
            result.append(names[index] if counts[index] > 1 else str(symbol))
        else:
            result.append(token)
    return expr if tuple(result) == expr.tokens else Expression(result, sl)


def _constant_names(symbol_library: SymbolLibrary, n: int, used: Collection[str | None] = ()) -> list[str]:
    # The first n labels of constants that are neither symbols of the library nor in used.
    labels = (f"{symbol_library.constant_symbol}_{k}" for k in itertools.count())
    free = (label for label in labels if label not in symbol_library.symbols and label not in used)
    return list(itertools.islice(free, n))


def _label_constants(expr: Expression) -> Expression:
    # expr with each bare constant labelled, in order, with the first labels it does not use yet.
    sl, labels = expr.symbol_library, expr.parameter_labels
    names = iter(_constant_names(sl, labels.count(None), used=labels))
    tokens = [next(names) if token == sl.constant_symbol else token for token in expr.tokens]
    return Expression(tokens, sl, expr.free_constants)


def _with_fixed_constants(expr: Expression, values: np.ndarray) -> Expression:
    # expr with every parameter fixed at its value; bare constants are labelled to give them a spec.
    expr = _label_constants(expr)
    specs = [Constant(label=name, value=float(value), fixed=True) for name, value in zip(expr.parameter_labels, values)]
    return Expression(expr.tokens, expr.symbol_library, specs)


def _as_expression(expr: Any, symbol_library: SymbolLibrary | None = None, name: str = "expr") -> Expression:
    """Return a token list or an [Expression][SRToolkit.utils.expression.Expression] as an ``Expression``.

    An ``Expression`` in another library object is rebuilt in ``symbol_library``.

    Returns:
        ``expr`` itself if it is an ``Expression`` in ``symbol_library``, otherwise a new ``Expression``.

    Raises:
        TypeError: If ``expr`` is not a token list or an ``Expression`` (e.g. a ``Node``).
    """
    if isinstance(expr, Expression):
        if symbol_library is None or expr.symbol_library is symbol_library:
            return expr
        return Expression(list(expr.tokens), symbol_library, expr.free_constants)
    if isinstance(expr, Node):
        raise TypeError(
            f"{name} must be a list of token strings or an Expression; wrap a Node with Expression.from_tree."
        )
    if isinstance(expr, tuple):
        expr = list(expr)
    if not isinstance(expr, list):
        raise TypeError(f"{name} must be a list of token strings or an Expression, got {type(expr).__name__}.")
    _check_tokens(expr, name)
    return Expression(expr, symbol_library)
