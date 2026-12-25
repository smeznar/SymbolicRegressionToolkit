"""Constraints that a candidate expression must, or should, satisfy.

An [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint] checks a
candidate expression at one or both of two points of its evaluation:

- [pre_check][SRToolkit.utils.expression_constraints.ExpressionConstraint.pre_check] looks at the
  expression itself, before it is scored: its length, its symbols, its structure. It reads no data.
- [post_check][SRToolkit.utils.expression_constraints.ExpressionConstraint.post_check] looks at the
  scored model, a [ModelResult][SRToolkit.utils.types.ModelResult] with the fitted parameters,
  e.g. to require that the fitted model's output stays non-negative.

A constraint implements one of the checks or both. A check it does not implement keeps the base
class's default, which returns a [CheckResult][SRToolkit.utils.types.CheckResult] with
``implemented=False``; the evaluator skips it. Each check returns whether the expression passed, a
short message, and an ``amount`` saying how far outside the constraint it is (e.g. ``3`` for three
tokens too many). Amounts of different constraints are in different units and are not comparable.

## Data and setup

A constraint receives the data it owns at construction (limits, units, evaluation points), and
saves it with [to_dict][SRToolkit.utils.expression_constraints.ExpressionConstraint.to_dict]. The
symbol library comes through
[setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup] and is not saved; the
[Evaluator][SRToolkit.evaluation.evaluator.Evaluator] calls ``setup`` in its constructor. Every
built-in constraint needs the library: to use one on its own, call ``setup`` first, or its
implemented checks raise ``RuntimeError``.

## Required and advisory constraints

The same constraint can play two roles; the evaluator list it is registered in decides which:

- **Required** constraints belong to the objective (``required_constraints``). An expression that
  fails one gets the status ``"rejected"`` and the error ``+inf``. Use them for restrictions every
  approach must respect, e.g. to compare approaches on the same search space.
- **Advisory** constraints describe the search space the task suggests (``advisory_constraints``).
  An approach may use them or ignore them. The evaluator records each failed advisory check in
  ``ModelResult.advisory_violations`` but does not change the score.

A check that raises counts as failed; the [Evaluator][SRToolkit.evaluation.evaluator.Evaluator]
describes how the error is recorded. Penalties are not part of the evaluator: a custom
[RankingFunction][SRToolkit.evaluation.ranking.RankingFunction] can hold constraints and combine
their ``amount``s into its score.

## Unfinished expressions

An approach that writes an expression one symbol at a time would like to know which symbols can still
lead to a valid one. ``pre_check`` cannot tell: an expression that must contain every variable fails
until its last variable is written. For this, a constraint can implement a third, optional check:
[partial_check][SRToolkit.utils.expression_constraints.ExpressionConstraint.partial_check] looks at a
[PartialExpression][SRToolkit.utils.partial_expression.PartialExpression], a tree with holes, and
fails only if **no** way of filling the holes gives an expression that passes ``pre_check``.

If in doubt, let it pass. A ``partial_check`` that passes too often only wastes some work, since the
finished expression is still checked. One that fails too often hides valid expressions from the
search, and nothing in the results shows it.

[allowed_symbols][SRToolkit.utils.expression_constraints.allowed_symbols] turns the checks of several
constraints into the symbols that may be written next. Every built-in constraint takes part except
[OutputBounds][SRToolkit.utils.expression_constraints.OutputBounds], which needs the fitted model.
Constraints without a ``partial_check`` allow every symbol. Each constraint is judged on its own, so
all of them together may leave no symbol, and the approach decides what to do then.

## Input forms of pre_check

The evaluator passes ``pre_check`` an [Expression][SRToolkit.utils.expression.Expression]. A
constraint reads what it needs from it, e.g. ``expr.tokens``, ``expr.tree`` or
``expr.num_parameters``, and must not modify the tree, which other constraints share. Used on their
own, the built-in constraints also accept an infix token list. The expression must be well-formed:
for a malformed one, constraints that read the tree raise
[ExpressionParseError][SRToolkit.utils.expression_tree.ExpressionParseError].

Tokens are not checked against the symbol library, beyond what a constraint's ``setup`` validates:
the expression's tokens and the symbols a constraint is given (e.g. by
[MaxSymbolCount][SRToolkit.utils.expression_constraints.MaxSymbolCount] or
[NoNesting][SRToolkit.utils.expression_constraints.NoNesting]) are accepted as is and assumed to
come from the library.

## Built-in constraints

| Constraint | Check | Fails when |
|---|---|---|
| [MaxConstants][SRToolkit.utils.expression_constraints.MaxConstants] | pre | more free constants (bare constants plus distinct labelled constants) than the limit |
| [MaxTreeDepth][SRToolkit.utils.expression_constraints.MaxTreeDepth] | pre | the tree is higher than the limit (a single leaf has height 1) |
| [MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize] | pre | the tree has more nodes (symbols, without brackets) than the limit |
| [RequiredVariables][SRToolkit.utils.expression_constraints.RequiredVariables] | pre | a required variable does not occur, or the tree has more nodes than ``max_size``, if given |
| [MaxSymbolCount][SRToolkit.utils.expression_constraints.MaxSymbolCount] | pre | a symbol, or a group of symbols together, occurs more often than the limit |
| [NoNesting][SRToolkit.utils.expression_constraints.NoNesting] | pre | a symbol of a group occurs below a symbol of the group, the same symbol included |
| [OutputBounds][SRToolkit.utils.expression_constraints.OutputBounds] | post | the fitted model's output leaves the bounds at one of the given points |
| [ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits] | pre | the expression mixes physical units, or its unit is not the target's |

Expression constraints are separate from the
[GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint]s that prune a grammar's
derivations: an expression constraint checks the expression itself and is part of the task, a
grammar constraint is a tool of an approach that generates expressions from a grammar.

## Writing your own constraint

Subclass [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint] and
implement ``pre_check``, ``post_check`` or both, and optionally ``partial_check``. To save it with a
dataset or an experiment, also override ``to_dict`` and ``from_dict``, as the built-in constraints do: see
[MaxSymbolCount][SRToolkit.utils.expression_constraints.MaxSymbolCount] for plain arguments and
[OutputBounds][SRToolkit.utils.expression_constraints.OutputBounds] for an array, saved through
[serialization][SRToolkit.utils.serialization]:

```python
from SRToolkit.utils.expression_constraints import ExpressionConstraint
from SRToolkit.utils.types import CheckResult


class ForbidSymbol(ExpressionConstraint):
    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def pre_check(self, expr):
        n = expr.tokens.count(self.symbol)
        if n == 0:
            return CheckResult()
        return CheckResult(passed=False, message=f"uses {self.symbol!r}", amount=n)

    def partial_check(self, partial):  # optional
        return CheckResult(passed=partial.count(self.symbol) == 0)

    def to_dict(self):
        return {**super().to_dict(), "symbol": self.symbol}

    @classmethod
    def from_dict(cls, d):
        return cls(d["symbol"])
```

[from_dict][SRToolkit.utils.expression_constraints.ExpressionConstraint.from_dict] imports the class
by its saved path, so user-defined constraints load without being registered anywhere. Define the
class at module level in an importable module, not in ``__main__``, a notebook or a function.
"""

from __future__ import annotations

import copy
import math
import re
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..bundle._relocate import _auto_bind, _import_class
from .expression import Expression, _as_expression
from .expression_compiler import compile_expr
from .expression_tree import Node, _constant_indices, is_float
from .partial_expression import _ARITY, PartialExpression
from .serialization import from_json_safe, to_json_safe
from .symbol_library import SymbolLibrary
from .types import LIT, VAR, CheckResult, ModelResult
from .units import Unit, UnitRule

if TYPE_CHECKING:  # background_knowledge imports this module
    from ..dataset.background_knowledge import BackgroundKnowledge

_DIMENSIONLESS = Unit()


class _UnitConflict(Exception):
    # Raised by ConsistentUnits._unit at the first conflict; its text is the check's message.
    pass


def _number_token(node: Node) -> bool:
    # A leaf whose token is a finite number (the exponent of UnitRule.EXPONENT that scales the base).
    if node.left is not None or node.right is not None or not is_float(node.symbol):
        return False
    return math.isfinite(float(node.symbol))


def _leaf_unit(token: str, variable_units: Mapping[str, Unit], named_constant_units: Mapping[str, Unit]) -> Unit:
    # Unit of a leaf: a variable's or named constant's unit; free constants, numbers and named
    # constants without a unit are dimensionless. Shared with the grammar's DimensionalConsistency.
    if token in variable_units:
        return variable_units[token]
    return named_constant_units.get(token, _DIMENSIONLESS)


def _count(n: int, word: str) -> str:
    # "<n> <word>", with an "s" added unless n is 1: _count(1, "token") -> "1 token".
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _arity(token: str, symbol_library: SymbolLibrary) -> int:
    # Number of operands of a symbol of the library.
    return _ARITY.get(symbol_library[token].type, 0)


def _occurrences(counts: Mapping[str, int], symbols: Iterable[str | None], symbol_library: SymbolLibrary) -> int:
    # How often the symbols occur together, given how often each token occurs. A labelled constant
    # (C_1) counts once however often it occurs, whether symbols lists it or the free constant (C).
    symbols = set(symbols)
    n = 0
    for token, count in counts.items():
        symbol = symbol_library.get(token)
        if symbol is None or symbol.type != "const":
            n += count if token in symbols else 0
        elif symbol_library.constant_symbol in symbols:
            n += count if token in symbol_library.symbols else 1
        elif token in symbols:
            n += 1
    return n


def _predict(model: ModelResult, points: np.ndarray, symbol_library: SymbolLibrary) -> np.ndarray | str:
    # Output of the fitted model at ``points``: compiles model.expr and evaluates it with
    # model.parameters, with NumPy warnings suppressed. Returns a message instead of an array if
    # the expression has free constants but model.parameters is None ("no fitted parameters") or
    # has the wrong length ("<n> fitted parameters, expression has <m> constants"). Shared by
    # post-check constraints.
    n_constants = len(set(_constant_indices(model.expr, symbol_library)))
    if model.parameters is None:
        if n_constants > 0:
            return "no fitted parameters"
        constants = None
    else:
        constants = np.asarray(model.parameters, dtype=float).ravel()
        if constants.size != n_constants:
            return f"{_count(constants.size, 'fitted parameter')}, expression has {_count(n_constants, 'constant')}"
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        output = compile_expr(model.expr, symbol_library)(points, constants)
        return np.broadcast_to(np.asarray(output, dtype=float), (points.shape[0],))


def _require_setup(constraint: ExpressionConstraint) -> SymbolLibrary:
    # Returns constraint.symbol_library, or raises RuntimeError naming the class if setup has not
    # been called. Used by every built-in check.
    if constraint.symbol_library is None:
        raise RuntimeError(f"{type(constraint).__name__}: call setup(symbol_library) before checking expressions.")
    return constraint.symbol_library


def _set_up_copy(constraint: ExpressionConstraint, symbol_library: SymbolLibrary) -> ExpressionConstraint:
    # A shallow copy of constraint (data such as OutputBounds.points is shared) with setup called
    # on it, so the given instance is not changed. Exceptions from setup propagate.
    duplicate = copy.copy(constraint)
    duplicate.setup(symbol_library)
    return duplicate


def _bound(value: Any, unbounded: float, name: str, n_points: int) -> float | np.ndarray | None:
    # OutputBounds bound: None stays None; a scalar becomes a float, an array a float array of one
    # entry per point; a bound equal to ``unbounded`` (+-inf) everywhere becomes None. NaN, or an
    # array of the wrong shape, raises ValueError.
    if value is None:
        return None
    bound = np.asarray(value, dtype=float)
    if bound.ndim == 0:
        scalar = float(bound)
        if np.isnan(scalar):
            raise ValueError(f"OutputBounds: {name} must not be NaN.")
        if scalar == -unbounded:
            raise ValueError(f"OutputBounds: {name} must not be {-unbounded}: the interval would be empty.")
        return None if scalar == unbounded else scalar
    if bound.shape != (n_points,):
        raise ValueError(
            f"OutputBounds: {name} must be a scalar or a 1-D array with one entry per point ({n_points}), "
            f"got shape {bound.shape}."
        )
    if np.any(np.isnan(bound)):
        raise ValueError(f"OutputBounds: {name} must not contain NaN.")
    if np.any(bound == -unbounded):
        raise ValueError(f"OutputBounds: {name} must not contain {-unbounded}: the interval would be empty.")
    return None if np.all(bound == unbounded) else bound


def _validate_limit(limit: int, name: str, allow_negative: bool = False, what: str = "the limit") -> int:
    # Returns ``limit`` as an int if it is an int or numpy integer (bool rejected) and, unless
    # ``allow_negative``, non-negative; else raises ValueError naming ``name`` (the constraint class
    # or setting). Shared by the built-in limits and, with allow_negative=True (a negative value
    # disables the limit), by Evaluator for max_constants / max_expr_length.
    if isinstance(limit, (bool, np.bool_)) or not isinstance(limit, (int, np.integer)):
        kind = "an int (a negative value disables the limit)" if allow_negative else "a non-negative int"
        raise ValueError(f"{name}: {what} must be {kind}, got {limit!r}.")
    if limit < 0 and not allow_negative:
        raise ValueError(f"{name}: {what} must be a non-negative int, got {limit!r}.")
    return int(limit)


class ExpressionConstraint:
    """Base class for constraints on candidate expressions.

    Subclasses take the data they own as constructor arguments and implement
    [pre_check][SRToolkit.utils.expression_constraints.ExpressionConstraint.pre_check],
    [post_check][SRToolkit.utils.expression_constraints.ExpressionConstraint.post_check] or both, and
    optionally [partial_check][SRToolkit.utils.expression_constraints.ExpressionConstraint.partial_check].
    A subclass constructor need not call ``super().__init__()``. See
    [expression_constraints][SRToolkit.utils.expression_constraints] for the roles a constraint can
    play and how to write one.

    Attributes:
        symbol_library: The symbol library given to
            [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup], or ``None``
            before setup.

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> c = MaxConstants(1)
        >>> c.setup(SymbolLibrary.default_symbols(1))
        >>> r = c.pre_check(["C", "*", "X_0", "+", "C"])
        >>> r.passed, r.message, r.amount
        (False, '2 constants, limit 1', 1.0)
    """

    symbol_library: SymbolLibrary | None = None

    def setup(self, symbol_library: SymbolLibrary) -> None:
        """Give the constraint the symbol library its expressions are written in.

        The evaluator calls it in its constructor. Subclasses that override it, e.g. to validate
        their data against the library, call ``super().setup(symbol_library)``.

        Args:
            symbol_library: The symbol library.
        """
        self.symbol_library = symbol_library

    def pre_check(self, expr: list[str] | Expression) -> CheckResult:
        """Check an expression before it is scored.

        Must not change ``expr.tree``, which the other constraints share.

        Args:
            expr: A well-formed expression. The evaluator passes an
                [Expression][SRToolkit.utils.expression.Expression]; the built-in constraints also
                accept an infix token list.

        Returns:
            The outcome; ``CheckResult()`` if the expression passes. The base implementation checks
            nothing and returns a result with ``implemented=False``.

        Raises:
            RuntimeError: If the constraint needs the symbol library and
                [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup] has not
                been called (every built-in constraint needs it).
            ExpressionParseError: If ``expr`` is malformed and the constraint reads its tree.
        """
        return CheckResult(implemented=False, message=f"{type(self).__name__} implements no pre_check")

    def post_check(self, model: ModelResult) -> CheckResult:
        """Check a scored model.

        The evaluator calls it only for models with status ``"ok"``. ``model.parameters`` holds the
        fitted constants, or ``None`` if the ranking fits none (e.g. BED). Must not modify
        ``model``.

        Args:
            model: The scored model: its ``expr``, ``parameters``, ``error``, ``ranking_data`` and
                ``status``.

        Returns:
            The outcome; ``CheckResult()`` if the model passes. The base implementation checks
            nothing and returns a result with ``implemented=False``.

        Raises:
            RuntimeError: If the constraint needs the symbol library and
                [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup] has not
                been called.
        """
        return CheckResult(implemented=False, message=f"{type(self).__name__} implements no post_check")

    def partial_check(self, partial: PartialExpression) -> CheckResult:
        """Check whether an unfinished expression can still become valid.

        Must fail only if no way of filling the holes gives an expression that passes ``pre_check``;
        if in doubt, let it pass. Without holes it must agree with ``pre_check`` on
        ``partial.to_expression()``.

        Args:
            partial: The unfinished expression.

        Returns:
            The outcome. Only ``passed`` matters; the built-in constraints give no message or amount.
            The base implementation checks nothing and returns a result with ``implemented=False``.

        Raises:
            RuntimeError: If the constraint needs the symbol library and
                [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup] has not
                been called.

        See Also:
            - [PartialExpression.aggregate][SRToolkit.utils.partial_expression.PartialExpression.aggregate]:
              collect information about the whole expression.
        """
        return CheckResult(implemented=False, message=f"{type(self).__name__} implements no partial_check")

    def allowed_symbols(self, partial: PartialExpression, hole: int = 0) -> set[str]:
        """Return the symbols of the library that this constraint allows in a hole.

        The base implementation tries every symbol with ``partial_check``. Override it only to be
        faster; the result must be the same, so it is empty if ``partial`` fails already.

        Args:
            partial: The unfinished expression.
            hole: The number of the hole.

        Returns:
            The allowed symbols, all of them if the constraint has no ``partial_check``. Numbers and
            labelled constants are never listed, even if they are allowed; to check one, call
            ``partial_check`` on ``partial.fill(symbol, hole)``.
        """
        symbols = set(partial.symbol_library)
        if type(self).partial_check is ExpressionConstraint.partial_check:
            return symbols
        return {s for s in symbols if self.partial_check(partial.fill(s, hole)).passed}

    def describe(self) -> str:
        """Return a short phrase saying what the constraint requires, for people and LLM prompts.

        [BackgroundKnowledge.describe][SRToolkit.dataset.background_knowledge.BackgroundKnowledge.describe]
        lists it under "Enforced constraints" or "Hints". The built-ins return a phrase such as
        ``"at most 8 free constants"``; the base implementation renders ``ClassName(key=value, ...)``
        from [to_dict][SRToolkit.utils.expression_constraints.ExpressionConstraint.to_dict].

        Returns:
            The phrase.

        Examples:
            >>> MaxTreeDepth(4).describe()
            'expression tree at most 4 levels deep'
        """
        d = self.to_dict()
        args = ", ".join(f"{k}={v!r}" for k, v in d.items() if k != "constraint_class")
        return f"{type(self).__name__}({args})"

    def summary(self) -> dict:
        """Return what the constraint requires as a plain record, the structured form of ``describe``.

        A record is a JSON-safe dict with a ``"kind"`` key naming the constraint in snake_case and
        its parameters under readable keys, e.g. ``{"kind": "max_tree_depth", "limit": 4}``. Unlike
        ``to_dict`` it is for reading, not for rebuilding: it has no class path and leaves out
        bulky data such as evaluation points.

        Returns:
            The record.

        Examples:
            >>> NoNesting(["sin", "cos"]).summary()
            {'kind': 'no_nesting', 'symbols': ['cos', 'sin']}
        """
        d = {k: v for k, v in self.to_dict().items() if k != "constraint_class"}
        kind = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", type(self).__name__).lower()  # MaxTreeDepth -> max_tree_depth
        return {"kind": kind, **d}

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary from which ``from_dict`` can rebuild this constraint.

        Subclasses with constructor arguments call ``super().to_dict()`` and add them. The symbol
        library is not saved.

        Returns:
            A dictionary with the key ``"constraint_class"`` (the fully qualified class path) and
            the constructor arguments.

        See Also:
            - [to_json_safe][SRToolkit.utils.serialization.to_json_safe]: encode arrays and tuples
              among the arguments.

        Examples:
            >>> MaxConstants(4).to_dict()
            {'constraint_class': 'SRToolkit.utils.expression_constraints.MaxConstants', 'limit': 4}
        """
        return {"constraint_class": f"{type(self).__module__}.{type(self).__qualname__}"}

    @classmethod
    def from_dict(cls, d: dict) -> ExpressionConstraint:
        """Rebuild a constraint from the output of ``to_dict``.

        Called on the base class, it imports the class named by ``d["constraint_class"]`` and calls
        that class's ``from_dict``, so built-in and user-defined constraints load the same way.
        Subclasses must override it. The rebuilt constraint is not set up.

        A ``MaxTokens`` constraint saved by version 2.0 is loaded as a
        [MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize] with the same limit, which
        does not count brackets, and a ``UserWarning`` says so.

        Args:
            d: A dictionary produced by ``to_dict``, possibly after a JSON round trip.

        Returns:
            The rebuilt constraint.

        Raises:
            ImportError: If the named class cannot be imported.
            TypeError: If the named class is not an expression constraint.
            NotImplementedError: If the subclass does not override ``from_dict``.

        Examples:
            >>> c = ExpressionConstraint.from_dict(MaxTreeSize(20).to_dict())
            >>> type(c).__name__, c.limit
            ('MaxTreeSize', 20)
        """
        if cls is ExpressionConstraint:
            d = _auto_bind(d)
            if d["constraint_class"] == f"{__name__}.MaxTokens":  # saved by version 2.0
                warnings.warn(
                    f"MaxTokens({d['limit']}) is loaded as MaxTreeSize({d['limit']}), which does not count brackets.",
                    UserWarning,
                    stacklevel=2,
                )
                return MaxTreeSize(d["limit"])
            return _import_class(d["constraint_class"], "constraint", ExpressionConstraint).from_dict(d)
        raise NotImplementedError(f"{cls.__name__}.from_dict is not implemented.")


def allowed_symbols(constraints: Iterable[ExpressionConstraint], partial: PartialExpression, hole: int = 0) -> set[str]:
    """Return the symbols that every constraint allows in a hole of an unfinished expression.

    Args:
        constraints: The constraints, already set up. Those without a ``partial_check`` allow every symbol.
        partial: The unfinished expression.
        hole: The number of the hole; the default is the next one in prefix order.

    Returns:
        The allowed symbols of ``partial.symbol_library``; empty if no symbol satisfies all
        constraints. Numbers and labelled constants are never listed, even if they are allowed.

    Raises:
        IndexError: If there is no such hole, e.g. because the expression is finished.

    Examples:
        >>> library = SymbolLibrary.from_symbol_list(["+", "sin", "C"], num_variables=1)
        >>> constraints = [MaxConstants(1), MaxTreeSize(4)]
        >>> for constraint in constraints:
        ...     constraint.setup(library)
        >>> partial = PartialExpression.from_list(["C", "+", "?"], library)
        >>> sorted(allowed_symbols(constraints, partial))
        ['X_0', 'sin']
    """
    partial.ancestors(hole)  # raises if there is no such hole; not every constraint looks at it
    allowed = set(partial.symbol_library)
    for constraint in constraints:
        allowed &= constraint.allowed_symbols(partial, hole)
    return allowed


class MaxConstants(ExpressionConstraint):
    """Limit the number of free constants in an expression.

    Counts free constants: each occurrence of a bare constant (``C``) is one, a labelled constant
    (``C_1``) is one however often it occurs, so ``C_1*X_0 + C_1*X_1 + C`` has 2. Named constants
    such as ``pi`` and numbers such as ``2`` are not counted. This is the check behind the
    evaluator's ``max_constants`` setting.

    Args:
        limit: The largest number of free constants allowed. ``0`` forbids them.

    Raises:
        ValueError: If ``limit`` is not a non-negative ``int``.

    Attributes:
        limit: The largest number of free constants allowed, as an ``int``.

    See Also:
        - [MaxSymbolCount][SRToolkit.utils.expression_constraints.MaxSymbolCount]: limit any
          symbol or group; counts free constants the same way.

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> c = MaxConstants(1)
        >>> c.setup(SymbolLibrary.default_symbols(1))
        >>> c.pre_check(["C_1", "*", "X_0", "+", "C_1", "+", "C"]).message
        '2 constants, limit 1'
        >>> c.pre_check(["C", "*", "X_0"]).passed
        True
    """

    def __init__(self, limit: int) -> None:
        self.limit = _validate_limit(limit, "MaxConstants")

    def pre_check(self, expr: list[str] | Expression) -> CheckResult:
        """Fail if the expression has more than ``limit`` free constants.

        Args:
            expr: A well-formed expression, as a token list or an ``Expression``.

        Returns:
            Passed if there are at most ``limit`` free constants; otherwise failed with the message
            ``"<n> constants, limit <limit>"`` (``"1 constant"`` for one) and
            ``amount = float(n - limit)``.

        Raises:
            RuntimeError: If [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup]
                has not been called.
        """
        symbol_library = _require_setup(self)
        n = _as_expression(expr, symbol_library).num_parameters
        if n <= self.limit:
            return CheckResult()
        return CheckResult(
            passed=False, message=f"{_count(n, 'constant')}, limit {self.limit}", amount=float(n - self.limit)
        )

    def partial_check(self, partial: PartialExpression) -> CheckResult:
        """Fail if there are more than ``limit`` free constants already."""
        symbol_library = _require_setup(self)
        n = _occurrences(partial.counts, {symbol_library.constant_symbol}, symbol_library)
        return CheckResult(passed=n <= self.limit)

    def allowed_symbols(self, partial: PartialExpression, hole: int = 0) -> set[str]:
        """Return all symbols, without the free constant if there are ``limit`` already; none if there are more."""
        symbol_library = _require_setup(self)
        constant = symbol_library.constant_symbol
        n = _occurrences(partial.counts, {constant}, symbol_library)
        if n > self.limit:
            return set()
        return {s for s in partial.symbol_library if not (n == self.limit and s == constant)}

    def describe(self) -> str:
        """Return ``"at most <limit> free constants"`` (``"constant"`` for a limit of 1).

        Returns:
            The phrase.
        """
        return f"at most {_count(self.limit, 'free constant')}"

    def to_dict(self) -> dict:
        """Return ``{"constraint_class": ..., "limit": limit}``.

        Returns:
            The saved form of this constraint.
        """
        return {**super().to_dict(), "limit": self.limit}

    @classmethod
    def from_dict(cls, d: dict) -> MaxConstants:
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary with the key ``"limit"``.

        Returns:
            The rebuilt constraint.

        Raises:
            KeyError: If ``d`` has no ``"limit"``.
            ValueError: If the limit is invalid.
        """
        return cls(d["limit"])


class MaxTreeDepth(ExpressionConstraint):
    """Limit the height of the expression tree.

    The height is that of [Node.height][SRToolkit.utils.expression_tree.Node.height]: a single leaf
    has height 1, and ``X_0 + C`` has height 2; brackets add nothing. Unlike the grammar constraint
    [MaxDepth][SRToolkit.utils.grammar.constraints.MaxDepth], it does not depend on how a grammar
    derives the expression.

    Args:
        limit: The largest height allowed. ``0`` rejects every expression.

    Raises:
        ValueError: If ``limit`` is not a non-negative ``int``.

    Attributes:
        limit: The largest height allowed, as an ``int``.

    See Also:
        - [MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize]: limit the number of
          nodes.

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> c = MaxTreeDepth(2)
        >>> c.setup(SymbolLibrary.default_symbols(1))
        >>> c.pre_check(["sin", "(", "X_0", "+", "C", ")"]).message
        'depth 3, limit 2'
        >>> c.pre_check(["X_0", "+", "C"]).passed
        True
    """

    def __init__(self, limit: int) -> None:
        self.limit = _validate_limit(limit, "MaxTreeDepth")

    def pre_check(self, expr: list[str] | Expression) -> CheckResult:
        """Fail if the expression tree is higher than ``limit``.

        Args:
            expr: A well-formed expression, as a token list or an ``Expression``.

        Returns:
            Passed if the height is at most ``limit``; otherwise failed with the message
            ``"depth <h>, limit <limit>"`` and ``amount = float(h - limit)``.

        Raises:
            RuntimeError: If [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup]
                has not been called.
            ExpressionParseError: If ``expr`` is malformed.
        """
        symbol_library = _require_setup(self)
        n = _as_expression(expr, symbol_library).tree.height()
        if n <= self.limit:
            return CheckResult()
        return CheckResult(passed=False, message=f"depth {n}, limit {self.limit}", amount=float(n - self.limit))

    def partial_check(self, partial: PartialExpression) -> CheckResult:
        """Fail if the tree is higher than ``limit`` already."""
        _require_setup(self)
        return CheckResult(passed=partial.min_height <= self.limit)

    def allowed_symbols(self, partial: PartialExpression, hole: int = 0) -> set[str]:
        """Return all symbols, or only those without operands if the hole is at the lowest level allowed."""
        library = _require_setup(self)
        if partial.min_height > self.limit:
            return set()
        if len(partial.ancestors(hole)) + 1 < self.limit:
            return set(library)
        return {s for s in library if _arity(s, library) == 0}

    def describe(self) -> str:
        """Return ``"expression tree at most <limit> levels deep"`` (``"level"`` for a limit of 1).

        Returns:
            The phrase.
        """
        return f"expression tree at most {_count(self.limit, 'level')} deep"

    def to_dict(self) -> dict:
        """Return ``{"constraint_class": ..., "limit": limit}``.

        Returns:
            The saved form of this constraint.
        """
        return {**super().to_dict(), "limit": self.limit}

    @classmethod
    def from_dict(cls, d: dict) -> MaxTreeDepth:
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary with the key ``"limit"``.

        Returns:
            The rebuilt constraint.

        Raises:
            KeyError: If ``d`` has no ``"limit"``.
            ValueError: If the limit is invalid.
        """
        return cls(d["limit"])


class MaxTreeSize(ExpressionConstraint):
    """Limit the number of nodes in the expression tree.

    Every operator, function, variable, constant and number is one node; brackets are not nodes.
    Unlike the grammar constraint [MaxNodes][SRToolkit.utils.grammar.constraints.MaxNodes], which
    counts rule applications, it does not depend on how a grammar derives the expression. This is the
    check behind the evaluator's ``max_expr_length`` setting.

    Args:
        limit: The largest number of nodes allowed. ``0`` rejects every expression.

    Raises:
        ValueError: If ``limit`` is not a non-negative ``int``.

    Attributes:
        limit: The largest number of nodes allowed, as an ``int``.

    See Also:
        - [MaxTreeDepth][SRToolkit.utils.expression_constraints.MaxTreeDepth]: limit the height of
          the tree.

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> c = MaxTreeSize(3)
        >>> c.setup(SymbolLibrary.default_symbols(1))
        >>> c.pre_check(["sin", "(", "X_0", "+", "C", ")"]).message
        '4 nodes, limit 3'
        >>> c.pre_check(["(", "X_0", "+", "C", ")"]).passed
        True
    """

    def __init__(self, limit: int) -> None:
        self.limit = _validate_limit(limit, "MaxTreeSize")

    def pre_check(self, expr: list[str] | Expression) -> CheckResult:
        """Fail if the expression tree has more than ``limit`` nodes.

        Args:
            expr: A well-formed expression, as a token list or an ``Expression``.

        Returns:
            Passed if there are at most ``limit`` nodes; otherwise failed with the message
            ``"<n> nodes, limit <limit>"`` (``"1 node"`` for one) and
            ``amount = float(n - limit)``.

        Raises:
            RuntimeError: If [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup]
                has not been called.
            ExpressionParseError: If ``expr`` is malformed.
        """
        symbol_library = _require_setup(self)
        n = len(_as_expression(expr, symbol_library).tree)
        if n <= self.limit:
            return CheckResult()
        return CheckResult(
            passed=False, message=f"{_count(n, 'node')}, limit {self.limit}", amount=float(n - self.limit)
        )

    def partial_check(self, partial: PartialExpression) -> CheckResult:
        """Fail if there are more than ``limit`` nodes even with a single node in every hole."""
        _require_setup(self)
        return CheckResult(passed=partial.min_size <= self.limit)

    def allowed_symbols(self, partial: PartialExpression, hole: int = 0) -> set[str]:
        """Return the symbols whose operands still fit into ``limit`` nodes."""
        library = _require_setup(self)
        if partial.min_size + 2 <= self.limit:  # no symbol has more than two operands
            return set(library)
        return {s for s in library if partial.min_size + _arity(s, library) <= self.limit}

    def describe(self) -> str:
        """Return ``"at most <limit> nodes in the expression tree"`` (``"node"`` for a limit of 1).

        Returns:
            The phrase.
        """
        return f"at most {_count(self.limit, 'node')} in the expression tree"

    def to_dict(self) -> dict:
        """Return ``{"constraint_class": ..., "limit": limit}``.

        Returns:
            The saved form of this constraint.
        """
        return {**super().to_dict(), "limit": self.limit}

    @classmethod
    def from_dict(cls, d: dict) -> MaxTreeSize:
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary with the key ``"limit"``.

        Returns:
            The rebuilt constraint.

        Raises:
            KeyError: If ``d`` has no ``"limit"``.
            ValueError: If the limit is invalid.
        """
        return cls(d["limit"])


class RequiredVariables(ExpressionConstraint):
    """Require that given variables occur in the expression.

    ``max_size`` also limits the size of the expression, like
    [MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize]. Set it here for approaches
    that write expressions one symbol at a time: they then keep enough room for the variables that
    are still missing, which a separate ``MaxTreeSize`` cannot ensure.

    Args:
        variables: The variable tokens that must occur; a single string is one variable. ``None``
            requires every variable of the symbol library given to
            [setup][SRToolkit.utils.expression_constraints.RequiredVariables.setup], which also
            checks that every listed token is a variable of the library.
        max_size: The largest number of nodes of the expression tree; ``None`` for no limit.

    Raises:
        ValueError: If ``variables`` is empty, or ``max_size`` is not a non-negative ``int``.

    Attributes:
        variables: The required variable tokens as a tuple, or ``None`` for all variables of the
            library.
        max_size: The largest number of nodes, or ``None``.

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> c = RequiredVariables()
        >>> c.setup(SymbolLibrary.default_symbols(3))
        >>> c.pre_check(["X_0", "+", "X_2"]).message
        'missing X_1'
    """

    def __init__(self, variables: str | Sequence[str] | None = None, max_size: int | None = None) -> None:
        self.max_size = None if max_size is None else _validate_limit(max_size, "RequiredVariables", what="max_size")
        if variables is None:
            self.variables: tuple[str, ...] | None = None
        elif isinstance(variables, str):
            self.variables = (variables,)
        else:
            self.variables = tuple(dict.fromkeys(variables))
            if not self.variables:
                raise ValueError("RequiredVariables: the list of variables is empty.")

    def setup(self, symbol_library: SymbolLibrary) -> None:
        """Store the symbol library and check that every listed token is one of its variables.

        Args:
            symbol_library: The symbol library.

        Raises:
            ValueError: If a token in ``variables`` is not a symbol of type ``"var"`` in
                ``symbol_library`` (e.g. a typo, or a function such as ``"sin"``). The message names
                the tokens and the library's variables.
        """
        library_variables = symbol_library.get_symbols_of_type(VAR)
        unknown = [v for v in (self.variables or ()) if v not in library_variables]
        if unknown:
            raise ValueError(
                f"RequiredVariables: {', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not "
                f"a variable of the symbol library (its variables: {', '.join(library_variables)})."
            )
        super().setup(symbol_library)

    def pre_check(self, expr: list[str] | Expression) -> CheckResult:
        """Fail if a required variable does not occur in the expression, or it has too many nodes.

        Args:
            expr: A well-formed expression, as a token list or an ``Expression``.

        Returns:
            Failed with the message ``"missing <tokens>"``, the missing tokens joined by ``", "``,
            and ``amount`` = the number of missing variables, as a ``float``, if there are any.
            Otherwise the result of ``MaxTreeSize(max_size)``, or passed if ``max_size`` is ``None``.

        Raises:
            RuntimeError: If [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup]
                has not been called.
            ExpressionParseError: If ``expr`` is malformed and ``max_size`` is set.
        """
        expr = _as_expression(expr, _require_setup(self))
        missing = self._missing(expr.variables)
        if missing:
            return CheckResult(passed=False, message="missing " + ", ".join(missing), amount=float(len(missing)))
        if self.max_size is None:
            return CheckResult()
        size = MaxTreeSize(self.max_size)
        size.setup(_require_setup(self))
        return size.pre_check(expr)

    def partial_check(self, partial: PartialExpression) -> CheckResult:
        """Fail if the missing variables no longer fit: no hole is left, or they need more than ``max_size`` nodes."""
        missing = len(self._missing(partial.counts))
        return CheckResult(passed=self._fits(partial.min_size, partial.num_holes, missing))

    def allowed_symbols(self, partial: PartialExpression, hole: int = 0) -> set[str]:
        """Return the symbols that leave room for the variables that are still missing."""
        library = partial.symbol_library
        missing = self._missing(partial.counts)
        # Even a function, or a leaf that is not missing, leaves enough room and a hole.
        if partial.num_holes > 1 or not missing:
            if self._fits(partial.min_size + 2, partial.num_holes - 1, len(missing)):
                return set(library)
        allowed = set()
        for symbol in library:
            arity = _arity(symbol, library)
            still_missing = len(missing) - (symbol in missing)
            if self._fits(partial.min_size + arity, partial.num_holes - 1 + arity, still_missing):
                allowed.add(symbol)
        return allowed

    def _missing(self, present: Iterable[str]) -> list[str]:
        # The required variables that are not among the present symbols.
        symbol_library = _require_setup(self)
        required = symbol_library.get_symbols_of_type(VAR) if self.variables is None else self.variables
        present = set(present)
        return [v for v in required if v not in present]

    def _fits(self, min_size: int, num_holes: int, num_missing: int) -> bool:
        # Every hole takes one missing variable; each one more needs an operator and a leaf.
        if num_holes == 0 and num_missing > 0:
            return False
        return self.max_size is None or min_size + 2 * max(num_missing - num_holes, 0) <= self.max_size

    def describe(self) -> str:
        """Return ``"uses each of <v1>, <v2>, ..."``, or ``"uses every variable"`` for all of them.

        With ``max_size``, ``" and has at most <max_size> nodes in the expression tree"`` follows.

        Returns:
            The phrase.
        """
        phrase = "uses every variable" if self.variables is None else "uses each of " + ", ".join(self.variables)
        if self.max_size is None:
            return phrase
        return f"{phrase} and has {MaxTreeSize(self.max_size).describe()}"

    def to_dict(self) -> dict:
        """Return ``{"constraint_class": ..., "variables": [...] or None}``, and ``"max_size"`` if it is set.

        Returns:
            The saved form of this constraint.
        """
        d = {**super().to_dict(), "variables": None if self.variables is None else list(self.variables)}
        return d if self.max_size is None else {**d, "max_size": self.max_size}

    @classmethod
    def from_dict(cls, d: dict) -> RequiredVariables:
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary with the key ``"variables"``, and optionally ``"max_size"``.

        Returns:
            The rebuilt constraint.

        Raises:
            KeyError: If ``d`` has no ``"variables"``.
            ValueError: If ``max_size`` is invalid.
        """
        return cls(d["variables"], d.get("max_size"))


def _check_symbols(constraint: ExpressionConstraint, symbols: frozenset, symbol_library: SymbolLibrary) -> None:
    """Raise ValueError naming the tokens of ``symbols`` no expression over ``symbol_library`` can contain."""

    def known(token: str) -> bool:
        # The rule of Grammar.unknown_tokens: a symbol (labelled constants too), a bracket or a number.
        if token in ("(", ")") or symbol_library.get(token) is not None:
            return True
        try:
            return not math.isnan(float(token))
        except ValueError:
            return False

    unknown = sorted(t for t in symbols if not known(t))
    if unknown:
        raise ValueError(
            f"{type(constraint).__name__}: {', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not "
            f"a symbol of the symbol library, a bracket or a number."
        )


class MaxSymbolCount(ExpressionConstraint):
    """Limit how often a symbol, or a group of symbols together, occurs in an expression.

    Counts the tokens that belong to ``symbols``. For a group, the occurrences of all its symbols are
    added up: ``MaxSymbolCount(["sin", "cos", "exp"], 2)`` allows at most two of these functions in
    total. To limit several symbols separately (e.g. at most one ``sin`` and at most one ``cos``),
    create one ``MaxSymbolCount`` per symbol. Free constants count as in
    [MaxConstants][SRToolkit.utils.expression_constraints.MaxConstants]: a labelled constant
    (``C_1``) counts once however often it occurs, whether the group lists ``C`` or ``C_1``.

    Args:
        symbols: The token to count, e.g. ``"sin"`` or ``"X_0"``, or an iterable of tokens whose
            occurrences are counted together.
        limit: The largest number of occurrences allowed. ``0`` forbids the symbols.

    Raises:
        ValueError: If the group is empty, or if ``limit`` is not a non-negative ``int``.

    Attributes:
        symbols: The counted tokens, as a frozenset.
        limit: The largest number of occurrences allowed, as an ``int``.

    See Also:
        - [NoNesting][SRToolkit.utils.expression_constraints.NoNesting]: forbid nesting the
          symbols of a group.
        - [MaxConstants][SRToolkit.utils.expression_constraints.MaxConstants]: limit the number of
          free constants.

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> c = MaxSymbolCount("X_0", 1)
        >>> c.setup(SymbolLibrary.default_symbols(1))
        >>> c.pre_check(["X_0", "*", "X_0"]).message
        "'X_0' occurs 2 times, limit 1"
        >>> trig = MaxSymbolCount(["sin", "cos"], 1)
        >>> trig.setup(SymbolLibrary.default_symbols(1))
        >>> trig.pre_check(["sin", "(", "X_0", ")", "+", "cos", "(", "X_0", ")"]).message
        "'cos', 'sin' occur 2 times together, limit 1"
    """

    def __init__(self, symbols: str | Sequence[str], limit: int) -> None:
        self.symbols: frozenset = frozenset({symbols}) if isinstance(symbols, str) else frozenset(symbols)
        if not self.symbols:
            raise ValueError("MaxSymbolCount: the group of symbols is empty.")
        self.limit = _validate_limit(limit, "MaxSymbolCount")

    def setup(self, symbol_library: SymbolLibrary) -> None:
        """Store the symbol library and check that every token in ``symbols`` is one of its symbols.

        Args:
            symbol_library: The symbol library.

        Raises:
            ValueError: If a token in ``symbols`` cannot occur in an expression over
                ``symbol_library`` (e.g. a typo); the message names the tokens.
        """
        _check_symbols(self, self.symbols, symbol_library)
        super().setup(symbol_library)

    def pre_check(self, expr: list[str] | Expression) -> CheckResult:
        """Fail if the symbols occur more than ``limit`` times in total.

        Args:
            expr: A well-formed expression, as a token list or an ``Expression``.

        Returns:
            Passed if there are at most ``limit`` occurrences; otherwise failed with
            ``amount = float(n - limit)`` and the message ``"<symbol> occurs <n> times, limit
            <limit>"`` for a single symbol, or ``"<symbols> occur <n> times together, limit
            <limit>"`` for a group, the symbols in ``repr`` form, sorted and joined by ``", "``
            (``"1 time"`` for one occurrence).

        Raises:
            RuntimeError: If [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup]
                has not been called.
        """
        symbol_library = _require_setup(self)
        n = _occurrences(Counter(_as_expression(expr, symbol_library).tokens), self.symbols, symbol_library)
        if n <= self.limit:
            return CheckResult()
        names = ", ".join(repr(symbol) for symbol in sorted(self.symbols))
        verb = "occurs" if len(self.symbols) == 1 else "occur"
        together = "" if len(self.symbols) == 1 else " together"
        return CheckResult(
            passed=False,
            message=f"{names} {verb} {_count(n, 'time')}{together}, limit {self.limit}",
            amount=float(n - self.limit),
        )

    def partial_check(self, partial: PartialExpression) -> CheckResult:
        """Fail if the symbols occur more than ``limit`` times already."""
        return CheckResult(passed=self._occurrences_so_far(partial) <= self.limit)

    def allowed_symbols(self, partial: PartialExpression, hole: int = 0) -> set[str]:
        """Return all symbols, without the group if it occurs ``limit`` times already; none if more often."""
        if not self.symbols.isdisjoint(("(", ")")):  # a symbol can bring brackets with it
            return super().allowed_symbols(partial, hole)
        n = self._occurrences_so_far(partial)
        if n > self.limit:
            return set()
        symbols = set(partial.symbol_library)
        return symbols if n < self.limit else symbols - self.symbols

    def _occurrences_so_far(self, partial: PartialExpression) -> int:
        # Brackets are not in the tree; only a group that lists them needs the tokens.
        brackets = not self.symbols.isdisjoint(("(", ")"))
        counts = Counter(partial.to_list()) if brackets else partial.counts
        return _occurrences(counts, self.symbols, _require_setup(self))

    def describe(self) -> str:
        """Return ``"<s> at most <limit> times"`` or ``"<s1> and <s2> together at most <limit> times"``.

        Symbols are listed sorted, three or more as ``"cos, exp and sin"``; for a limit of 1 the
        phrase ends in ``"at most 1 time"``.

        Returns:
            The phrase.
        """
        symbols = sorted(self.symbols)
        times = _count(self.limit, "time")
        if len(symbols) == 1:
            return f"{symbols[0]} at most {times}"
        return f"{', '.join(symbols[:-1])} and {symbols[-1]} together at most {times}"

    def to_dict(self) -> dict:
        """Return ``{"constraint_class": ..., "symbols": [...], "limit": limit}``, the symbols sorted.

        Returns:
            The saved form of this constraint.
        """
        return {**super().to_dict(), "symbols": sorted(self.symbols), "limit": self.limit}

    @classmethod
    def from_dict(cls, d: dict) -> MaxSymbolCount:
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary with the keys ``"symbols"`` and ``"limit"``.

        Returns:
            The rebuilt constraint.

        Raises:
            KeyError: If a key is missing.
            ValueError: If the group is empty or the limit is invalid.
        """
        return cls(d["symbols"], d["limit"])


class NoNesting(ExpressionConstraint):
    """Forbid a symbol of a group to occur below a symbol of the group in the expression tree.

    ``sin(X_0 + cos(X_0))`` nests ``cos`` in ``sin``; with a single-symbol group, ``sin(sin(X_0))``
    nests ``sin`` in itself. Siblings are fine: ``sin(X_0) + cos(X_0)`` passes. To forbid only
    self-nesting of several symbols (``sin(sin(x))`` and ``cos(cos(x))``, but allow ``sin(cos(x))``),
    create one ``NoNesting`` per symbol.

    Args:
        symbols: A single token, or an iterable of tokens, forming the group.

    Raises:
        ValueError: If the group is empty.

    Attributes:
        symbols: The group, as a frozenset.

    See Also:
        - [MaxSymbolCount][SRToolkit.utils.expression_constraints.MaxSymbolCount]: limit how often
          the symbols of a group occur.

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> trig = NoNesting(["sin", "cos"])
        >>> trig.setup(SymbolLibrary.default_symbols(1))
        >>> trig.pre_check(["sin", "(", "cos", "(", "X_0", ")", ")"]).message
        "'cos' nested inside 'sin'"
        >>> trig.pre_check(["sin", "(", "X_0", ")", "+", "cos", "(", "X_0", ")"]).passed
        True
    """

    def __init__(self, symbols: str | Sequence[str]) -> None:
        self.symbols: frozenset = frozenset({symbols}) if isinstance(symbols, str) else frozenset(symbols)
        if not self.symbols:
            raise ValueError("NoNesting: the group of symbols is empty.")

    def setup(self, symbol_library: SymbolLibrary) -> None:
        """Store the symbol library and check that every token in ``symbols`` is one of its symbols.

        Args:
            symbol_library: The symbol library.

        Raises:
            ValueError: If a token in ``symbols`` cannot occur in an expression over
                ``symbol_library`` (e.g. a typo); the message names the tokens.
        """
        _check_symbols(self, self.symbols, symbol_library)
        super().setup(symbol_library)

    def pre_check(self, expr: list[str] | Expression) -> CheckResult:
        """Fail if a group symbol occurs below a group symbol in the expression tree.

        Args:
            expr: A well-formed expression, as a token list or an ``Expression``.

        Returns:
            Passed if no group symbol has a group symbol below it. Otherwise failed with the message
            ``"<inner> nested inside <outer>"`` naming the first nested pair, and ``amount`` = the
            number of group-symbol nodes that have a group symbol above them, as a ``float``
            (``sin(sin(sin(X_0)))`` gives ``2.0``).

        Raises:
            RuntimeError: If [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup]
                has not been called.
            ExpressionParseError: If ``expr`` is malformed.
        """
        symbol_library = _require_setup(self)
        nested: list[tuple[str, str]] = []
        self._collect_nested(_as_expression(expr, symbol_library).tree, None, nested, symbol_library)
        if not nested:
            return CheckResult()
        inner, outer = nested[0]
        return CheckResult(passed=False, message=f"{inner!r} nested inside {outer!r}", amount=float(len(nested)))

    def _collect_nested(
        self, node: Node | None, outer: str | None, nested: list[tuple[str, str]], symbol_library: SymbolLibrary
    ) -> None:
        # Pre-order walk (node, left, right); ``outer`` is the nearest group symbol above ``node``.
        # Appends (inner, outer) for every group symbol that has a group symbol above it.
        if node is None:
            return
        if self._in_group(node.symbol, symbol_library):
            if outer is not None:
                nested.append((node.symbol, outer))
            outer = node.symbol
        self._collect_nested(node.left, outer, nested, symbol_library)
        self._collect_nested(node.right, outer, nested, symbol_library)

    def _in_group(self, symbol: str, symbol_library: SymbolLibrary) -> bool:
        # Whether the group lists the symbol; listing the free constant (C) includes labelled ones (C_1).
        if symbol in self.symbols:
            return True
        known = symbol_library.get(symbol)
        return known is not None and known.type == "const" and symbol_library.constant_symbol in self.symbols

    def partial_check(self, partial: PartialExpression) -> CheckResult:
        """Fail if a group symbol is below a group symbol already."""
        if _occurrences(partial.counts, self.symbols, _require_setup(self)) < 2:  # faster than looking at the tree
            return CheckResult()
        _, nested = partial.aggregate(self._nesting, (False, False))
        return CheckResult(passed=not nested)

    def allowed_symbols(self, partial: PartialExpression, hole: int = 0) -> set[str]:
        """Return all symbols, without the group if the hole is below one of its symbols; none if nested already."""
        symbol_library = _require_setup(self)
        if not self.partial_check(partial).passed:
            return set()
        symbols = set(partial.symbol_library)
        if any(self._in_group(symbol, symbol_library) for symbol in partial.ancestors(hole)):
            return {s for s in symbols if not self._in_group(s, symbol_library)}
        return symbols

    def _nesting(self, symbol: str, operands: tuple[tuple[bool, bool], ...]) -> tuple[bool, bool]:
        # Whether a part of the expression has a symbol of the group, and whether it has a nested one.
        in_group = self._in_group(symbol, _require_setup(self))
        below = any(has_group for has_group, _ in operands)
        nested = any(is_nested for _, is_nested in operands) or (in_group and below)
        return in_group or below, nested

    def describe(self) -> str:
        """Return ``"no <group> inside another <group>"``, the symbols sorted and joined by ``or``.

        For example, ``NoNesting(["sin", "cos"])`` gives ``"no cos or sin inside another cos or sin"``.

        Returns:
            The phrase.
        """
        group = " or ".join(sorted(self.symbols))
        return f"no {group} inside another {group}"

    def to_dict(self) -> dict:
        """Return ``{"constraint_class": ..., "symbols": [...]}``, the symbols sorted.

        Returns:
            The saved form of this constraint.
        """
        return {**super().to_dict(), "symbols": sorted(self.symbols)}

    @classmethod
    def from_dict(cls, d: dict) -> NoNesting:
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary with the key ``"symbols"``.

        Returns:
            The rebuilt constraint.

        Raises:
            KeyError: If ``d`` has no ``"symbols"``.
            ValueError: If the group is empty.
        """
        return cls(d["symbols"])


class OutputBounds(ExpressionConstraint):
    """Require the fitted model's output to stay within bounds at given points.

    A post-check: the model is evaluated with its fitted parameters at ``points``, and every output
    must lie in ``[lower, upper]`` (bounds included). A bound is either one value for all points or
    an array with one value per point, e.g. to keep the output between two known curves. A
    non-finite output (``nan``, ``±inf``) counts as outside. The points are the constraint's own
    data, e.g. a grid over the input domain; they are not the training data, and the targets are
    never read. If the expression has free constants and the model has no fitted parameters (e.g.
    under BED), the check fails.

    Args:
        points: Inputs of shape ``(n_points, n_variables)``, with columns in the order of ``X``.
        lower: Smallest allowed output: a number, a 1-D array with one entry per point, or ``None``
            for no lower bound. ``-inf`` (or an entry ``-inf``) means no bound (at that point).
        upper: Largest allowed output, in the same forms; ``inf`` means no bound.

    Raises:
        ValueError: If ``points`` is not a non-empty finite 2-D array, or a bound is invalid (NaN,
            wrong shape, ``lower > upper``, an empty interval such as ``upper=-inf``, or no bound
            at all).

    Attributes:
        points: The evaluation points, as a 2-D float array.
        lower: The lower bound as a ``float``, a 1-D float array, or ``None`` (a bound that is
            ``-inf`` everywhere is stored as ``None``).
        upper: The upper bound in the same forms (``inf`` everywhere is stored as ``None``).

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> c = OutputBounds(np.array([[-1.0], [0.0], [2.0]]), lower=0.0)
        >>> c.setup(SymbolLibrary.default_symbols(1))
        >>> result = c.post_check(ModelResult(expr=["C", "*", "X_0"], error=0.1, parameters=np.array([2.0])))
        >>> result.message, result.amount
        ('output outside [0.0, inf] at 1 of 3 points', 2.0)
    """

    def __init__(
        self,
        points: np.ndarray,
        lower: float | np.ndarray | None = None,
        upper: float | np.ndarray | None = None,
    ) -> None:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] == 0:
            raise ValueError(
                f"OutputBounds: points must be a 2-D array with at least one row, got shape {points.shape}."
            )
        if not np.all(np.isfinite(points)):
            raise ValueError("OutputBounds: points must not contain NaN or infinite values.")
        self.points = points
        self.lower = _bound(lower, -np.inf, "lower", points.shape[0])
        self.upper = _bound(upper, np.inf, "upper", points.shape[0])
        if self.lower is None and self.upper is None:
            raise ValueError("OutputBounds: at least one of lower and upper must limit the output.")
        if self.lower is not None and self.upper is not None:
            n_crossed = int(np.count_nonzero(np.asarray(self.lower) > np.asarray(self.upper)))
            if n_crossed:
                raise ValueError(f"OutputBounds: lower is greater than upper at {n_crossed} point(s).")

    def setup(self, symbol_library: SymbolLibrary) -> None:
        """Store the symbol library and check that ``points`` has one column per variable.

        Args:
            symbol_library: The symbol library.

        Raises:
            ValueError: If the number of columns of ``points`` differs from the number of symbols of
                type ``"var"`` in ``symbol_library``; the message gives both numbers.
        """
        n_variables = len(symbol_library.get_symbols_of_type(VAR))
        if self.points.shape[1] != n_variables:
            raise ValueError(
                f"OutputBounds: points have {self.points.shape[1]} columns, but the symbol library has "
                f"{n_variables} variables."
            )
        super().setup(symbol_library)

    def post_check(self, model: ModelResult) -> CheckResult:
        """Fail if the fitted model's output leaves ``[lower, upper]`` at one of the points.

        Args:
            model: The scored model; its ``expr`` and ``parameters`` are used.

        Returns:
            Passed if every output lies in its bounds. Otherwise failed with ``amount`` = the
            largest distance of an output from its interval (``inf`` if an output is not finite)
            and a message such as ``"output outside [0.0, inf] at 1 of 3 points"`` (``"output
            outside the bounds at ..."`` for per-point bounds; ``"of 1 point"`` for one). If the
            expression has free constants but the model has no fitted parameters, or the wrong
            number of them, failed with ``amount = inf`` and the message ``"no fitted parameters"``
            or ``"<k> fitted parameters, expression has <m> constants"`` (singular for one).

        Raises:
            RuntimeError: If [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup]
                has not been called.
        """
        symbol_library = _require_setup(self)
        output = _predict(model, self.points, symbol_library)
        if isinstance(output, str):
            return CheckResult(passed=False, message=output, amount=float("inf"))
        lower = -np.inf if self.lower is None else self.lower
        upper = np.inf if self.upper is None else self.upper
        finite = np.isfinite(output)
        outside = ~finite | (output < lower) | (output > upper)
        n_outside = int(np.count_nonzero(outside))
        if n_outside == 0:
            return CheckResult()
        if not np.all(finite):
            amount = float("inf")
        else:
            amount = float(np.max(np.maximum(lower - output, output - upper)[outside]))
        where = f"at {n_outside} of {_count(output.shape[0], 'point')}"
        if np.ndim(lower) == 0 and np.ndim(upper) == 0:
            message = f"output outside [{float(lower)}, {float(upper)}] {where}"
        else:
            message = f"output outside the bounds {where}"
        return CheckResult(passed=False, message=message, amount=amount)

    def describe(self) -> str:
        """Return a phrase such as ``"output >= 0.0 at <n> given points"``.

        With an upper bound the phrase reads ``<= <upper>`` or ``within [<lower>, <upper>]``. If
        either bound is given per point, it is ``"output within per-point bounds at <n> given
        points"``. A single point reads ``"at 1 given point"``.

        Returns:
            The phrase.
        """
        where = f"at {_count(len(self.points), 'given point')}"
        if not all(b is None or isinstance(b, float) for b in (self.lower, self.upper)):
            return f"output within per-point bounds {where}"
        lower, upper = str(self.lower), str(self.upper)
        if self.upper is None:
            return f"output >= {lower} {where}"
        if self.lower is None:
            return f"output <= {upper} {where}"
        return f"output within [{lower}, {upper}] {where}"

    def summary(self) -> dict:
        """Return ``{"kind": "output_bounds", "lower": ..., "upper": ..., "num_points": n}``.

        A bound is a ``float``, ``None`` (no bound) or ``"per point"``; the points are left out.

        Returns:
            The record.
        """
        lower, upper = (b if b is None or isinstance(b, float) else "per point" for b in (self.lower, self.upper))
        return {"kind": "output_bounds", "lower": lower, "upper": upper, "num_points": len(self.points)}

    def to_dict(self) -> dict:
        """Return ``{"constraint_class": ..., "points": ..., "lower": ..., "upper": ...}``.

        ``points``, and ``lower`` / ``upper`` when they are arrays, are saved as array markers of
        [serialization][SRToolkit.utils.serialization], so they keep their dtype and shape.

        Returns:
            The saved form of this constraint.
        """
        return {
            **super().to_dict(),
            "points": to_json_safe(self.points, "points"),
            "lower": to_json_safe(self.lower, "lower"),
            "upper": to_json_safe(self.upper, "upper"),
        }

    @classmethod
    def from_dict(cls, d: dict) -> OutputBounds:
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary with the keys ``"points"``, ``"lower"`` and ``"upper"``.

        Returns:
            The rebuilt constraint.

        Raises:
            KeyError: If a key is missing.
            ValueError: If the values are invalid.
        """
        return cls(from_json_safe(d["points"]), from_json_safe(d["lower"]), from_json_safe(d["upper"]))


def _check_unit_types(
    owner: str,
    variable_units: Mapping[str, Unit],
    target_unit: Unit,
    named_constant_units: Mapping[str, Unit] | None,
) -> None:
    # TypeError naming the first unit that is not a Unit; shared with the grammar's DimensionalConsistency.
    for name, mapping in (("variable_units", variable_units), ("named_constant_units", named_constant_units or {})):
        for token, unit in mapping.items():
            if not isinstance(unit, Unit):
                raise TypeError(f"{owner}: {name}[{token!r}] must be a Unit, got {type(unit).__name__}.")
    if not isinstance(target_unit, Unit):
        raise TypeError(f"{owner}: target_unit must be a Unit, got {type(target_unit).__name__}.")


def _check_units_fit(
    owner: str,
    symbol_library: SymbolLibrary,
    variable_units: Mapping[str, Unit],
    named_constant_units: Mapping[str, Unit],
) -> None:
    # ValueError listing every problem: variables without a unit, keys that are not variables or
    # named constants of the library. Shared with the grammar's DimensionalConsistency.
    variables = symbol_library.get_symbols_of_type(VAR)
    named_constants = symbol_library.get_symbols_of_type(LIT)
    problems = [
        f"{what}: {', '.join(tokens)}"
        for what, tokens in (
            ("variables without a unit", [v for v in variables if v not in variable_units]),
            ("keys of variable_units that are not variables", [t for t in variable_units if t not in variables]),
            (
                "keys of named_constant_units that are not named constants",
                [t for t in named_constant_units if t not in named_constants],
            ),
        )
        if tokens
    ]
    if problems:
        raise ValueError(f"{owner}: does not fit the symbol library; {'; '.join(problems)}.")


def _combine_units(
    rule: UnitRule, units: Sequence[Unit | None], exponent: Fraction | None, exponent_is_hole: bool = False
) -> Unit | None:
    # Unit of an operator or function applied to arguments with these units: [left] for a function,
    # [left, right] for an operator. exponent is the value of the right argument if it is a number.
    # None is a unit that is not known yet, because it depends on a hole. Raises _UnitConflict if the
    # arguments break the rule whatever the unknown units are.
    if rule == UnitRule.EXPONENT:
        if exponent is not None:
            return None if units[0] is None else units[0] ** exponent
        if exponent_is_hole and units[0] != _DIMENSIONLESS:  # a number may still follow
            return None
    if rule == UnitRule.SAME:
        known = [unit for unit in units if unit is not None]
        if len(known) == 2 and known[0] != known[1]:
            raise _UnitConflict(f"operands have units {known[0]} and {known[1]}")
        return known[0] if known else None
    if rule in (UnitRule.MULTIPLY, UnitRule.DIVIDE):
        left, right = units
        if left is None or right is None:
            return None
        return left * right if rule == UnitRule.MULTIPLY else left / right
    if rule.exponent is not None:  # power(k)
        if rule.exponent == 0:
            return _DIMENSIONLESS
        return None if units[0] is None else units[0] ** rule.exponent
    # What is left (DIMENSIONLESS, or EXPONENT with an exponent that is not a number) needs every
    # argument to be dimensionless; the labels only name the argument in the message.
    if rule == UnitRule.EXPONENT:
        labels: tuple[str, ...] = ("base", "exponent")
    elif len(units) == 1:
        labels = ("argument",)
    else:
        labels = ("left operand", "right operand")
    for label, unit in zip(labels, units):
        if unit is not None and unit != _DIMENSIONLESS:
            raise _UnitConflict(f"{label} has unit {unit}")
    return _DIMENSIONLESS


def _unit_rule(token: str, symbol_library: SymbolLibrary) -> UnitRule:
    # Unit rule of an operator or function; one without a rule needs dimensionless arguments.
    return getattr(symbol_library.get(token), "unit_rule", None) or UnitRule.DIMENSIONLESS


def _expression_unit(
    node: Node,
    symbol_library: SymbolLibrary,
    variable_units: Mapping[str, Unit],
    named_constant_units: Mapping[str, Unit],
) -> Unit:
    # Unit of the expression tree at node, computed bottom-up by the library's unit rules; raises
    # _UnitConflict at the first conflict in post-order. Shared by ConsistentUnits and the grammar's
    # DimensionalConsistency.
    if node.left is None and node.right is None:
        return _leaf_unit(node.symbol, variable_units, named_constant_units)
    units = [
        _expression_unit(c, symbol_library, variable_units, named_constant_units)
        for c in (node.left, node.right)
        if c is not None
    ]
    exponent = Fraction(node.right.symbol) if node.right is not None and _number_token(node.right) else None
    try:
        unit = _combine_units(_unit_rule(node.symbol, symbol_library), units, exponent)
    except _UnitConflict as conflict:
        raise _UnitConflict(f"{''.join(node.to_list(symbol_library))}: {conflict}") from None
    assert unit is not None  # there are no holes
    return unit


class _PartialUnit(NamedTuple):
    # What ConsistentUnits knows about a part of an unfinished expression: its unit (None: not known
    # yet), its value if it is a number, and whether it is a hole.
    unit: Unit | None
    number: Fraction | None = None
    is_hole: bool = False


_HOLE_UNIT = _PartialUnit(None, is_hole=True)


class ConsistentUnits(ExpressionConstraint):
    """Require that the expression is dimensionally consistent and has the target's unit.

    Variables have [Unit][SRToolkit.utils.units.Unit]s, and so may named constants (``"lit"``
    symbols, e.g. ``c`` for the speed of light). Free constants, numbers and named constants without
    a unit (``pi``, ``e``) are dimensionless, so a fitted constant cannot repair the units: a
    physical constant the answer needs must be a variable or a named constant with a unit.

    The unit of each subexpression is computed bottom-up by the
    [UnitRule][SRToolkit.utils.units.UnitRule] of its operator or function; a number exponent such
    as in ``X_0^2`` scales the unit. An argument that breaks its rule is a conflict, and so is a
    whole expression whose unit is not ``target_unit``; the check fails at the first conflict.

    Args:
        variable_units: The unit of every variable, keyed by token, e.g. ``{"X_0": u.m / u.s}``.
        target_unit: The unit the expression must have.
        named_constant_units: Units of named constants, keyed by ``"lit"`` token; named constants
            left out are dimensionless. ``None`` means none.

    Raises:
        TypeError: If a unit is not a [Unit][SRToolkit.utils.units.Unit].

    Attributes:
        variable_units: A copy of ``variable_units`` as a dict.
        target_unit: The target unit.
        named_constant_units: A copy of ``named_constant_units`` as a dict; ``{}`` if none were
            given.

    See Also:
        - [Unit][SRToolkit.utils.units.Unit]: physical units and how to build them.
        - [UnitRule][SRToolkit.utils.units.UnitRule]: how an operator or function combines units.

    Examples:
        >>> from SRToolkit.utils import SymbolLibrary
        >>> from SRToolkit.utils import units as u
        >>> c = ConsistentUnits({"X_0": u.m, "X_1": u.s}, target_unit=u.m / u.s)
        >>> c.setup(SymbolLibrary.default_symbols(2))
        >>> c.pre_check(["C", "*", "X_0", "/", "X_1"]).passed
        True
        >>> r = c.pre_check(["X_0", "+", "X_1"])
        >>> r.message, r.amount
        ('X_0+X_1: operands have units m and s', 1.0)
    """

    def __init__(
        self,
        variable_units: Mapping[str, Unit],
        target_unit: Unit,
        named_constant_units: Mapping[str, Unit] | None = None,
    ) -> None:
        _check_unit_types("ConsistentUnits", variable_units, target_unit, named_constant_units)
        self.variable_units = dict(variable_units)
        self.target_unit = target_unit
        self.named_constant_units = dict(named_constant_units or {})

    @classmethod
    def from_background_knowledge(cls, background_knowledge: BackgroundKnowledge) -> ConsistentUnits:
        """Build the constraint from the units stated in background knowledge.

        Reads ``variables[token].unit`` for every variable of the symbol library, ``target.unit``,
        and the ``unit`` of each entry of ``named_constants`` that has one. The result is not set up.

        Args:
            background_knowledge: Background knowledge whose variables and target all have units.

        Returns:
            The constraint.

        Raises:
            ValueError: If a variable of the symbol library or the target has no unit (missing from
                ``variables``, or ``unit`` is ``None``); the message names them.

        See Also:
            - [BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge]:
              where the units are stated.
        """
        bk = background_knowledge
        variable_units = {t: info.unit for t, info in bk.variables.items() if info.unit is not None}
        missing = [t for t in bk.symbol_library.get_symbols_of_type(VAR) if t not in variable_units]
        target_unit = bk.target.unit if bk.target is not None else None
        if missing or target_unit is None:
            names = missing + (["target"] if target_unit is None else [])
            raise ValueError(f"ConsistentUnits.from_background_knowledge: no unit for {', '.join(names)}.")
        named_constant_units = {t: info.unit for t, info in bk.named_constants.items() if info.unit is not None}
        return cls(variable_units, target_unit, named_constant_units)

    def setup(self, symbol_library: SymbolLibrary) -> None:
        """Store the symbol library and check that the units fit it.

        Args:
            symbol_library: The symbol library.

        Raises:
            ValueError: If a variable of ``symbol_library`` has no unit, a key of ``variable_units``
                is not a variable of it, or a key of ``named_constant_units`` is not one of its ``"lit"``
                symbols. The message lists every problem and names the tokens.
        """
        _check_units_fit("ConsistentUnits", symbol_library, self.variable_units, self.named_constant_units)
        super().setup(symbol_library)
        # Symbols that give the same unit make no difference to the nodes above them.
        alike: dict[_PartialUnit, list[str]] = {}
        for symbol in symbol_library:
            holes = (_HOLE_UNIT,) * _arity(symbol, symbol_library)
            alike.setdefault(self._partial_unit(symbol, holes), []).append(symbol)
        self._alike = list(alike.values())

    def pre_check(self, expr: list[str] | Expression) -> CheckResult:
        """Fail if the expression has a unit conflict (see the class docstring).

        Args:
            expr: A well-formed expression, as a token list or an ``Expression``.

        Returns:
            Passed if there is no conflict. Otherwise failed with ``amount`` 1.0 (the check stops
            at the first conflict, so the amount only flags a failure) and a message naming the
            subexpression and the offending units, e.g. ``"X_0+X_1: operands have units m and s"``,
            or ``"result has unit <u>, target <t>"``.

        Raises:
            RuntimeError: If [setup][SRToolkit.utils.expression_constraints.ExpressionConstraint.setup]
                has not been called.
            ExpressionParseError: If ``expr`` is malformed.
        """
        symbol_library = _require_setup(self)
        tree = _as_expression(expr, symbol_library).tree
        try:
            unit = _expression_unit(tree, symbol_library, self.variable_units, self.named_constant_units)
        except _UnitConflict as conflict:
            return CheckResult(passed=False, message=str(conflict), amount=1.0)
        if unit != self.target_unit:
            return CheckResult(passed=False, message=f"result has unit {unit}, target {self.target_unit}", amount=1.0)
        return CheckResult()

    def partial_check(self, partial: PartialExpression) -> CheckResult:
        """Fail if the units known so far conflict, or the expression already has another unit than the target's."""
        _require_setup(self)
        try:
            unit = partial.aggregate(self._partial_unit, _HOLE_UNIT).unit
        except _UnitConflict:
            return CheckResult(passed=False)
        return CheckResult(passed=unit is None or unit == self.target_unit)

    def allowed_symbols(self, partial: PartialExpression, hole: int = 0) -> set[str]:
        """Return the symbols that cause no conflict with the units that are known already."""
        _require_setup(self)
        return {
            symbol
            for symbols in self._alike
            if self.partial_check(partial.fill(symbols[0], hole)).passed
            for symbol in symbols
        }

    def _partial_unit(self, symbol: str, operands: tuple[_PartialUnit, ...]) -> _PartialUnit:
        if not operands:
            number = Fraction(symbol) if _number_token(Node(symbol)) else None
            return _PartialUnit(_leaf_unit(symbol, self.variable_units, self.named_constant_units), number)
        rule = _unit_rule(symbol, _require_setup(self))
        exponent = operands[-1]
        return _PartialUnit(_combine_units(rule, [o.unit for o in operands], exponent.number, exponent.is_hole))

    def describe(self) -> str:
        """Return ``"dimensionally consistent, with unit <target>"``.

        Returns:
            The phrase, e.g. ``"dimensionally consistent, with unit m s^-1"``.
        """
        return f"dimensionally consistent, with unit {self.target_unit}"

    def to_dict(self) -> dict:
        """Return the class path and the three constructor arguments, with units as plain dicts.

        Every unit is saved with [Unit.to_dict][SRToolkit.utils.units.Unit.to_dict].

        Returns:
            The saved form of this constraint.
        """
        return {
            **super().to_dict(),
            "variable_units": {t: u.to_dict() for t, u in self.variable_units.items()},
            "target_unit": self.target_unit.to_dict(),
            "named_constant_units": {t: u.to_dict() for t, u in self.named_constant_units.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> ConsistentUnits:
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary with the keys ``"variable_units"``, ``"target_unit"`` and
                ``"named_constant_units"``.

        Returns:
            The rebuilt constraint.

        Raises:
            KeyError: If a key is missing.
            ValueError: If a saved unit is invalid (see
                [Unit.from_dict][SRToolkit.utils.units.Unit.from_dict]).
        """
        return cls(
            {t: Unit.from_dict(u) for t, u in d["variable_units"].items()},
            Unit.from_dict(d["target_unit"]),
            {t: Unit.from_dict(u) for t, u in d["named_constant_units"].items()},
        )
