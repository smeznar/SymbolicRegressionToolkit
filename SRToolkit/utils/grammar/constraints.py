"""Constraints that prune a grammar's derivations while expressions are generated.

A [GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint] is a hard filter: at
each derivation step its [allows][SRToolkit.utils.grammar.constraints.GrammarConstraint.allows]
method decides which candidate rules may be applied at the open slot. Register constraints with
[Grammar.add_constraint][SRToolkit.utils.grammar.grammar.Grammar.add_constraint]; a rule is offered only if
every constraint allows it. Grammar constraints are a tool of an approach that generates
expressions, unlike the [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint]s
of a task, which check finished expressions.

## Built-in constraints

| Constraint | Limits |
|---|---|
| [MaxDepth][SRToolkit.utils.grammar.constraints.MaxDepth] | the depth of the parse tree |
| [MaxNodes][SRToolkit.utils.grammar.constraints.MaxNodes] | the number of rule applications |
| [MaxOccurrences][SRToolkit.utils.grammar.constraints.MaxOccurrences] | how often a terminal occurs |
| [NoNested][SRToolkit.utils.grammar.constraints.NoNested] | a symbol of a group inside one of the group, the same symbol included |
| [DimensionalConsistency][SRToolkit.utils.grammar.constraints.DimensionalConsistency] | the units: consistent and equal to the target's |

Constraints do not look ahead. A derivation can reach an open slot where no rule is allowed, e.g.
under ``MaxDepth`` or ``MaxNodes`` in a grammar where a non-terminal needs several rule applications
to finish, such as the one [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library]
builds (``E -> F -> T -> V -> X_0``). [Derivation.generate][SRToolkit.utils.grammar.derivation.Derivation.generate]
then raises [DerivationError][SRToolkit.utils.grammar.derivation.DerivationError]; [Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one]
starts again and returns ``None`` if every attempt fails. ``MaxDepth`` and ``MaxNodes`` count
parse-tree steps; to limit the expression itself, check finished expressions with
[MaxTreeDepth][SRToolkit.utils.expression_constraints.MaxTreeDepth] or
[MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize].

## Writing a constraint

Subclass [GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint] and override
``allows``. A constraint with state also overrides ``initial_local`` or ``initial_global`` and
``update``. The state belongs to the derivation, not the constraint, so one instance can serve many
derivations. It comes in two kinds:

- **Local** state belongs to one open slot; ``update`` passes it from a slot to the slot's children
  (e.g. the remaining depth of ``MaxDepth``).
- **Global** state is one value for the whole derivation (e.g. the count of rule applications of
  ``MaxNodes``).

Both methods see the slot as an [ExpansionContext][SRToolkit.utils.grammar.constraints.ExpansionContext]:
its non-terminal, the constraint's local state, its ancestors, its finished earlier siblings and the
partial parse tree. To save the constraint with a grammar, also override ``to_dict`` and
``from_dict``:

```python
from SRToolkit.utils.grammar import GrammarConstraint


class ForbidSymbol(GrammarConstraint):
    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def allows(self, slot, rule, global_):
        return self.symbol not in rule.rhs

    def to_dict(self):
        return {**super().to_dict(), "symbol": self.symbol}

    @classmethod
    def from_dict(cls, d):
        return cls(d["symbol"])
```

[GrammarConstraint.from_dict][SRToolkit.utils.grammar.constraints.GrammarConstraint.from_dict]
imports the class by its saved path, so user-defined constraints load without being registered
anywhere. Define the class at module level in an importable module, not in ``__main__``, a notebook
or a function.

## Dimensional consistency

[DimensionalConsistency][SRToolkit.utils.grammar.constraints.DimensionalConsistency] supports rules
of three shapes. A rule's role comes from its terminals, brackets ignored:

- one ``"op"`` or ``"fn"`` terminal, with as many non-terminals as its unit rule accepts: that
  unit rule;
- no terminals and one non-terminal (``E -> F``, ``R -> ( E )``): the requirement passes on;
- one leaf terminal (a variable, named constant, ``"const"`` symbol, or a number: any token
  ``float()`` accepts) and no non-terminals: a leaf.

Any other rule, e.g. ``E -> E + C`` or one with a terminal that is not a library symbol, bracket
or number, raises ``ValueError`` naming the rule when it is a candidate in a derivation;
``Grammar.generate_one`` does not catch it.

Each open slot has a required unit, or "any": the slot may take any unit, but its subtree must
still have no conflict as [ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits]
counts them. The start slot requires the target unit. A slot with required unit ``P`` rejects a leaf
whose unit is not ``P``, and a rule whose result is dimensionless (``EXPONENT``, ``DIMENSIONLESS``,
``power(0)``) if ``P`` is not dimensionless. Every other rule fits; any rule fits an any slot. The
children of a rule with unit rule ``r`` must have these units, the second one decided when it is
expanded, from the finished first child's unit ``U`` (the derivation is leftmost):

| ``r`` | first child | second child |
|---|---|---|
| ``SAME`` | ``P`` | ``U`` |
| ``MULTIPLY`` | any | ``P / U`` |
| ``DIVIDE`` | any | ``U / P`` |
| ``power(k)`` | ``P ** (1/k)``; any for ``power(0)`` | |
| ``DIMENSIONLESS`` | dimensionless | dimensionless |
| ``EXPONENT`` | dimensionless | dimensionless |

Where ``P`` is any, a child given as ``P``, ``P / U``, ``U / P`` or ``P ** (1/k)`` is any too.
``EXPONENT`` (the ``^`` operator) is stricter here than in ``ConsistentUnits``: a dimensional
base raised to a number (``X_0 ^ 2``) is never generated, even though ``ConsistentUnits``
accepts it; postfix powers such as ``^2`` cover it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from ...bundle._relocate import _auto_bind, _import_class
from ..expression_constraints import (
    _DIMENSIONLESS,
    _check_unit_types,
    _check_units_fit,
    _expression_unit,
    _leaf_unit,
    _UnitConflict,
    _validate_limit,
)
from ..expression_tree import is_float, tokens_to_tree
from ..symbol_library import SymbolLibrary
from ..types import CONST, LIT, VAR
from ..units import Unit, UnitRule
from .grammar import ParseTree, ParseTreeNode, Rule

L = TypeVar("L")
G = TypeVar("G")


# ---------------------------------------------------------------------------
# AncestorInfo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AncestorInfo:
    """One ancestor of a slot, an entry of ``ancestors`` in [ExpansionContext][SRToolkit.utils.grammar.constraints.ExpansionContext].

    Attributes:
        nonterminal: The non-terminal expanded at the ancestor.
        rule: The rule applied there.
        child_index: Position, among the non-terminals of ``rule.rhs`` and from 0, of the child that
            leads toward the slot.
    """

    nonterminal: str
    rule: Rule
    child_index: int


# ---------------------------------------------------------------------------
# ExpansionContext
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExpansionContext(Generic[L]):
    """Read-only view of the slot being expanded, passed to a constraint's ``allows`` and ``update``.

    Attributes:
        nonterminal: The non-terminal of the slot.
        local: This constraint's local state for the slot.
        steps: Number of rules applied so far in the derivation.
        parent_rule: The rule that created the slot; ``None`` for the start slot.
        child_index: Position of the slot among the non-terminals of ``parent_rule.rhs``, from 0;
            ``None`` for the start slot.
        ancestors: The slot's ancestors, from the root to its parent.
        partial_tree: Root of the parse tree built so far; constraints must not modify it.
        nonterminals: All non-terminals of the grammar.
        siblings: Subtrees of the non-terminals before the slot in ``parent_rule.rhs``, in order;
            ``()`` for a first child and the start slot. They are finished, since the leftmost slot
            is expanded first.
        frontier_size: Number of open slots, this one included.
    """

    nonterminal: str
    local: L
    steps: int
    parent_rule: Rule | None
    child_index: int | None
    ancestors: tuple[AncestorInfo, ...]
    partial_tree: ParseTreeNode
    nonterminals: frozenset[str]
    frontier_size: int = 1
    siblings: tuple[ParseTreeNode, ...] = ()


# ---------------------------------------------------------------------------
# GrammarConstraint protocol
# ---------------------------------------------------------------------------


class GrammarConstraint(Generic[L, G]):
    """Base class for constraints that prune which rules a grammar derivation may apply.

    Override [allows][SRToolkit.utils.grammar.constraints.GrammarConstraint.allows]; a constraint
    with state also overrides ``initial_local`` or ``initial_global`` and ``update`` (see the module
    docstring). A constraint holds only its configuration, so one instance can serve many
    derivations.

    Attributes:
        nonterminals: If set, ``allows`` is consulted only at slots whose non-terminal is in it;
            other slots accept every rule. ``None`` means every slot.
        rule_names: If set, ``allows`` is consulted only for rules whose name is in it; other rules
            are accepted. ``None`` means every rule.

    Set the scope on an instance (``c.nonterminals = frozenset({"F"})``) or as class attributes
    of a subclass; ``to_dict`` saves it and ``GrammarConstraint.from_dict`` restores it.

    See Also:
        - [Grammar.add_constraint][SRToolkit.utils.grammar.grammar.Grammar.add_constraint]: register a
          constraint with a grammar.

    Examples:
        >>> from SRToolkit.utils.grammar import Grammar, Rule
        >>> g = Grammar([Rule("E", ["x"]), Rule("E", ["y"])])
        >>> class RejectY(GrammarConstraint):
        ...     def allows(self, slot, rule, global_): return rule.rhs != ["y"]
        >>> g.add_constraint(RejectY())
        >>> d = g.start_derivation("E")
        >>> [r.rhs for r in d.options()]
        [['x']]
    """

    nonterminals: frozenset[str] | None = None
    rule_names: frozenset[str] | None = None

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary that [from_dict][SRToolkit.utils.grammar.constraints.GrammarConstraint.from_dict] rebuilds the constraint from.

        The base implementation saves only the class path; a subclass with constructor arguments adds
        them (see the module docstring).

        Returns:
            A dictionary with at least the key ``"constraint_class"``.
        """
        d: dict[str, Any] = {"constraint_class": f"{self.__class__.__module__}.{self.__class__.__qualname__}"}
        for scope in ("nonterminals", "rule_names"):
            if getattr(self, scope) is not None:
                d[scope] = sorted(getattr(self, scope))
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "GrammarConstraint":
        """Rebuild a constraint from the output of [to_dict][SRToolkit.utils.grammar.constraints.GrammarConstraint.to_dict].

        Called on ``GrammarConstraint``, it imports the class saved under ``"constraint_class"``,
        built-in or user-defined, and calls that class's ``from_dict``. A subclass must override it.

        Args:
            d: A dictionary returned by ``to_dict``.

        Returns:
            The rebuilt constraint.

        Raises:
            ImportError: If the saved class cannot be imported, e.g. it was defined in ``__main__``.
            TypeError: If the saved class is not a ``GrammarConstraint`` subclass, or is the base
                class itself.
            NotImplementedError: If called on a subclass that does not override it.
            KeyError: If ``d`` has no ``"constraint_class"``.

        Examples:
            >>> from SRToolkit.utils.grammar import GrammarConstraint, MaxDepth
            >>> c = GrammarConstraint.from_dict(MaxDepth(5).to_dict())
            >>> isinstance(c, MaxDepth) and c.limit == 5
            True
        """
        if cls is GrammarConstraint:
            d = _auto_bind(d)
            resolved: type[GrammarConstraint[Any, Any]] = _import_class(
                d["constraint_class"], "constraint", GrammarConstraint
            )
            constraint = resolved.from_dict(d)
            for scope in ("nonterminals", "rule_names"):
                if scope in d:
                    setattr(constraint, scope, frozenset(d[scope]))
            return constraint
        raise NotImplementedError(f"{cls.__name__}.from_dict is not implemented.")

    def initial_local(self, start: str) -> L:
        """Return the local state of the start slot.

        Args:
            start: The non-terminal the derivation starts from.

        Returns:
            The start slot's local state; ``None`` by default.
        """
        return None  # type: ignore[return-value]

    def initial_global(self) -> G:
        """Return the global state at the start of a derivation.

        Returns:
            The initial global state; ``None`` by default.
        """
        return None  # type: ignore[return-value]

    def allows(self, slot: ExpansionContext[L], rule: Rule, global_: G) -> bool:
        """Return whether ``rule`` may be applied at ``slot``.

        Consulted only for slots and rules within the scope set by ``nonterminals`` and
        ``rule_names``. The default allows every rule.

        Args:
            slot: The slot being expanded, with this constraint's local state.
            rule: A candidate rule for the slot's non-terminal.
            global_: This constraint's global state.

        Returns:
            ``True`` to keep the rule among the options.
        """
        return True

    def update(self, slot: ExpansionContext[L], rule: Rule, global_: G) -> tuple[list[L], G]:
        """Return the children's local states and the new global state after ``rule`` is applied at ``slot``.

        Called for every applied rule, in scope or not. The default gives every child the slot's
        local state and keeps the global state.

        Args:
            slot: The slot ``rule`` was applied at, as it was before the application.
            rule: The applied rule.
            global_: The global state before the application.

        Returns:
            ``(child_locals, new_global)``: one local state per non-terminal of ``rule.rhs``, in
            order, and the new global state.
        """
        n = sum(1 for s in rule.rhs if s in slot.nonterminals)
        return [slot.local] * n, global_


# ---------------------------------------------------------------------------
# Built-in constraints
# ---------------------------------------------------------------------------


class MaxDepth(GrammarConstraint[int, None]):
    """Limit the depth of the parse tree.

    Rules that introduce non-terminals are allowed only at depth below ``limit``, the root being at
    depth 0, so every root-to-leaf path has at most ``limit + 1`` rule applications: with
    ``E -> E + E | x``, ``MaxDepth(1)`` generates ``x`` and ``x + x``. The depth counts rule
    applications, not expression nesting; in the grammar of
    [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library] a variable
    alone takes four (``E -> F -> T -> V -> X_0``), and small limits often leave a slot with no
    allowed rule (see the module docstring).

    Args:
        limit: Number of levels at which rules with non-terminals are allowed; ``0`` allows only
            rules made of terminals.

    Raises:
        ValueError: If ``limit`` is not a non-negative ``int``.

    See Also:
        - [MaxTreeDepth][SRToolkit.utils.expression_constraints.MaxTreeDepth]: limit the height of
          the expression tree instead.

    Examples:
        >>> from SRToolkit.utils.grammar import Grammar, Rule
        >>> g = Grammar([Rule("E", ["E", "+", "E"]), Rule("E", ["x"])])
        >>> g.add_constraint(MaxDepth(0))
        >>> [r.rhs for r in g.start_derivation("E").options()]
        [['x']]
    """

    def __init__(self, limit: int) -> None:
        self.limit = _validate_limit(limit, "MaxDepth")

    def to_dict(self) -> dict:
        return {**super().to_dict(), "limit": self.limit}

    @classmethod
    def from_dict(cls, d: dict) -> "MaxDepth":
        return cls(d["limit"])

    def initial_local(self, start: str) -> int:
        return self.limit

    def allows(self, slot: ExpansionContext[int], rule: Rule, global_: None) -> bool:
        if slot.local <= 0:
            has_nt = any(s in slot.nonterminals for s in rule.rhs)
            return not has_nt
        return True

    def update(self, slot: ExpansionContext[int], rule: Rule, global_: None) -> tuple[list[int], None]:
        n = sum(1 for s in rule.rhs if s in slot.nonterminals)
        return [slot.local - 1] * n, None


class MaxNodes(GrammarConstraint[None, int]):
    """Limit the number of rule applications in a derivation.

    A rule is allowed only if the applications so far, plus this one, plus one for every slot still
    open afterwards, are at most ``limit``. A derivation never exceeds ``limit`` (``MaxNodes(0)``
    generates nothing), but in a grammar where a non-terminal needs several applications to
    finish, such as that of
    [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library]
    (``E -> F -> T -> V -> X_0``), it can reach a slot with no allowed rule (see the module
    docstring).

    Args:
        limit: The largest number of rule applications.

    Raises:
        ValueError: If ``limit`` is not a non-negative ``int``.

    See Also:
        - [MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize]: limit the number of
          expression nodes instead.

    Examples:
        >>> from SRToolkit.utils.grammar import Grammar, Rule
        >>> g = Grammar([Rule("E", ["E", "+", "E"]), Rule("E", ["x"])])
        >>> g.add_constraint(MaxNodes(1))
        >>> [r.rhs for r in g.start_derivation("E").options()]
        [['x']]
    """

    def __init__(self, limit: int) -> None:
        self.limit = _validate_limit(limit, "MaxNodes")

    def to_dict(self) -> dict:
        return {**super().to_dict(), "limit": self.limit}

    @classmethod
    def from_dict(cls, d: dict) -> "MaxNodes":
        return cls(d["limit"])

    def initial_global(self) -> int:
        return 0

    def allows(self, slot: ExpansionContext[None], rule: Rule, global_: int) -> bool:
        n_children = sum(1 for s in rule.rhs if s in slot.nonterminals)
        # After this application, the remaining open slots will be:
        # (frontier_size - 1) existing slots + n_children new slots.
        # Each requires at least one application, so the minimum total is:
        # global_ + 1 (this) + (frontier_size - 1 + n_children) remaining.
        min_total = global_ + slot.frontier_size + n_children
        return min_total <= self.limit

    def update(self, slot: ExpansionContext[None], rule: Rule, global_: int) -> tuple[list[None], int]:
        n = sum(1 for s in rule.rhs if s in slot.nonterminals)
        return [None] * n, global_ + 1


class MaxOccurrences(GrammarConstraint[None, int]):
    """Limit how often a terminal occurs in the generated expression.

    A rule is rejected if the occurrences so far in the whole expression (all branches) plus those
    in its ``rhs`` would exceed ``limit``, so ``E -> x * x`` is rejected under a limit of 1.

    Args:
        symbol: The terminal to count.
        limit: The largest number of occurrences allowed.

    Raises:
        ValueError: If ``limit`` is not a non-negative ``int``.

    See Also:
        - [MaxSymbolCount][SRToolkit.utils.expression_constraints.MaxSymbolCount]: the same check on
          finished expressions, also for a group of symbols.

    Examples:
        >>> from SRToolkit.utils.grammar import Grammar, Rule
        >>> g = Grammar([Rule("E", ["x", "*", "x"]), Rule("E", ["x"])])
        >>> g.add_constraint(MaxOccurrences("x", 1))
        >>> [r.rhs for r in g.start_derivation("E").options()]
        [['x']]
    """

    def __init__(self, symbol: str, limit: int) -> None:
        self.symbol = symbol
        self.limit = _validate_limit(limit, "MaxOccurrences")

    def to_dict(self) -> dict:
        return {**super().to_dict(), "symbol": self.symbol, "limit": self.limit}

    @classmethod
    def from_dict(cls, d: dict) -> "MaxOccurrences":
        return cls(d["symbol"], d["limit"])

    def initial_global(self) -> int:
        return 0

    def allows(self, slot: ExpansionContext[None], rule: Rule, global_: int) -> bool:
        return global_ + rule.rhs.count(self.symbol) <= self.limit

    def update(self, slot: ExpansionContext[None], rule: Rule, global_: int) -> tuple[list[None], int]:
        n = sum(1 for s in rule.rhs if s in slot.nonterminals)
        count = rule.rhs.count(self.symbol)
        return [None] * n, global_ + count


class NoNested(GrammarConstraint[bool, None]):
    """Forbid symbols of a group from occurring anywhere below one of the group.

    The same symbol counts: ``NoNested("sin")`` forbids ``sin(sin(x))`` and ``sin(cos(sin(x)))``,
    and ``NoNested(["sin", "cos"])`` also ``sin(cos(x))``. Once a rule containing a group symbol is
    applied, all its non-terminal children count as inside the group, so in a rule such as
    ``E -> sin ( E ) + F``, ``F`` does too.

    Args:
        symbols: A terminal, or an iterable of terminals forming the group.

    Raises:
        ValueError: If the group is empty.

    See Also:
        - [NoNesting][SRToolkit.utils.expression_constraints.NoNesting]: the same check on finished
          expressions.

    Examples:
        >>> from SRToolkit.utils.grammar import Grammar, Rule
        >>> g = Grammar([
        ...     Rule("E", ["sin", "(", "E", ")"]),
        ...     Rule("E", ["cos", "(", "E", ")"]),
        ...     Rule("E", ["x"]),
        ... ])
        >>> g.add_constraint(NoNested(["sin", "cos"]))
        >>> d = g.start_derivation("E")
        >>> d.apply(g.rules_for("E")[0])  # sin ( E )
        >>> [r.rhs for r in d.options()]
        [['x']]
    """

    def __init__(self, symbols: str | Iterable[str]) -> None:
        if isinstance(symbols, str):
            self.symbols: frozenset[str] = frozenset({symbols})
        else:
            self.symbols = frozenset(symbols)
        if not self.symbols:
            raise ValueError("NoNested: the group of symbols is empty.")

    def to_dict(self) -> dict:
        return {**super().to_dict(), "symbols": sorted(self.symbols)}

    @classmethod
    def from_dict(cls, d: dict) -> "NoNested":
        return cls(d["symbols"])

    def initial_local(self, start: str) -> bool:
        return False

    def allows(self, slot: ExpansionContext[bool], rule: Rule, global_: None) -> bool:
        if slot.local:
            return self.symbols.isdisjoint(rule.rhs)
        return True

    def update(self, slot: ExpansionContext[bool], rule: Rule, global_: None) -> tuple[list[bool], None]:
        n = sum(1 for s in rule.rhs if s in slot.nonterminals)
        under = slot.local or not self.symbols.isdisjoint(rule.rhs)
        return [under] * n, None


# ---------------------------------------------------------------------------
# DimensionalConsistency
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Second:
    # Local state of a second child: its required unit follows from the finished first sibling.
    rule: UnitRule
    parent: Unit | None


class DimensionalConsistency(GrammarConstraint[Any, None]):
    """Generate only expressions whose units are consistent and equal to the target's.

    Prunes a grammar's derivations so that every expression it completes passes
    [ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits] with the same units:
    variables and named constants (``"lit"`` symbols) have the given units; free constants, numbers
    and named constants without a unit are dimensionless. How an operator or function combines units
    is its [UnitRule][SRToolkit.utils.units.UnitRule] in ``symbol_library``. This holds for grammars
    whose parse tree is the tree of the emitted expression, as with
    [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library]. The module
    docstring lists the supported rule shapes and how the required units pass down the tree.

    Generation can be slow for target units combining several dimensions: a derivation often
    reaches a slot whose required unit no allowed rule can produce, and
    [Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one] starts again (e.g. 1-2 %
    of derivations succeed for ``m s^-1``). Every generated expression is correct; raise
    ``max_retries`` or give the grammar fewer choices.

    The attributes are read-only after construction: to change a unit, create a new instance.

    Args:
        variable_units: The unit of every variable of ``symbol_library``, keyed by token.
        target_unit: The unit of the generated expressions.
        symbol_library: The library the grammar's terminals come from: their types and unit rules.
        named_constant_units: Units of named constants, keyed by ``"lit"`` token; named constants left out are
            dimensionless. ``None`` means none.

    Raises:
        TypeError: If a unit is not a [Unit][SRToolkit.utils.units.Unit].
        ValueError: If a variable of ``symbol_library`` has no unit, or a key of ``variable_units``
            or ``named_constant_units`` is not a ``"var"`` or ``"lit"`` symbol of it; the message lists
            every problem.

    Attributes:
        variable_units: A copy of ``variable_units`` as a dict.
        target_unit: The target unit.
        symbol_library: The symbol library, as given.
        named_constant_units: A copy of ``named_constant_units`` as a dict; ``{}`` if none were given.

    See Also:
        - [ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits]: check the units
          of a finished expression.

    Examples:
        >>> import numpy as np
        >>> from SRToolkit.utils import ConsistentUnits, SymbolLibrary
        >>> from SRToolkit.utils import units as u
        >>> from SRToolkit.utils.grammar import Grammar, MaxDepth
        >>> sl = SymbolLibrary.from_symbol_list(["+", "*", "/", "sin", "C"], num_variables=2)
        >>> units = {"X_0": u.m, "X_1": u.s}
        >>> g = Grammar.from_symbol_library(sl)
        >>> g.add_constraint(DimensionalConsistency(units, u.m / u.s, sl))
        >>> g.add_constraint(MaxDepth(8))
        >>> np.random.seed(0)
        >>> expr = g.generate_one(max_retries=50)
        >>> check = ConsistentUnits(units, u.m / u.s)
        >>> check.setup(sl)
        >>> check.pre_check(expr).passed
        True
    """

    def __init__(
        self,
        variable_units: Mapping[str, Unit],
        target_unit: Unit,
        symbol_library: SymbolLibrary,
        named_constant_units: Mapping[str, Unit] | None = None,
    ) -> None:
        _check_unit_types("DimensionalConsistency", variable_units, target_unit, named_constant_units)
        self.variable_units = dict(variable_units)
        self.target_unit = target_unit
        self.symbol_library = symbol_library
        self.named_constant_units = dict(named_constant_units or {})
        self._sibling_units: dict[tuple[str, ...], Unit] = {}
        _check_units_fit("DimensionalConsistency", symbol_library, self.variable_units, self.named_constant_units)

    def to_dict(self) -> dict:
        """Return a JSON-safe dictionary that ``from_dict`` rebuilds the constraint from.

        Returns:
            The class path, the units and the symbol library, each in its ``to_dict`` form.
        """
        return {
            **super().to_dict(),
            "variable_units": {t: v.to_dict() for t, v in self.variable_units.items()},
            "target_unit": self.target_unit.to_dict(),
            "symbol_library": self.symbol_library.to_dict(),
            "named_constant_units": {t: v.to_dict() for t, v in self.named_constant_units.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DimensionalConsistency":
        """Rebuild the constraint from the output of ``to_dict``.

        Args:
            d: A dictionary produced by ``to_dict``.

        Returns:
            The rebuilt constraint.

        Raises:
            ValueError: If ``d`` has no ``"symbol_library"`` (a file saved by an earlier version of
                this class, which cannot be loaded), or a saved unit or the library is invalid.
            KeyError: If another key is missing.
        """
        if "symbol_library" not in d:
            raise ValueError(
                "DimensionalConsistency.from_dict: no 'symbol_library'; the constraint was saved by an earlier "
                "version, whose files cannot be loaded."
            )
        return cls(
            {t: Unit.from_dict(v) for t, v in d["variable_units"].items()},
            Unit.from_dict(d["target_unit"]),
            SymbolLibrary.from_dict(d["symbol_library"]),
            {t: Unit.from_dict(v) for t, v in d["named_constant_units"].items()},
        )

    def initial_local(self, start: str) -> Any:
        return self.target_unit

    def allows(self, slot: ExpansionContext[Any], rule: Rule, global_: None) -> bool:
        """Return whether ``rule`` fits the slot's required unit (see the module docstring).

        Returns:
            ``True`` if the rule fits.

        Raises:
            ValueError: If ``rule`` has a shape the constraint does not support, or the grammar is
                ambiguous, e.g. infix rules without brackets (a finished subtree's tokens parse to a
                tree with a unit conflict).
        """
        required = self._required(slot)
        shape = self._shape(rule, slot.nonterminals)
        if required is None or shape is None:
            return True
        if isinstance(shape, Unit):  # a leaf
            return shape == required
        if shape in (UnitRule.EXPONENT, UnitRule.DIMENSIONLESS) or shape.exponent == 0:
            return required == _DIMENSIONLESS
        return True

    def update(self, slot: ExpansionContext[Any], rule: Rule, global_: None) -> tuple[list[Any], None]:
        required = self._required(slot)
        shape = self._shape(rule, slot.nonterminals)
        if isinstance(shape, Unit):  # a leaf
            return [], None
        if shape is None:  # pass-through
            return [required], None
        n = sum(1 for s in rule.rhs if s in slot.nonterminals)
        if shape == UnitRule.SAME:  # the second operand needs the first one's unit; no parent needed
            return ([required] if n == 1 else [required, _Second(shape, None)]), None
        if shape in (UnitRule.MULTIPLY, UnitRule.DIVIDE):
            return [None, _Second(shape, required)], None
        if shape.exponent is not None:  # power(k)
            if shape.exponent == 0 or required is None:
                return [None], None
            return [required ** (1 / shape.exponent)], None
        return [_DIMENSIONLESS] * n, None  # DIMENSIONLESS, EXPONENT

    def _required(self, slot: ExpansionContext[Any]) -> Unit | None:
        # The unit the slot must have (None: any). A second child's requirement depends on the unit U
        # of its finished first sibling.
        local = slot.local
        if not isinstance(local, _Second):
            return local
        tokens = tuple(ParseTree(slot.siblings[0]).to_token_list())
        u = self._sibling_units.get(tokens)
        if u is None:
            u = self._tokens_unit(tokens)
            if len(self._sibling_units) >= 4096:  # a cache, not a record: keep it bounded
                self._sibling_units.clear()
            self._sibling_units[tokens] = u
        if local.rule == UnitRule.SAME:
            return u
        if local.parent is None:
            return None
        return local.parent / u if local.rule == UnitRule.MULTIPLY else u / local.parent

    def _tokens_unit(self, tokens: tuple[str, ...]) -> Unit:
        # Unit of a finished subtree's tokens; computed once per distinct subtree (allows runs per candidate).
        try:
            u = _expression_unit(
                tokens_to_tree(list(tokens), self.symbol_library),
                self.symbol_library,
                self.variable_units,
                self.named_constant_units,
            )
        except _UnitConflict:
            # Impossible if the emitted tokens parse to the derived tree (the documented precondition).
            raise ValueError(
                f"DimensionalConsistency: the finished subtree {' '.join(tokens)!r} parses to an expression with a "
                "unit conflict; the grammar is ambiguous (its emitted tokens parse to another tree)."
            ) from None
        return u

    def _shape(self, rule: Rule, nonterminals: frozenset[str]) -> None | Unit | UnitRule:
        # None for a pass-through rule, the leaf's Unit for a leaf, or the UnitRule of the rule's
        # operator or function; ValueError for an unsupported shape.
        terminals = [s for s in rule.rhs if s not in nonterminals and s not in ("(", ")")]
        n = sum(1 for s in rule.rhs if s in nonterminals)
        if not terminals and n == 1:
            return None
        if len(terminals) == 1:
            token = terminals[0]
            symbol = self.symbol_library.get(token)
            kind = None if symbol is None else symbol.type
            if n == 0 and (kind in (VAR, LIT, CONST) or is_float(token)):
                return _leaf_unit(token, self.variable_units, self.named_constant_units)
            unit_rule = None if symbol is None else symbol.unit_rule
            if unit_rule is not None and n in unit_rule.arities:
                return unit_rule
        raise ValueError(
            f"DimensionalConsistency: unsupported rule {rule.lhs} -> {' '.join(rule.rhs)}; a rule needs one "
            "operator or function terminal with as many non-terminals as its unit rule accepts, one leaf "
            "terminal, or no terminals and one non-terminal."
        )
