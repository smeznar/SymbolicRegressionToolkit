"""Constraints that prune a grammar's derivations while expressions are generated.

A [GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint] is a hard filter: at
each derivation step its [allows][SRToolkit.utils.grammar.constraints.GrammarConstraint.allows]
method decides which candidate rules may be applied at the open slot. Register constraints with
[Grammar.add_constraint][SRToolkit.utils.grammar.grammar.Grammar.add_constraint]; a rule is offered only if
every constraint allows it. A grammar also takes the constraints of a task
(see "Expression constraints" below).

## Built-in constraints

These limit the derivation:

| Constraint | Limits |
|---|---|
| [MaxDepth][SRToolkit.utils.grammar.constraints.MaxDepth] | the depth of the parse tree |
| [MaxNodes][SRToolkit.utils.grammar.constraints.MaxNodes] | the number of rule applications |

Constraints do not check that the grammar can still finish. A derivation can reach an open slot where no rule is allowed, e.g.
under ``MaxDepth`` or ``MaxNodes`` in a grammar where a non-terminal needs several rule applications
to finish, such as the one [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library]
builds (``E -> F -> T -> V -> X_0``). [Derivation.generate][SRToolkit.utils.grammar.derivation.Derivation.generate]
then raises [DerivationError][SRToolkit.utils.grammar.derivation.DerivationError]; [Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one]
starts again and returns ``None`` if every attempt fails. ``MaxDepth`` and ``MaxNodes`` count
parse-tree steps; to limit the expression itself, use
[MaxTreeDepth][SRToolkit.utils.expression_constraints.MaxTreeDepth] or
[MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize].

## Expression constraints

[Grammar.add_constraint][SRToolkit.utils.grammar.grammar.Grammar.add_constraint] also takes an
[ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint], such as those of
a task: for example [NoNesting][SRToolkit.utils.expression_constraints.NoNesting],
[MaxSymbolCount][SRToolkit.utils.expression_constraints.MaxSymbolCount] or
[ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits]. Set it up first:

    >>> from SRToolkit.utils import NoNesting, SymbolLibrary
    >>> from SRToolkit.utils.grammar import Grammar
    >>> library = SymbolLibrary.default_symbols(1)
    >>> no_nesting = NoNesting(["sin", "cos"])
    >>> no_nesting.setup(library)
    >>> g = Grammar.from_grammar_string("E -> 'sin' '(' E ')' | 'cos' '(' E ')' | 'X_0'", start="E")
    >>> g.add_constraint(no_nesting)
    >>> d = g.start_derivation("E")
    >>> d.apply(d.options()[0])  # sin ( E )
    >>> [r.rhs for r in d.options()]
    [['X_0']]

A rule is offered if the unfinished expression after it passes the constraint's
[partial_check][SRToolkit.utils.expression_constraints.ExpressionConstraint.partial_check]. The rule
that finishes the expression is offered if the finished tokens pass ``pre_check``, so every
expression the grammar generates does. A constraint without a ``partial_check`` is checked only then.

Every rule must be a complete piece of an expression, with a non-terminal for each open operand:
``E -> E + F``, ``E -> sin ( E ) + C``, ``E -> F`` or ``R -> ( E )``. A rule such as ``Tail -> + E``, or
one with a terminal that is not in the symbol library, raises ``ValueError`` when a derivation
starts. The rules should also write the brackets the expression needs. With ``E -> E + E | E * E``,
the derivation of ``(a + b) * c`` gives the tokens ``a + b * c``. Nothing invalid is generated then
either, but valid expressions can be left out on the way.

With ``ConsistentUnits``, a target that combines several dimensions often leads to a slot where no
rule is allowed (e.g. only a few percent of derivations succeed for ``m s^-1``). Give
[Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one] more ``max_retries`` or the
grammar fewer choices.

## Writing a constraint

Subclass [GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint] and override
[allows][SRToolkit.utils.grammar.constraints.GrammarConstraint.allows]. It judges a rule at a slot, the
non-terminal the rule would expand. The slot, an
[ExpansionContext][SRToolkit.utils.grammar.constraints.ExpansionContext], knows its depth, the
non-terminals and rules above it and how often each symbol and rule was used so far.

To save the constraint with a grammar, also override ``to_dict`` and ``from_dict``:

```python
from SRToolkit.utils.grammar import GrammarConstraint


class AtMost(GrammarConstraint):
    def __init__(self, symbol: str, limit: int) -> None:
        self.symbol = symbol
        self.limit = limit

    def allows(self, slot, rule, global_):
        return slot.count(self.symbol) + rule.rhs.count(self.symbol) <= self.limit

    def to_dict(self):
        return {**super().to_dict(), "symbol": self.symbol, "limit": self.limit}

    @classmethod
    def from_dict(cls, d):
        return cls(d["symbol"], d["limit"])
```

[GrammarConstraint.from_dict][SRToolkit.utils.grammar.constraints.GrammarConstraint.from_dict]
imports the class by its saved path, so user-defined constraints load without being registered
anywhere. Define the class at module level in an importable module, not in ``__main__``, a notebook
or a function.

### Structure

For rules about what the parts of the derivation contain,
[ExpansionContext.aggregate][SRToolkit.utils.grammar.constraints.ExpansionContext.aggregate] collects
information from the bottom of the parse tree up to its root, as if the rule were already applied.
This forbids subtracting something from itself:

    >>> from SRToolkit.utils.grammar import Grammar, Rule
    >>> class NoSelfSubtraction(GrammarConstraint):
    ...     def _text(self, rule, values):  # None: not finished, False: subtracts something from itself
    ...         if False in values or ("-" in rule.rhs and None not in values and values[0] == values[1]):
    ...             return False
    ...         return None if None in values else (*rule.rhs, *values)
    ...     def allows(self, slot, rule, global_):
    ...         return slot.aggregate(rule, self._text, hole_value=None) is not False
    >>> g = Grammar([Rule("E", ["E", "-", "E"]), Rule("E", ["x"]), Rule("E", ["y"])])
    >>> g.add_constraint(NoSelfSubtraction())
    >>> minus, x, y = g.rules_for("E")
    >>> d = g.start_derivation("E")
    >>> d.apply(minus)
    >>> d.apply(x)
    >>> [r.rhs for r in d.options()]
    [['E', '-', 'E'], ['y']]

### State

A constraint that must remember something the derivation does not hold, such as a random limit for
each expression, or something expensive to compute again, can keep state. It then also overrides
``initial_local`` or ``initial_global`` and ``update``. The state belongs to the derivation, not the
constraint, so one instance can serve many derivations. It comes in two kinds:

- **Local** state belongs to one open slot; ``update`` passes it from a slot to the slot's children
  (e.g. a budget that is split between them).
- **Global** state is one value for the whole derivation (e.g. the random limit).

``update`` must return new values and never change the old ones, because
[Derivation.undo][SRToolkit.utils.grammar.derivation.Derivation.undo] goes back to them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ...bundle._relocate import _auto_bind, _import_class
from ..expression_constraints import (
    ExpressionConstraint,
    _validate_limit,
)
from .grammar import ParseTreeNode, Rule

if TYPE_CHECKING:  # derivation imports this module
    from .derivation import Derivation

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
class ExpansionContext[L]:
    """Read-only view of the slot being expanded, passed to a constraint's ``allows`` and ``update``.

    Use it only during the call; it does not describe the slot any more once the derivation goes on.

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
    _derivation: Derivation = field(default=None, repr=False, compare=False)  # type: ignore[assignment]

    @property
    def depth(self) -> int:
        """Number of rules applied above the slot; 0 for the start slot."""
        return len(self.ancestors)

    def count(self, symbols: str | Iterable[str]) -> int:
        """Return how often the given terminals occur in the derivation so far.

        Args:
            symbols: A terminal, or several, whose occurrences are added up.

        Returns:
            The number of occurrences, on both sides of the slot.
        """
        return sum(self._derivation._counts[s] for s in _group(symbols))

    def rule_count(self, rule: Rule) -> int:
        """Return how often a rule was applied so far.

        Args:
            rule: The rule; an equal one counts as the same.

        Returns:
            The number of applications in the whole derivation.
        """
        return self._derivation._rule_count(rule)

    def inside(self, symbols: str | Iterable[str]) -> bool:
        """Return whether a rule applied above the slot contains one of the symbols.

        Args:
            symbols: A terminal, or several.

        Returns:
            ``True`` if there is such a rule, wherever the symbol stands in it: in
            ``E -> sin ( E ) + F``, both ``E`` and ``F`` are inside ``sin``. To look only at the operand of
            ``sin``, use [NoNesting][SRToolkit.utils.expression_constraints.NoNesting].
        """
        group = _group(symbols)
        return any(not group.isdisjoint(ancestor.rule.rhs) for ancestor in self.ancestors)

    def aggregate[R](self, rule: Rule, combine: Callable[[Rule, tuple[R, ...]], R], hole_value: R) -> R:
        """Collect information from the bottom of the parse tree up to its root, with ``rule`` applied at the slot.

        ``combine`` is called for an expanded non-terminal after all those below it (see "Structure" in
        the module docstring for an example). Its results for finished parts are remembered. Therefore
        ``combine`` must depend only on its arguments and on data that does not change, and must not
        change the results it is given.

        To profit from the remembered results, pass the same function every time, e.g. a method. A
        ``lambda`` written in the call is a new function each time, so everything is computed again.

        Args:
            rule: The rule to apply at the slot, usually the one being judged.
            combine: ``combine(rule, values)`` returns the result for a non-terminal from the rule
                applied there and the results for the non-terminals of ``rule.rhs``, from left to right.
            hole_value: The result to use for every slot that is still open.

        Returns:
            The result for the start symbol.

        See Also:
            - [PartialExpression.aggregate][SRToolkit.utils.partial_expression.PartialExpression.aggregate]:
              the same for expression constraints.
        """
        return self._derivation._aggregate(rule, combine, hole_value)


def _group(symbols: str | Iterable[str]) -> set[str]:
    return {symbols} if isinstance(symbols, str) else set(symbols)


# ---------------------------------------------------------------------------
# GrammarConstraint protocol
# ---------------------------------------------------------------------------


class GrammarConstraint[L, G]:
    """Base class for constraints that prune which rules a grammar derivation may apply.

    Override [allows][SRToolkit.utils.grammar.constraints.GrammarConstraint.allows]; a constraint with
    state also overrides ``initial_local`` or ``initial_global`` and ``update`` (see the module
    docstring). A constraint holds only its configuration, so one instance can serve many
    derivations.

    To limit a constraint to some slots or rules, set the attributes below on an instance
    (``c.nonterminals = frozenset({"F"})``) or in a subclass. They are saved with the constraint.

    Attributes:
        nonterminals: If set, the constraint judges only slots whose non-terminal is in it; other
            slots accept every rule. ``None`` means every slot.
        rule_names: If set, the constraint judges only rules whose name is in it; other rules are
            accepted. ``None`` means every rule.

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
    def from_dict(cls, d: dict) -> GrammarConstraint:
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

        Called for every applied rule, in scope or not. Return new values and never change the old
        ones: [Derivation.undo][SRToolkit.utils.grammar.derivation.Derivation.undo] goes back to them.
        The default gives every child the slot's local state and keeps the global state.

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


class MaxDepth(GrammarConstraint[None, None]):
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
    def from_dict(cls, d: dict) -> MaxDepth:
        return cls(d["limit"])

    def allows(self, slot: ExpansionContext[None], rule: Rule, global_: None) -> bool:
        return slot.depth < self.limit or not any(s in slot.nonterminals for s in rule.rhs)


class MaxNodes(GrammarConstraint[None, None]):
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
    def from_dict(cls, d: dict) -> MaxNodes:
        return cls(d["limit"])

    def allows(self, slot: ExpansionContext[None], rule: Rule, global_: None) -> bool:
        # The rules applied so far, one for every open slot and one for every new slot.
        return slot.steps + slot.frontier_size + sum(s in slot.nonterminals for s in rule.rhs) <= self.limit


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_REMOVED = {"NoNested": "NoNesting", "MaxOccurrences": "MaxSymbolCount", "DimensionalConsistency": "ConsistentUnits"}


def _constraint_from_dict(d: dict) -> GrammarConstraint | ExpressionConstraint:
    """Rebuild a constraint of a saved grammar, of either kind."""
    d = _auto_bind(d)
    module, _, name = d["constraint_class"].rpartition(".")
    if module == __name__ and name in _REMOVED:
        raise ValueError(
            f"The grammar uses {name}, which was removed after version 2.0. Build the grammar again with "
            f"SRToolkit.utils.expression_constraints.{_REMOVED[name]} instead."
        )
    cls = _import_class(d["constraint_class"], "constraint")
    base = ExpressionConstraint if issubclass(cls, ExpressionConstraint) else GrammarConstraint
    return base.from_dict(d)
