"""Step-by-step leftmost derivation of an expression from a grammar.

A [Derivation][SRToolkit.utils.grammar.derivation.Derivation], created with
[Grammar.start_derivation][SRToolkit.utils.grammar.grammar.Grammar.start_derivation], always expands the
leftmost unexpanded non-terminal. To control each choice (e.g. in a custom search), loop
[options][SRToolkit.utils.grammar.derivation.Derivation.options] → choose a rule →
[apply][SRToolkit.utils.grammar.derivation.Derivation.apply]; to choose at random by rule weight,
use [sample][SRToolkit.utils.grammar.derivation.Derivation.sample] or
[generate][SRToolkit.utils.grammar.derivation.Derivation.generate] (see Randomness in
[SRToolkit.utils.grammar.grammar][]).

The grammar's constraints filter [options][SRToolkit.utils.grammar.derivation.Derivation.options].
Each derivation keeps its own constraint state, so one grammar can run many derivations at once. See
[SRToolkit.utils.grammar.constraints][] for writing constraints. To leave a dead end or to try
another rule, take back steps with [undo][SRToolkit.utils.grammar.derivation.Derivation.undo].
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Any

import numpy as np

from ..expression import Expression
from ..partial_expression import HOLE, PartialExpression
from .constraints import AncestorInfo, ExpansionContext
from .grammar import Grammar, ParseTree, ParseTreeNode, Rule, _rule_key


class DerivationError(RuntimeError):
    """Raised when random sampling cannot finish a derivation: a dead end or the step limit.

    [Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one] retries after this
    error; any other exception propagates.
    """


@dataclass(eq=False)
class _Frame:
    """One non-terminal in the derivation, open or expanded."""

    node: ParseTreeNode
    ancestors: tuple[AncestorInfo, ...]
    parent: _Frame | None = None
    siblings: tuple[ParseTreeNode, ...] = ()  # the children of the parent before this one
    locals: dict[int, Any] = field(default_factory=dict)
    children: list[_Frame] = field(default_factory=list)
    results: dict[Callable, Any] = field(default_factory=dict)  # of aggregate, per combine, once finished

    def result(self, combine: Callable) -> Any:
        """Return the result of ``aggregate`` for a finished non-terminal."""
        if combine not in self.results:
            values = tuple(child.result(combine) for child in self.children)
            self.results[combine] = combine(self.node.rule_applied, values)
        return self.results[combine]


class Derivation:
    """A partial expression being derived from a [Grammar][SRToolkit.utils.grammar.Grammar], one rule at a time.

    Create one with [Grammar.start_derivation][SRToolkit.utils.grammar.grammar.Grammar.start_derivation].
    Each step expands the leftmost unexpanded non-terminal; when none is left the derivation is
    [complete][SRToolkit.utils.grammar.derivation.Derivation.complete] and its tokens and parse tree
    can be read.

    Args:
        grammar: The grammar whose rules and constraints the derivation follows.
        start: The non-terminal the derivation starts from.

    See Also:
        - [Grammar.start_derivation][SRToolkit.utils.grammar.grammar.Grammar.start_derivation]: create a derivation.
        - [GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint]: what filters
          [options][SRToolkit.utils.grammar.derivation.Derivation.options].

    Examples:
        >>> from SRToolkit.utils.grammar import Grammar, Rule
        >>> g = Grammar()
        >>> g.add_rule(Rule("E", ["E", "+", "x"]))
        >>> g.add_rule(Rule("E", ["x"]))
        >>> d = g.start_derivation("E")
        >>> [r.rhs for r in d.options()]
        [['E', '+', 'x'], ['x']]
        >>> d.apply(d.options()[0])   # E -> E + x
        >>> d.apply(d.options()[1])   # E -> x
        >>> d.complete
        True
        >>> d.to_token_list()
        ['x', '+', 'x']
    """

    def __init__(self, grammar: Grammar, start: str) -> None:
        self._grammar = grammar
        self._nonterminals: frozenset[str] = frozenset(grammar.nonterminals)
        self._root: ParseTreeNode = ParseTreeNode(start, None)

        initial_frame = _Frame(node=self._root, ancestors=())
        self._globals: dict[int, Any] = {}
        for c in grammar._constraints:
            cid = id(c)
            initial_frame.locals[cid] = c.initial_local(start)
            self._globals[cid] = c.initial_global()
        # _frames[-1] is the current leftmost open slot.
        self._frames: list[_Frame] = [initial_frame]
        # The expression so far, only for expression constraints. The current slot is its first hole.
        self._partial: PartialExpression | None = None
        if grammar._expression_constraints:
            self._partial = PartialExpression(grammar._symbol_library)
        # Per step: the expanded slot, and the globals and the expression before.
        self._history: list[tuple[_Frame, dict[int, Any], PartialExpression | None]] = []
        self._counts: Counter[str] = Counter()  # terminals so far
        self._rule_counts: Counter[tuple] = Counter()

    @property
    def complete(self) -> bool:
        """``True`` when no unexpanded non-terminal is left."""
        return len(self._frames) == 0

    def options(self) -> list[Rule]:
        """Return the rules allowed at the leftmost unexpanded non-terminal.

        Returns:
            The rules for that non-terminal that every constraint of the grammar allows, in the
            order they were added. Rules with weight 0 are included; only
            [sample][SRToolkit.utils.grammar.derivation.Derivation.sample] skips them. Empty if the
            constraints allow none (a dead end).

        Raises:
            RuntimeError: If the derivation is already complete.
        """
        if self.complete:
            raise RuntimeError("Derivation is already complete; no options remain.")

        top = self._frames[-1]
        nt = top.node.symbol
        candidates = self._grammar.rules_for(nt)

        for c in self._grammar._constraints:
            cid = id(c)
            slot = self._slot_for(top, top.locals[cid])
            global_ = self._globals[cid]
            nt_in_scope = c.nonterminals is None or nt in c.nonterminals
            candidates = [
                rule
                for rule in candidates
                if not nt_in_scope
                or (c.rule_names is not None and rule.name not in c.rule_names)
                or c.allows(slot, rule, global_)
            ]
            if not candidates:
                break

        if self._partial is not None:
            candidates = [rule for rule in candidates if self._fits(self._partial, rule)]
        return candidates

    def apply(self, rule: Rule) -> None:
        """Expand the leftmost unexpanded non-terminal with ``rule``.

        ``apply`` does not check the grammar's constraints: choose ``rule`` from
        [options][SRToolkit.utils.grammar.derivation.Derivation.options].

        Args:
            rule: A rule whose ``lhs`` is the leftmost unexpanded non-terminal.

        Raises:
            RuntimeError: If the derivation is already complete, or a constraint's ``update``
                returns the wrong number of child states.
            ValueError: If ``rule.lhs`` is not the leftmost unexpanded non-terminal.

        Examples:
            >>> from SRToolkit.utils.grammar import Grammar, Rule
            >>> g = Grammar()
            >>> g.add_rule(Rule("E", ["E", "+", "F"]))
            >>> g.add_rule(Rule("E", ["x"]))
            >>> g.add_rule(Rule("F", ["y"]))
            >>> d = g.start_derivation("E")
            >>> d.apply(g.rules_for("E")[0])   # E -> E + F
            >>> d.apply(g.rules_for("E")[1])   # E -> x  (leftmost first)
            >>> d.apply(g.rules_for("F")[0])   # F -> y
            >>> d.to_token_list()
            ['x', '+', 'y']
        """
        if self.complete:
            raise RuntimeError("Derivation is already complete.")

        top = self._frames[-1]
        nt = top.node.symbol
        if rule.lhs != nt:
            raise ValueError(f"Rule lhs '{rule.lhs}' does not match current non-terminal '{nt}'.")

        # Ask every constraint first, on the slot as it is before the step, so that a failing
        # update leaves the derivation unchanged.
        n_nt_children = sum(sym in self._nonterminals for sym in rule.rhs)
        updates: list[tuple[int, list[Any]]] = []
        new_globals: dict[int, Any] = {}
        for c in self._grammar._constraints:
            cid = id(c)
            child_locals, new_global = c.update(self._slot_for(top, top.locals[cid]), rule, self._globals[cid])
            if len(child_locals) != n_nt_children:
                raise RuntimeError(
                    f"{type(c).__name__}.update() returned {len(child_locals)} child locals "
                    f"but rule '{rule.lhs} -> {rule.rhs}' has {n_nt_children} non-terminal children."
                )
            updates.append((cid, list(child_locals)))
            new_globals[cid] = new_global
        partial = None if self._partial is None else self._fill(self._partial, rule)

        for sym in rule.rhs:
            child_node = ParseTreeNode(sym, None)
            top.node.children.append(child_node)
            if sym in self._nonterminals:
                ancestors = top.ancestors + (AncestorInfo(nt, rule, len(top.children)),)
                siblings = tuple(f.node for f in top.children)
                top.children.append(_Frame(child_node, ancestors, top, siblings))
            else:
                self._counts[sym] += 1
        top.node.rule_applied = rule
        self._rule_counts[_rule_key(rule)] += 1

        for cid, child_locals in updates:
            for child, local in zip(top.children, child_locals):
                child.locals[cid] = local
        self._history.append((top, self._globals, self._partial))
        self._globals = new_globals
        self._partial = partial

        # The leftmost child ends up last, on top of the stack.
        self._frames.pop()
        self._frames.extend(reversed(top.children))

    def undo(self, steps: int = 1) -> None:
        """Take back the last applied rules, as if they had never been applied.

        The states of the constraints go back too; the random generator does not. Works on a complete
        derivation as well.

        Args:
            steps: Number of rules to take back.

        Raises:
            ValueError: If ``steps`` is negative.
            RuntimeError: If fewer than ``steps`` rules have been applied; none is taken back then.

        Examples:
            >>> from SRToolkit.utils.grammar import Grammar, Rule
            >>> g = Grammar([Rule("E", ["E", "+", "E"]), Rule("E", ["x"]), Rule("E", ["y"])])
            >>> add, x, y = g.rules_for("E")
            >>> d = g.start_derivation("E")
            >>> for rule in (add, x, x):
            ...     d.apply(rule)
            >>> d.undo()
            >>> d.apply(y)
            >>> d.to_token_list()
            ['x', '+', 'y']
        """
        if steps < 0:
            raise ValueError(f"steps must not be negative, got {steps}.")
        if steps > len(self._history):
            raise RuntimeError(f"Cannot undo {steps} steps; only {len(self._history)} rules have been applied.")
        for _ in range(steps):
            frame, self._globals, self._partial = self._history.pop()
            rule = frame.node.rule_applied
            assert rule is not None
            self._rule_counts[_rule_key(rule)] -= 1
            self._counts.subtract(sym for sym in rule.rhs if sym not in self._nonterminals)
            del self._frames[len(self._frames) - len(frame.children) :]
            self._frames.append(frame)
            frame.children = []
            frame.node.children = []
            frame.node.rule_applied = None
            above: _Frame | None = frame
            while above is not None:  # no longer finished
                above.results.clear()
                above = above.parent

    def sample(self, rng: np.random.Generator | None = None) -> None:
        """Apply one rule from [options][SRToolkit.utils.grammar.derivation.Derivation.options], chosen at random by weight.

        Each rule is chosen with probability proportional to its weight; rules of weight 0 are never
        chosen.

        Args:
            rng: Generator to draw from. If ``None``, NumPy's global random state is used.

        Raises:
            DerivationError: If no rule of positive weight is allowed (a dead end).
            RuntimeError: If the derivation is already complete.
        """
        candidates = [r for r in self.options() if r.weight > 0]
        if not candidates:
            raise DerivationError(
                f"No allowed rule of positive weight for '{self._frames[-1].node.symbol}' (dead end)."
            )

        # Draws as src.choice(len(candidates), p=...) does, without its slow checks of p.
        src = np.random if rng is None else rng
        cumulative = list(accumulate(float(r.weight) for r in candidates))
        self.apply(candidates[bisect_right([c / cumulative[-1] for c in cumulative], src.random())])

    def generate(self, max_steps: int = 1000, rng: np.random.Generator | None = None) -> list[str]:
        """Complete the derivation by repeated [sample][SRToolkit.utils.grammar.derivation.Derivation.sample] and return its tokens.

        Continues from the current state, so rules applied earlier are kept.

        Args:
            max_steps: Maximum number of steps taken by this call (earlier steps do not count). A
                negative value means unlimited.
            rng: Generator to draw from. If ``None``, NumPy's global random state is used.

        Returns:
            The terminal tokens of the expression, left to right.

        Raises:
            DerivationError: If a dead end is reached or the derivation does not complete within
                ``max_steps`` steps.

        See Also:
            - [Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one]: sample an
              expression, retrying after dead ends.

        Examples:
            >>> from SRToolkit.utils.grammar import Grammar, Rule
            >>> g = Grammar()
            >>> g.add_rule(Rule("E", ["x"]))
            >>> g.start_derivation("E").generate()
            ['x']
        """
        steps = 0
        while not self.complete:
            if steps >= max_steps >= 0:
                raise DerivationError(f"Derivation did not complete within max_steps={max_steps} steps.")
            self.sample(rng)
            steps += 1
        return self.to_token_list()

    def to_token_list(self) -> list[str]:
        """Return the tokens of the completed expression, left to right.

        Raises:
            RuntimeError: If the derivation is not complete.
        """
        if not self.complete:
            raise RuntimeError("Derivation is not yet complete.")
        return ParseTree(self._root).to_token_list()

    def to_parse_tree(self) -> ParseTree:
        """Return the parse tree of the completed derivation, rooted at the start symbol.

        The tree is a copy: a later [undo][SRToolkit.utils.grammar.derivation.Derivation.undo] does not
        change it.

        Raises:
            RuntimeError: If the derivation is not complete.

        See Also:
            - [Grammar.validate][SRToolkit.utils.grammar.grammar.Grammar.validate]: check a parse tree
              against a grammar.
        """
        if not self.complete:
            raise RuntimeError("Derivation is not yet complete.")
        root = ParseTreeNode(self._root.symbol, None)
        open_ = [(self._root, root)]
        while open_:
            node, copied = open_.pop()
            copied.rule_applied = node.rule_applied
            copied.children = [ParseTreeNode(child.symbol, None) for child in node.children]
            open_.extend(zip(node.children, copied.children))
        return ParseTree(root)

    def _fill(self, partial: PartialExpression, rule: Rule) -> PartialExpression:
        """Return the expression after ``rule`` is applied at the current slot."""
        hole = 0
        for token in self._grammar._piece(rule):
            if token == HOLE:
                hole += 1
            else:
                partial = partial.fill(token, hole)
        return partial

    def _fits(self, partial: PartialExpression, rule: Rule) -> bool:
        """Return whether the expression constraints allow ``rule`` at the current slot."""
        if self._grammar._piece(rule) == [HOLE]:  # does not change the expression
            return True
        partial = self._fill(partial, rule)
        constraints = self._grammar._expression_constraints
        try:
            if partial.num_holes > 0:
                return all(c.partial_check(partial).passed for c in constraints)
            # The finished tokens decide: without brackets they can mean another tree than the derivation's.
            tokens = ParseTree(self._root).to_token_list()
            slot = tokens.index(rule.lhs)
            expr = Expression([*tokens[:slot], *rule.rhs, *tokens[slot + 1 :]], partial.symbol_library)
            return all(c.pre_check(expr).passed for c in constraints)
        except RecursionError:  # nested too deeply to check
            return False

    def _rule_count(self, rule: Rule) -> int:
        return self._rule_counts[_rule_key(rule)]

    def _aggregate(self, rule: Rule, combine: Callable, hole_value: Any) -> Any:
        """Return the result of ``combine`` for the root after ``rule`` is applied at the current slot."""
        value = combine(rule, (hole_value,) * sum(sym in self._nonterminals for sym in rule.rhs))
        frame = self._frames[-1]
        while frame.parent is not None:
            children = frame.parent.children  # those before the frame are finished, those after it open
            index = len(frame.siblings)
            before = tuple(child.result(combine) for child in children[:index])
            after = (hole_value,) * (len(children) - index - 1)
            value = combine(frame.parent.node.rule_applied, (*before, value, *after))
            frame = frame.parent
        return value

    def _slot_for(self, frame: _Frame, local: Any) -> ExpansionContext:
        parent = frame.ancestors[-1] if frame.ancestors else None
        return ExpansionContext(
            nonterminal=frame.node.symbol,
            local=local,
            steps=len(self._history),
            parent_rule=parent.rule if parent else None,
            child_index=parent.child_index if parent else None,
            ancestors=frame.ancestors,
            partial_tree=self._root,
            siblings=frame.siblings,
            nonterminals=self._nonterminals,
            frontier_size=len(self._frames),
            _derivation=self,
        )
