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
[SRToolkit.utils.grammar.constraints][] for writing constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .constraints import AncestorInfo, ExpansionContext
from .grammar import Grammar, ParseTree, ParseTreeNode, Rule


class DerivationError(RuntimeError):
    """Raised when random sampling cannot finish a derivation: a dead end or the step limit.

    [Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one] retries after this
    error; any other exception propagates.
    """


@dataclass
class _Frame:
    """State of one open (unexpanded) non-terminal in the derivation."""

    node: ParseTreeNode
    ancestors: tuple[AncestorInfo, ...]
    siblings: tuple[ParseTreeNode, ...] = ()
    locals: dict[int, Any] = field(default_factory=dict)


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
        self._steps: int = 0
        self._root: ParseTreeNode = ParseTreeNode(start, None)

        initial_frame = _Frame(node=self._root, ancestors=())
        self._globals: dict[int, Any] = {}
        for c in grammar._constraints:
            cid = id(c)
            initial_frame.locals[cid] = c.initial_local(start)
            self._globals[cid] = c.initial_global()
        # _frames[-1] is the current leftmost open slot.
        self._frames: list[_Frame] = [initial_frame]

    @property
    def complete(self) -> bool:
        """``True`` when no unexpanded non-terminal is left."""
        return len(self._frames) == 0

    def options(self) -> list[Rule]:
        """Return the rules allowed at the leftmost unexpanded non-terminal.

        Returns:
            The rules for that non-terminal that every constraint of the grammar allows, in the
            order they were added (as
            [rules_for][SRToolkit.utils.grammar.grammar.Grammar.rules_for] gives them), including
            rules with weight 0 (only
            [sample][SRToolkit.utils.grammar.derivation.Derivation.sample] skips those). Empty if
            the constraints allow none (a dead end).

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
        updates: list[tuple[int, list[Any], Any]] = []
        for c in self._grammar._constraints:
            cid = id(c)
            child_locals, new_global = c.update(self._slot_for(top, top.locals[cid]), rule, self._globals[cid])
            if len(child_locals) != n_nt_children:
                raise RuntimeError(
                    f"{type(c).__name__}.update() returned {len(child_locals)} child locals "
                    f"but rule '{rule.lhs} -> {rule.rhs}' has {n_nt_children} non-terminal children."
                )
            updates.append((cid, list(child_locals), new_global))

        child_frames: list[_Frame] = []
        for sym in rule.rhs:
            child_node = ParseTreeNode(sym, None)
            top.node.children.append(child_node)
            if sym in self._nonterminals:
                info = AncestorInfo(nt, rule, len(child_frames))
                child_frames.append(
                    _Frame(
                        node=child_node,
                        ancestors=top.ancestors + (info,),
                        siblings=tuple(f.node for f in child_frames),
                    )
                )
        top.node.rule_applied = rule

        for cid, child_locals, new_global in updates:
            for cf, local in zip(child_frames, child_locals):
                cf.locals[cid] = local
            self._globals[cid] = new_global

        # The leftmost child ends up last, on top of the stack.
        self._frames.pop()
        self._frames.extend(reversed(child_frames))
        self._steps += 1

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

        weights = np.array([float(r.weight) for r in candidates])
        src = np.random if rng is None else rng
        self.apply(candidates[src.choice(len(candidates), p=weights / weights.sum())])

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
        return self.to_parse_tree().to_token_list()

    def to_parse_tree(self) -> ParseTree:
        """Return the parse tree of the completed derivation, rooted at the start symbol.

        Raises:
            RuntimeError: If the derivation is not complete.

        See Also:
            - [Grammar.validate][SRToolkit.utils.grammar.grammar.Grammar.validate]: check a parse tree
              against a grammar.
        """
        if not self.complete:
            raise RuntimeError("Derivation is not yet complete.")
        return ParseTree(self._root)

    def _slot_for(self, frame: _Frame, local: Any) -> ExpansionContext:
        parent = frame.ancestors[-1] if frame.ancestors else None
        return ExpansionContext(
            nonterminal=frame.node.symbol,
            local=local,
            steps=self._steps,
            parent_rule=parent.rule if parent else None,
            child_index=parent.child_index if parent else None,
            ancestors=frame.ancestors,
            partial_tree=self._root,
            siblings=frame.siblings,
            nonterminals=self._nonterminals,
            frontier_size=len(self._frames),
        )
