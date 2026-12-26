"""Context-free and probabilistic context-free grammar (CFG/PCFG) representation.

Provides [Rule][SRToolkit.utils.grammar.Rule], [ParseTreeNode][SRToolkit.utils.grammar.ParseTreeNode],
[ParseTree][SRToolkit.utils.grammar.ParseTree], and [Grammar][SRToolkit.utils.grammar.Grammar].
For stateful expression generation see [Derivation][SRToolkit.utils.grammar.derivation.Derivation].

## CFG and PCFG

A grammar is a list of rules ``lhs -> rhs``. A symbol is a non-terminal if and only if it is the
``lhs`` of some rule; every other symbol is a terminal (an expression token). Each rule has an
unnormalised weight. When all weights are ``1.0`` the grammar is a CFG and sampling is uniform among
the rules of a non-terminal; otherwise it is a PCFG and rules are sampled in proportion to their
weights, normalised per non-terminal.

## Randomness

Sampling ([generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one],
[Derivation.generate][SRToolkit.utils.grammar.derivation.Derivation.generate]) draws from the
``numpy.random.Generator`` passed as ``rng``. Without one it uses NumPy's global random state; seed
it with ``np.random.seed`` for reproducible samples.

## Grammar notation

[from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string] and
[to_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.to_grammar_string] use NLTK production notation,
one non-terminal per line:

    # start: E
    E -> E '+' F [0.4] | F [0.6]
    F -> 'x'

Alternatives are separated by ``|`` and their symbols by spaces. Single quotes only delimit a token
and are stripped: whether a symbol is a terminal is decided by the rule above, not by the quotes.
An optional ``[w]`` at the end of an alternative is its weight (default ``1.0``). The optional
``# start:`` comment names the start symbol; other ``#`` lines are ignored. Rule names and
constraints are not part of the notation.

## Grammars from a symbol library

[from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library] builds one non-terminal
per operator precedence level: ``E`` (additive), ``F`` (multiplicative), ``B`` (power) and
``L_p`` for a custom precedence ``p``; only levels with operators are created. The lowest level is
the start symbol. The chain ends in ``T`` (a term), which expands to ``V`` (variables), ``K``
(constants) or ``R`` (prefix functions, postfix functions and brackets around the start symbol).
Weights are heuristics: recursion about 30 % at ``E``, 40 % at ``F`` and custom levels, 5 % at
``B``, and the free constant four times as likely as each named constant (``pi`` and ``1``
included). The grammar is unambiguous with respect to
[tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree]: every operator level recurses on
the left, matching the parser's left grouping (``a ^ b ^ c`` is ``(a ^ b) ^ c``), and postfix
functions bracket their argument (``( E ) ^2``).

Every rule is named, so constraints can be scoped to rules by name (``rule_names``). With ``N``
the level's non-terminal and ``M`` the next one up (``T`` after the highest level):

- ``N_add_{op}``, ``N_mul_{op}``, ``N_pow_{op}``: a binary operator at the additive,
  multiplicative or power level (``E_add_+``, ``F_mul_*``, ``B_pow_^``); custom levels use
  ``op`` (``L_5_op_%``).
- ``N_to_M``: a level passing on to the next one (``E_to_F``, ``B_to_T``), and ``T`` choosing
  a branch (``T_to_R``, ``T_to_K``, ``T_to_V``).
- ``R_fn_{f}``, ``R_postfix_{f}``, ``R_paren``: a prefix function, a postfix function, brackets.
- ``K_{c}``: a free or named constant (``K_C``, ``K_pi``); ``V_{x}``: a variable (``V_X_0``).

If a non-terminal name is also a token of the library, ``_`` is appended to it (``E_``) and the
rule names follow.

## Free constants

A terminal ``C`` is a new free constant at every occurrence. To generate shared constants, use
labelled constants (``C_0``, ``C_1``, ...) as terminals: every occurrence of one label in an
expression is one parameter (see [free_constants][SRToolkit.utils.free_constants]).
[from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library] uses only ``C``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ...bundle._relocate import _auto_bind
from ..expression_constraints import ExpressionConstraint, _set_up_copy
from ..expression_tree import ExpressionParseError
from ..partial_expression import HOLE, PartialExpression
from ..symbol_library import SymbolLibrary
from ..types import CONST, FN, FN_POSTFIX, FN_PREFIX, LIT, OP, OP_ADDITIVE, OP_MULTIPLICATIVE, OP_POWER, VAR

if TYPE_CHECKING:
    import numpy as np

    from .constraints import GrammarConstraint
    from .derivation import Derivation


# Hybrid naming scheme: standard precedences get short readable names; custom
# precedences fall back to L_{prec}.  Rule-infix labels keep names like
# E_add_+, F_mul_*, B_pow_^ for the standard levels.
_STANDARD_LEVEL_NAMES: dict[int, str] = {
    OP_ADDITIVE: "E",
    OP_MULTIPLICATIVE: "F",
    OP_POWER: "B",
}
_LEVEL_RULE_INFIXES: dict[int, str] = {
    OP_ADDITIVE: "add",
    OP_MULTIPLICATIVE: "mul",
    OP_POWER: "pow",
}
_LEVEL_REC_WEIGHTS: dict[int, float] = {
    OP_ADDITIVE: 0.3,
    OP_MULTIPLICATIVE: 0.4,
    OP_POWER: 0.05,
}


def _level_name(prec: int) -> str:
    return _STANDARD_LEVEL_NAMES.get(prec, f"L_{prec}")


@dataclass
class Rule:
    """A production rule ``lhs -> rhs`` with a sampling weight.

    Attributes:
        lhs: The non-terminal being expanded, e.g. ``"E"``.
        rhs: The symbols it expands to, in order: terminal tokens (``"+"``, ``"sin"``) or
            non-terminals. A symbol is a non-terminal if it is the ``lhs`` of some rule in the
            grammar (see the [module docs][SRToolkit.utils.grammar.grammar]).
        weight: Unnormalised sampling weight, normalised per non-terminal when sampling.
        name: Optional identifier, used by constraints to identify rules.

    Raises:
        ValueError: If ``rhs`` is empty or ``weight`` is negative.

    Examples:
        >>> Rule("E", ["E", "+", "F"], weight=0.4, name="E_add_+")
        Rule(lhs='E', rhs=['E', '+', 'F'], weight=0.4, name='E_add_+')
    """

    lhs: str
    rhs: list[str]
    weight: float = 1.0
    name: str | None = None

    def __post_init__(self) -> None:
        """Reject an empty ``rhs`` and a negative ``weight``."""
        if not self.rhs:
            raise ValueError(f"Rule for {self.lhs!r} has an empty rhs.")
        if self.weight < 0:
            raise ValueError(f"Rule {self.lhs} -> {' '.join(self.rhs)} has a negative weight {self.weight}.")

    def to_dict(self) -> dict:
        """Serialize this rule to a JSON-safe dictionary.

        Returns:
            A dictionary with ``lhs``, ``rhs``, ``weight`` and ``name``.
        """
        return {"lhs": self.lhs, "rhs": self.rhs, "weight": self.weight, "name": self.name}

    @classmethod
    def from_dict(cls, d: dict) -> Rule:
        """Reconstruct a rule from the output of [to_dict][SRToolkit.utils.grammar.grammar.Rule.to_dict].

        Args:
            d: The serialized rule.

        Returns:
            The reconstructed rule.
        """
        return cls(lhs=d["lhs"], rhs=d["rhs"], weight=d.get("weight", 1.0), name=d.get("name"))

    @classmethod
    def from_line(cls, line: str) -> list[Rule]:
        """Parse one production line in NLTK notation into rules.

        The notation is described in the [module docs][SRToolkit.utils.grammar.grammar]. Quotes
        are stripped; names are ``None``.

        Args:
            line: One production line, e.g. ``"E -> E '+' F [0.4] | F [0.6]"``.

        Returns:
            One [Rule][SRToolkit.utils.grammar.Rule] per alternative, in order.

        Raises:
            ValueError: If the line is not a valid production, e.g. it has no ``->``, an
                alternative is empty, or a weight is not a number.

        See Also:
            - [Grammar.from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string]:
              parse a whole grammar.

        Examples:
            >>> Rule.from_line("E -> E '+' F [0.4] | F [0.6]")
            [Rule(lhs='E', rhs=['E', '+', 'F'], weight=0.4, name=None), Rule(lhs='E', rhs=['F'], weight=0.6, name=None)]
        """
        line = line.strip()
        if "->" not in line:
            raise ValueError(f"Expected '->' in grammar line: {line!r}")
        lhs, rhs_part = line.split("->", 1)
        lhs = lhs.strip()
        if not lhs:
            raise ValueError(f"Empty left-hand side in grammar line: {line!r}")
        rules = []
        # Split on "|" outside quotes: one followed by an even number of quotes.
        for alt in re.split(r"\|(?=(?:[^']*'[^']*')*[^']*$)", rhs_part):
            alt = alt.strip()
            weight = 1.0
            m = re.search(r"\[([^\]]+)\]\s*$", alt)
            if m:
                try:
                    weight = float(m.group(1))
                except ValueError:
                    raise ValueError(f"Invalid weight {m.group(1)!r} in grammar line: {line!r}")
                alt = alt[: m.start()].strip()
            tokens = [t[1:-1] if t.startswith("'") and t.endswith("'") else t for t in re.findall(r"'[^']*'|\S+", alt)]
            if not tokens:
                raise ValueError(f"Empty alternative in grammar line: {line!r}")
            rules.append(cls(lhs, tokens, weight=weight))
        return rules


def _rule_key(rule: Rule) -> tuple:
    """Return a hashable key that is the same for equal rules."""
    return rule.lhs, tuple(rule.rhs), rule.weight, rule.name


@dataclass
class ParseTreeNode:
    """A node in a derivation parse tree.

    Terminal leaves have ``rule_applied=None`` and ``children=[]``.
    Internal nodes store the rule that expanded the non-terminal at this position.

    Attributes:
        symbol: The grammar symbol at this node (terminal or non-terminal name).
        rule_applied: The [Rule][SRToolkit.utils.grammar.Rule] used to expand this node.
            ``None`` for terminal leaves.
        children: Ordered child nodes corresponding to the symbols in
            ``rule_applied.rhs``.
    """

    symbol: str
    rule_applied: Rule | None
    children: list[ParseTreeNode] = field(default_factory=list)


class ParseTree:
    """Full derivation history of an expression under a grammar.

    Unlike [Node][SRToolkit.utils.expression_tree.Node], which holds only the expression's
    tokens, a parse tree keeps every non-terminal and every rule applied. It is usually obtained
    from [Derivation.to_parse_tree][SRToolkit.utils.grammar.derivation.Derivation.to_parse_tree]
    rather than built by hand.

    Attributes:
        root: The root node of the parse tree.

    See Also:
        - [Derivation.to_parse_tree][SRToolkit.utils.grammar.derivation.Derivation.to_parse_tree]:
          where parse trees come from.

    Examples:
        >>> r = Rule("E", ["x"])
        >>> pt = ParseTree(ParseTreeNode("E", r, [ParseTreeNode("x", None)]))
        >>> pt.to_token_list()
        ['x']
        >>> pt.productions_used()
        [Rule(lhs='E', rhs=['x'], weight=1.0, name=None)]
    """

    def __init__(self, root: ParseTreeNode) -> None:
        self.root = root

    def to_token_list(self) -> list[str]:
        """Return the expression's tokens (the leaves) in left-to-right order.

        Returns:
            The token list.
        """
        tokens: list[str] = []
        self._collect_tokens(self.root, tokens)
        return tokens

    def _collect_tokens(self, node: ParseTreeNode, tokens: list[str]) -> None:
        if not node.children:
            tokens.append(node.symbol)
        else:
            for child in node.children:
                self._collect_tokens(child, tokens)

    def productions_used(self) -> list[Rule]:
        """Return the rules applied in the derivation, in pre-order (leftmost derivation order).

        Returns:
            The list of [Rule][SRToolkit.utils.grammar.Rule] objects.
        """
        rules: list[Rule] = []
        self._collect_rules(self.root, rules)
        return rules

    def _collect_rules(self, node: ParseTreeNode, rules: list[Rule]) -> None:
        if node.rule_applied is not None:
            rules.append(node.rule_applied)
        for child in node.children:
            self._collect_rules(child, rules)


class Grammar:
    """A context-free grammar (CFG) or probabilistic context-free grammar (PCFG) over expression tokens.

    The non-terminals are the ``lhs`` symbols of the rules; the grammar is a PCFG when any weight
    differs from ``1.0`` (see the [module docs][SRToolkit.utils.grammar.grammar]). Constraints
    added with [add_constraint][SRToolkit.utils.grammar.grammar.Grammar.add_constraint] restrict which
    rules a derivation may apply.

    Args:
        rules: Rules to add, as with [add_rule][SRToolkit.utils.grammar.grammar.Grammar.add_rule].
        start: Default start non-terminal for
            [start_derivation][SRToolkit.utils.grammar.grammar.Grammar.start_derivation] and
            [generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one].

    Attributes:
        start: The default start non-terminal, or ``None``.

    Examples:
        >>> g = Grammar([
        ...     Rule("E", ["E", "+", "F"], weight=0.4),
        ...     Rule("E", ["F"], weight=0.6),
        ...     Rule("F", ["x"]),
        ... ], start="E")
        >>> sorted(g.nonterminals)
        ['E', 'F']
        >>> g.is_pcfg()
        True

        Labelled constants (``C_0``) as terminals give shared constants:

        >>> from SRToolkit.utils import Expression
        >>> g = Grammar([Rule("E", ["C_0", "*", "X_0", "+", "C_0"])], start="E")
        >>> Expression(g.generate_one()).parameter_labels
        ('C_0',)
    """

    def __init__(self, rules: list[Rule] | None = None, start: str | None = None) -> None:
        self.start: str | None = start
        self._rules: list[Rule] = []
        self._rules_by_lhs: dict[str, list[Rule]] = {}
        self._constraints: list = []
        self._expression_constraints: list[ExpressionConstraint] = []
        self._pieces: dict[tuple, list[str]] = {}  # of _piece, per rule
        for rule in rules or []:
            self.add_rule(rule)

    @property
    def nonterminals(self) -> set[str]:
        """The non-terminals: every symbol that is the ``lhs`` of some rule."""
        return set(self._rules_by_lhs.keys())

    def add_rule(self, rule: Rule) -> None:
        """Add a production rule to the grammar.

        Args:
            rule: The [Rule][SRToolkit.utils.grammar.Rule] to add.
        """
        self._rules.append(rule)
        self._rules_by_lhs.setdefault(rule.lhs, []).append(rule)
        self._pieces.clear()  # a new non-terminal changes the other rules

    def add_constraint(self, constraint: GrammarConstraint | ExpressionConstraint) -> None:
        """Add a constraint that every derivation step must satisfy.

        A rule is offered at a derivation step only if every constraint accepts it.

        Args:
            constraint: A constraint on the derivation, a
                [GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint], or one on
                the expression, an
                [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint].
                Set the latter up first, with a symbol library that contains the grammar's terminals
                (see [Expression constraints][SRToolkit.utils.grammar.constraints]); the grammar keeps a
                copy of it.

        Raises:
            ValueError: If an expression constraint is not set up, has another symbol library than
                those added before, or does not implement ``pre_check``.

        See Also:
            - [constraints][SRToolkit.utils.grammar.constraints]: the constraints and how to write one.

        Examples:
            >>> from SRToolkit.utils.grammar import MaxDepth
            >>> g = Grammar([Rule("E", ["E", "+", "E"]), Rule("E", ["x"])])
            >>> g.add_constraint(MaxDepth(0))
            >>> [r.rhs for r in g.start_derivation("E").options()]
            [['x']]
        """
        if not isinstance(constraint, ExpressionConstraint):
            self._constraints.append(constraint)
            return
        name = type(constraint).__name__
        if constraint.symbol_library is None:
            raise ValueError(f"{name}: call setup(symbol_library) before adding it to a grammar.")
        if type(constraint).pre_check is ExpressionConstraint.pre_check:
            raise ValueError(f"{name} has no pre_check, so a grammar cannot check finished expressions with it.")
        library = self._symbol_library
        if library is not None and library.to_dict() != constraint.symbol_library.to_dict():
            raise ValueError(f"{name}: its symbol library differs from that of the constraints added before.")
        self._expression_constraints.append(_set_up_copy(constraint, constraint.symbol_library))

    @property
    def _symbol_library(self) -> SymbolLibrary | None:
        """The symbol library of the expression constraints; ``None`` without any."""
        return self._expression_constraints[0].symbol_library if self._expression_constraints else None

    def _piece(self, rule: Rule) -> list[str]:
        """Return the piece of an expression that a rule stands for, in prefix notation.

        Every non-terminal is a hole: ``E -> sin ( E ) + C`` gives ``["+", "sin", "?", "C"]``.

        Raises:
            ValueError: If the rule is not a complete piece of an expression.
        """
        key = _rule_key(rule)
        if key not in self._pieces:
            # A terminal "?" is not an open operand; quoted, it is an unknown token to the parser.
            tokens = [HOLE if s in self._rules_by_lhs else repr(s) if s == HOLE else s for s in rule.rhs]
            try:
                self._pieces[key] = PartialExpression.from_list(tokens, self._symbol_library).to_list("prefix")
            except ExpressionParseError as e:
                raise ValueError(
                    f"Rule {rule.lhs} -> {' '.join(rule.rhs)} does not fit a grammar with expression constraints: every "
                    f"rule must be a complete piece of an expression, with a non-terminal for each open operand. ({e})"
                ) from None
        return self._pieces[key]

    def rules_for(self, nonterminal: str) -> list[Rule]:
        """Return the rules that expand ``nonterminal``.

        Args:
            nonterminal: Non-terminal to look up.

        Returns:
            The matching [Rule][SRToolkit.utils.grammar.Rule] objects in insertion order; empty if
            ``nonterminal`` is not a non-terminal of this grammar.

        Examples:
            >>> g = Grammar([Rule("E", ["F"]), Rule("E", ["x"])])
            >>> [r.rhs for r in g.rules_for("E")]
            [['F'], ['x']]
        """
        return list(self._rules_by_lhs.get(nonterminal, []))

    def unknown_tokens(self, symbol_library: SymbolLibrary) -> set[str]:
        """Return the terminal tokens that expressions over ``symbol_library`` cannot contain.

        A terminal is known if it is a library symbol, a labelled constant, a bracket or a number
        (any token ``float()`` accepts except ``nan``), as in
        [tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree]. Library symbols the
        grammar does not use are fine.

        Args:
            symbol_library: The library the grammar's expressions are parsed with.

        Returns:
            The unknown terminal tokens; empty if the grammar fits the library.

        See Also:
            - [tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree]: the parser whose
              tokens it checks against.

        Examples:
            >>> lib = SymbolLibrary.from_symbol_list(["+"], num_variables=1)
            >>> Grammar(Rule.from_line("E -> E '+' 'X_0' | '2'")).unknown_tokens(lib)
            set()
            >>> Grammar(Rule.from_line("E -> 'pi'")).unknown_tokens(lib)
            {'pi'}
        """
        unknown = set()
        for rule in self._rules:
            for token in rule.rhs:
                if token in self.nonterminals or token in ("(", ")") or symbol_library.get(token) is not None:
                    continue
                try:
                    if not math.isnan(float(token)):
                        continue
                except ValueError:
                    pass
                unknown.add(token)
        return unknown

    def is_pcfg(self) -> bool:
        """Return whether the grammar is a PCFG.

        Returns:
            ``True`` if at least one rule has a weight other than ``1.0``.
        """
        return any(r.weight != 1.0 for r in self._rules)

    def validate(self, parse_tree: ParseTree, require_start: bool = False) -> bool:
        """Check whether a parse tree is a complete derivation under this grammar and its constraints.

        Each node's children must match its rule's ``rhs``, every leaf must be a terminal, and
        replaying the rules in derivation order must be allowed by every constraint. Rules are
        compared by ``lhs``, ``rhs``, ``weight`` and ``name``. The root may be any non-terminal, so
        sub-trees can be checked too. Constraints judge a sub-tree as a whole expression.

        Args:
            parse_tree: The [ParseTree][SRToolkit.utils.grammar.ParseTree] to check.
            require_start: If ``True``, the root must also be ``self.start``.

        Returns:
            ``True`` if the tree could have been derived by this grammar, ``False`` otherwise.

        Raises:
            ValueError: If ``require_start=True`` and ``self.start`` is ``None``, or a rule of the grammar
                does not fit its expression constraints (see
                [start_derivation][SRToolkit.utils.grammar.grammar.Grammar.start_derivation]).

        See Also:
            - [Derivation.to_parse_tree][SRToolkit.utils.grammar.derivation.Derivation.to_parse_tree]:
              where parse trees come from.

        Examples:
            >>> r = Rule("E", ["x"])
            >>> g = Grammar([r], start="E")
            >>> g.validate(ParseTree(ParseTreeNode("E", r, [ParseTreeNode("x", None)])))
            True
        """
        if require_start:
            if self.start is None:
                raise ValueError("require_start=True but this grammar has no start symbol.")
            if parse_tree.root.symbol != self.start:
                return False
        root = parse_tree.root
        if root.symbol not in self.nonterminals:
            return False
        d = self.start_derivation(root.symbol)
        stack = [root]
        while stack:
            node = stack.pop()
            # Only non-terminal nodes are pushed, so a node without a rule is unexpanded.
            if node.rule_applied is None:
                return False
            if node.rule_applied not in d.options():
                return False
            if len(node.children) != len(node.rule_applied.rhs):
                return False
            for child, expected in zip(node.children, node.rule_applied.rhs):
                if child.symbol != expected:
                    return False
            d.apply(node.rule_applied)
            for child in reversed(node.children):
                if child.symbol in self.nonterminals:
                    stack.append(child)
        return d.complete

    def start_derivation(self, start: str | None = None) -> Derivation:
        """Begin a new derivation from a start non-terminal.

        Args:
            start: Start non-terminal; ``None`` uses ``self.start``.

        Returns:
            A [Derivation][SRToolkit.utils.grammar.derivation.Derivation] before its first step.

        Raises:
            ValueError: If no start symbol is given or set, or it is not a non-terminal of this
                grammar. With expression constraints, also if a rule is not a complete piece of an
                expression or has a terminal that is not in the symbol library (see
                [Expression constraints][SRToolkit.utils.grammar.constraints]).

        See Also:
            - [generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one]: sample a whole
              expression in one call.

        Examples:
            >>> g = Grammar([Rule("E", ["x"])], start="E")
            >>> d = g.start_derivation()
            >>> d.complete
            False
        """
        from .derivation import Derivation

        s = self.start if start is None else start

        if s is None:
            raise ValueError(
                "No start symbol. Either add it through the constructor or as parameter "
                "in the Grammar.start_derivation method."
            )
        if s not in self.nonterminals:
            raise ValueError(f"Start symbol '{s}' is not a non-terminal in this grammar.")
        if self._expression_constraints:
            for rule in self._rules:
                self._piece(rule)

        return Derivation(self, s)

    def generate_one(
        self,
        start: str | None = None,
        max_steps: int = 1000,
        max_retries: int = 10,
        rng: np.random.Generator | None = None,
    ) -> list[str] | None:
        """Sample one expression from the grammar.

        An attempt fails when it needs more than ``max_steps`` rule applications or reaches a
        point where the constraints allow no rule (a
        [DerivationError][SRToolkit.utils.grammar.derivation.DerivationError]); it is then restarted
        from scratch. Any other exception, e.g. one raised by a constraint, propagates.

        Args:
            start: Start non-terminal; ``None`` uses ``self.start``.
            max_steps: Maximum rule applications per attempt; negative means unlimited.
            max_retries: Maximum number of attempts; values below ``1`` act as ``1``.
            rng: Generator to draw from. If ``None``, NumPy's global random state is used.

        Returns:
            The expression's tokens in left-to-right order, or ``None`` if every attempt failed
            (relax the constraints or raise ``max_steps`` / ``max_retries``).

        Raises:
            ValueError: As for ``start_derivation``.

        See Also:
            - [start_derivation][SRToolkit.utils.grammar.grammar.Grammar.start_derivation]: step-by-step
              derivation.
            - [Derivation.generate][SRToolkit.utils.grammar.derivation.Derivation.generate]:
              generate from an existing derivation.

        Examples:
            >>> import numpy as np
            >>> np.random.seed(0)
            >>> g = Grammar([Rule("E", ["E", "+", "x"], weight=0.3), Rule("E", ["x"], weight=0.7)], start="E")
            >>> g.generate_one()
            ['x']
        """
        from .derivation import DerivationError

        for _ in range(max(1, max_retries)):
            try:
                return self.start_derivation(start).generate(max_steps=max_steps, rng=rng)
            except DerivationError:
                continue
        return None

    def to_dict(self) -> dict:
        """Serialise this grammar, including its constraints, to a JSON-safe dictionary.

        Each constraint is stored with its fully-qualified class path, so a user-defined constraint
        class must be importable at module level and implement ``to_dict`` and ``from_dict`` to
        survive the round trip.

        Returns:
            Dictionary with keys ``start``, ``rules`` and ``constraints``, and ``symbol_library`` if
            there are expression constraints.
        """
        d: dict = {
            "start": self.start,
            "rules": [r.to_dict() for r in self._rules],
            "constraints": [c.to_dict() for c in [*self._constraints, *self._expression_constraints]],
        }
        if self._symbol_library is not None:
            d["symbol_library"] = self._symbol_library.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Grammar:
        """Reconstruct a grammar from the output of [to_dict][SRToolkit.utils.grammar.grammar.Grammar.to_dict].

        Configs from a bundle resolve their constraint classes to the bundled ones.

        Args:
            d: A dictionary returned by ``to_dict``.

        Returns:
            A new [Grammar][SRToolkit.utils.grammar.Grammar] with its rules and constraints; expression
            constraints are set up.

        Raises:
            ImportError: If the class of a constraint cannot be imported.
            ValueError: If it uses a constraint that was removed after version 2.0; the message names
                its replacement.
        """
        from .constraints import _constraint_from_dict

        d = _auto_bind(d)
        rules = [Rule.from_dict(r) for r in d.get("rules", [])]
        g = cls(rules, start=d.get("start"))
        for cd in d.get("constraints", []):
            constraint = _constraint_from_dict(cd)
            if isinstance(constraint, ExpressionConstraint):
                constraint.setup(SymbolLibrary.from_dict(d["symbol_library"]))
            g.add_constraint(constraint)
        return g

    @classmethod
    def from_symbol_library(
        cls,
        symbol_library: SymbolLibrary | None = None,
    ) -> Grammar:
        """Build the default expression PCFG for a symbol library.

        The grammar has one non-terminal per operator precedence level, then terms built from
        functions, brackets, constants and variables, with heuristic weights (see the
        [module docs][SRToolkit.utils.grammar.grammar] for both). Its start symbol is
        the lowest level (``E`` for standard libraries), and every expression it generates
        parses back unambiguously with [tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree].

        Args:
            symbol_library: The tokens to build from; ``None`` uses the active library
                ([SymbolLibrary.get_active][SRToolkit.utils.symbol_library.SymbolLibrary.get_active]).

        Returns:
            The grammar.

        Raises:
            ValueError: If the library has no variables or constants, so no expression can end.
            RuntimeError: If ``symbol_library`` is ``None`` and no library is active.

        See Also:
            - [from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string]: a
              hand-written grammar.

        Examples:
            >>> sl = SymbolLibrary.from_symbol_list(["+", "*", "sin"], num_variables=2)
            >>> g = Grammar.from_symbol_library(sl)
            >>> g.start, sorted(g.nonterminals)
            ('E', ['E', 'F', 'K', 'R', 'T', 'V'])
        """
        if symbol_library is None:
            symbol_library = SymbolLibrary.get_active()

        symbols = list(symbol_library.symbols.values())

        # Group operators by precedence level
        op_groups: dict[int, list[str]] = {}
        for s in symbols:
            if s.type == OP:
                op_groups.setdefault(s.precedence, []).append(s.token)
        sorted_precs = sorted(op_groups)

        R_fns = [s.token for s in symbols if s.type == FN and s.precedence == FN_PREFIX]
        P_fns = [s.token for s in symbols if s.type == FN and s.precedence == FN_POSTFIX]
        variables = [s.token for s in symbols if s.type == VAR]
        consts = [s.token for s in symbols if s.type == CONST]  # at most one
        lits = [s.token for s in symbols if s.type == LIT]

        if not variables and not consts and not lits:
            raise ValueError(
                "Symbol library has no variables, free constants, or named constants; "
                "the grammar cannot generate any terminal expression."
            )

        # Collect terminal names so NT names can be made unique against them.
        all_terminals: set[str] = {sym for ops_list in op_groups.values() for sym in ops_list}
        all_terminals.update(R_fns + P_fns + variables + consts + lits)

        def _unique_nt(base: str, taken: set[str]) -> str:
            name = base
            while name in taken:
                name += "_"
            return name

        level_nts: dict[int, str] = {}
        for prec in sorted_precs:
            level_nts[prec] = _unique_nt(_level_name(prec), all_terminals)

        t_nt = _unique_nt("T", all_terminals)
        k_nt = _unique_nt("K", all_terminals)
        r_nt = _unique_nt("R", all_terminals)
        v_nt = _unique_nt("V", all_terminals)

        # top_nt is the topmost level of the hierarchy; functions recurse back here.
        top_nt = level_nts[sorted_precs[0]] if sorted_precs else t_nt

        g = cls(start=top_nt)

        # Build operator-precedence chain.  Level i expands to itself OP level i+1;
        # the highest level chains to T.
        for i, prec in enumerate(sorted_precs):
            nt = level_nts[prec]
            next_nt = level_nts[sorted_precs[i + 1]] if i + 1 < len(sorted_precs) else t_nt
            ops = op_groups[prec]
            weight = _LEVEL_REC_WEIGHTS.get(prec, 0.4)
            infix = _LEVEL_RULE_INFIXES.get(prec, "op")

            for sym in ops:
                # Every level recurses on the left, as tokens_to_tree groups every operator to the
                # left (a^b^c is (a^b)^c), so the emitted tokens parse to the derived tree.
                g.add_rule(Rule(nt, [nt, sym, next_nt], weight=weight / len(ops), name=f"{nt}_{infix}_{sym}"))
            g.add_rule(Rule(nt, [next_nt], weight=1.0 - weight, name=f"{nt}_to_{next_nt}"))

        # T level — leaf dispatcher; K and V branches added only when their symbols exist.
        if variables and (consts or lits):
            g.add_rule(Rule(t_nt, [r_nt], weight=0.2, name=f"{t_nt}_to_{r_nt}"))
            g.add_rule(Rule(t_nt, [k_nt], weight=0.2, name=f"{t_nt}_to_{k_nt}"))
            g.add_rule(Rule(t_nt, [v_nt], weight=0.6, name=f"{t_nt}_to_{v_nt}"))
        elif consts or lits:
            g.add_rule(Rule(t_nt, [r_nt], weight=0.3, name=f"{t_nt}_to_{r_nt}"))
            g.add_rule(Rule(t_nt, [k_nt], weight=0.7, name=f"{t_nt}_to_{k_nt}"))
        else:
            g.add_rule(Rule(t_nt, [r_nt], weight=0.3, name=f"{t_nt}_to_{r_nt}"))
            g.add_rule(Rule(t_nt, [v_nt], weight=0.7, name=f"{t_nt}_to_{v_nt}"))

        # K level — free constants and named constants
        if lits and consts:
            # Each named constant has a quarter of the free constant's weight, however many there are.
            for sym in lits:
                g.add_rule(Rule(k_nt, [sym], weight=1.0 / (len(lits) + 4), name=f"{k_nt}_{sym}"))
            for sym in consts:
                g.add_rule(Rule(k_nt, [sym], weight=4.0 / (len(lits) + 4), name=f"{k_nt}_{sym}"))
        elif lits:
            for sym in lits:
                g.add_rule(Rule(k_nt, [sym], weight=1.0 / len(lits), name=f"{k_nt}_{sym}"))
        elif consts:
            for sym in consts:
                g.add_rule(Rule(k_nt, [sym], weight=1.0 / len(consts), name=f"{k_nt}_{sym}"))

        # R level — prefix functions, postfix functions (( top_nt ) sym, bracketed so that the emitted
        # tokens parse to the derived tree), and parens.
        # Postfix rules live here directly (no separate P non-terminal).
        if R_fns:
            for sym in R_fns:
                g.add_rule(Rule(r_nt, [sym, "(", top_nt, ")"], weight=0.4 / len(R_fns), name=f"{r_nt}_fn_{sym}"))
            if P_fns:
                for sym in P_fns:
                    g.add_rule(
                        Rule(r_nt, ["(", top_nt, ")", sym], weight=0.05 / len(P_fns), name=f"{r_nt}_postfix_{sym}")
                    )
                g.add_rule(Rule(r_nt, ["(", top_nt, ")"], weight=0.55, name=f"{r_nt}_paren"))
            else:
                g.add_rule(Rule(r_nt, ["(", top_nt, ")"], weight=0.6, name=f"{r_nt}_paren"))
        else:
            if P_fns:
                for sym in P_fns:
                    g.add_rule(
                        Rule(r_nt, ["(", top_nt, ")", sym], weight=0.05 / len(P_fns), name=f"{r_nt}_postfix_{sym}")
                    )
                g.add_rule(Rule(r_nt, ["(", top_nt, ")"], weight=0.95, name=f"{r_nt}_paren"))
            else:
                g.add_rule(Rule(r_nt, ["(", top_nt, ")"], weight=1.0, name=f"{r_nt}_paren"))

        # V level — variables
        if variables:
            for sym in variables:
                g.add_rule(Rule(v_nt, [sym], weight=1.0 / len(variables), name=f"{v_nt}_{sym}"))

        return g

    @classmethod
    def from_grammar_string(cls, text: str, start: str | None = None) -> Grammar:
        """Read a grammar written in NLTK production notation.

        The notation is described in the [module docs][SRToolkit.utils.grammar.grammar]. Quotes
        are stripped, so a symbol is a non-terminal exactly when it has its own line. Rule names
        are ``None``.

        Args:
            text: The grammar, one non-terminal per line, optionally with a ``# start: <symbol>``
                line.
            start: Start non-terminal; overrides a ``# start:`` line. Needed if ``text`` has none.

        Returns:
            A new [Grammar][SRToolkit.utils.grammar.Grammar] with the parsed rules.

        Raises:
            ValueError: If a line is not a valid production (e.g. no ``->``, an empty
                alternative or a non-numeric weight), ``text`` has no rules, or no start symbol
                is given.

        See Also:
            - [to_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.to_grammar_string]: write a
              grammar in this notation.

        Examples:
            >>> text = '''
            ... # start: E
            ... E -> E '+' F [0.4] | F [0.6]
            ... F -> 'x'
            ... '''
            >>> g = Grammar.from_grammar_string(text)
            >>> g.start, sorted(g.nonterminals)
            ('E', ['E', 'F'])
        """
        resolved_start = start
        rules: list[Rule] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                header = re.match(r"#\s*start:(.*)", line)
                if resolved_start is None and header:
                    resolved_start = header.group(1).strip()
                continue
            rules.extend(Rule.from_line(line))
        if not rules:
            raise ValueError("No rules parsed from grammar string.")
        if resolved_start is None:
            raise ValueError(
                "No start symbol found. Either pass start=<nonterminal> or include a '# start: <symbol>' line."
            )
        return cls(rules, start=resolved_start)

    def to_grammar_string(self) -> str:
        """Write this grammar in NLTK production notation.

        Terminals are quoted, and a ``# start:`` line is written whenever ``self.start`` is set.
        When [is_pcfg][SRToolkit.utils.grammar.grammar.Grammar.is_pcfg] is ``True``, each alternative
        carries its probability (weight normalised per non-terminal). Rule names and constraints
        are not written.

        Returns:
            The grammar text, one non-terminal per line.

        Raises:
            ValueError: If a terminal contains a single quote, or the grammar is a PCFG and all
                weights of one non-terminal are zero (the message names it).

        See Also:
            - [from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string]: read it
              back.

        Examples:
            >>> g = Grammar([
            ...     Rule("E", ["E", "+", "F"], weight=1.0),
            ...     Rule("E", ["F"], weight=3.0),
            ...     Rule("F", ["x"]),
            ... ], start="E")
            >>> print(g.to_grammar_string())
            # start: E
            E -> E '+' F [0.25] | F [0.75]
            F -> 'x' [1.0]
        """
        nts = self.nonterminals
        pcfg = self.is_pcfg()
        lines: list[str] = []
        if self.start is not None:
            lines.append(f"# start: {self.start}")
        for lhs, rules in self._rules_by_lhs.items():
            parts: list[str] = []
            if pcfg:
                total = sum(r.weight for r in rules)
                if total == 0:
                    raise ValueError(f"All weights of non-terminal {lhs!r} are zero.")
            for rule in rules:
                for sym in rule.rhs:
                    if sym not in nts and "'" in sym:
                        raise ValueError(f"Terminal {sym!r} contains a single quote, which the notation cannot write.")
                rhs_tokens = [sym if sym in nts else f"'{sym}'" for sym in rule.rhs]
                alt = " ".join(rhs_tokens)
                if pcfg:
                    alt += f" [{rule.weight / total}]"
                parts.append(alt)
            lines.append(f"{lhs} -> {' | '.join(parts)}")
        return "\n".join(lines)
