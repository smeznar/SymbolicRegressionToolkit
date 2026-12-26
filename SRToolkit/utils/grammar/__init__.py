"""Grammars that generate expressions: build them, sample from them, restrict them.

A grammar describes which token sequences are valid expressions and, with rule weights, how likely
each one is. In SRToolkit, grammar-based approaches such as
[ProGED][SRToolkit.approaches.ProGED.ProGED] sample candidate expressions from a grammar, and a
dataset can carry a reference grammar in its
[BackgroundKnowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge].

| To ... | use |
|---|---|
| build a grammar from a symbol library | [Grammar.from_symbol_library][SRToolkit.utils.grammar.grammar.Grammar.from_symbol_library] |
| write one by hand | [Grammar.from_grammar_string][SRToolkit.utils.grammar.grammar.Grammar.from_grammar_string] or [Rule][SRToolkit.utils.grammar.grammar.Rule]s |
| sample an expression | [Grammar.generate_one][SRToolkit.utils.grammar.grammar.Grammar.generate_one] |
| choose each rule yourself (e.g. a custom search) | [Grammar.start_derivation][SRToolkit.utils.grammar.grammar.Grammar.start_derivation] → [Derivation][SRToolkit.utils.grammar.derivation.Derivation] |
| restrict what is generated (depth, size, units, ...) | a [GrammarConstraint][SRToolkit.utils.grammar.constraints.GrammarConstraint] or an [ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint], added with [Grammar.add_constraint][SRToolkit.utils.grammar.grammar.Grammar.add_constraint] |
| check that a parse tree comes from a grammar | [Grammar.validate][SRToolkit.utils.grammar.grammar.Grammar.validate] |

The submodules: [grammar][SRToolkit.utils.grammar.grammar] (rules, grammars, parse trees and the text
notation), [constraints][SRToolkit.utils.grammar.constraints] (the built-in constraints and how to
write your own) and [derivation][SRToolkit.utils.grammar.derivation] (step-by-step generation).
The [Grammar-Guided Generation guide][grammar-guided-expression-generation] walks through them in more detail.

Examples:
    >>> import numpy as np
    >>> from SRToolkit.utils import MaxConstants, SymbolLibrary
    >>> from SRToolkit.utils.grammar import Grammar
    >>> g = Grammar.from_grammar_string('''# start: E
    ... E -> E '+' F [0.3] | F [0.7]
    ... F -> F '*' V [0.3] | V [0.7]
    ... V -> 'X_0' [0.5] | 'C' [0.5]''')
    >>> at_most_one = MaxConstants(1)
    >>> at_most_one.setup(SymbolLibrary.default_symbols(1))
    >>> g.add_constraint(at_most_one)
    >>> np.random.seed(1)
    >>> [g.generate_one() for _ in range(3)]
    [['X_0'], ['X_0', '*', 'C', '*', 'X_0', '*', 'X_0'], ['X_0', '*', 'C', '+', 'X_0', '*', 'X_0', '*', 'X_0']]
"""

from .constraints import (
    AncestorInfo,
    ExpansionContext,
    GrammarConstraint,
    MaxDepth,
    MaxNodes,
)
from .derivation import Derivation, DerivationError
from .grammar import Grammar, ParseTree, ParseTreeNode, Rule

__all__ = [
    "Grammar",
    "Rule",
    "ParseTree",
    "ParseTreeNode",
    "Derivation",
    "DerivationError",
    "GrammarConstraint",
    "ExpansionContext",
    "AncestorInfo",
    "MaxDepth",
    "MaxNodes",
]
