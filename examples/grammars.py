"""Build grammars, generate expressions from them, constrain them, and use them in a search.

The runnable version of the "Grammar-Guided Expression Generation" guide (docs/guides/grammars.md).
Writes grammar.json to examples/out/.
"""

import json
from pathlib import Path

import numpy as np

from SRToolkit.approaches import ProGED
from SRToolkit.dataset import Nguyen
from SRToolkit.utils import ConsistentUnits, NoNesting, SymbolLibrary, generate_n_expressions
from SRToolkit.utils import units as u
from SRToolkit.utils.grammar import (
    Grammar,
    GrammarConstraint,
    MaxDepth,
    Rule,
)

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)
np.random.seed(0)  # grammars sample with NumPy's global random state

# ------------------------------------------------ Building a grammar ---------------------------------------------
# Each rule expands a non-terminal (lhs) into terminals and non-terminals (rhs). Different weights make a PCFG.
g = Grammar(
    [
        Rule("E", ["E", "+", "F"], weight=0.4, name="E_add"),
        Rule("E", ["F"], weight=0.6, name="E_to_F"),
        Rule("F", ["x"], name="F_x"),
        Rule("F", ["y"], name="F_y"),
    ],
    start="E",
)
print("Non-terminals:", g.nonterminals, "PCFG:", g.is_pcfg())

# ---------------------------------------------- Generating expressions -------------------------------------------
# generate_one samples to completion, restarting after a dead end; None if every attempt fails.
print("Generated:", [g.generate_one() for _ in range(3)])

# A Derivation gives control over every step: options() lists the allowed rules, apply() takes one.
d = g.start_derivation("E")
while not d.complete:
    d.apply(d.options()[-1])  # E -> F, then F -> y
tree = d.to_parse_tree()
print("Manual derivation:", d.to_token_list(), "using", [r.name for r in tree.productions_used()])
print("Valid parse tree:", g.validate(tree, require_start=True))

# --------------------------------------- Grammars from a library or a string ------------------------------------
sl = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "sin", "^2"], num_variables=2)
g_auto = Grammar.from_symbol_library(sl)  # an operator-precedence PCFG with named rules
print("\nFrom a symbol library:", g_auto.generate_one())

g_text = Grammar.from_grammar_string("""
    # start: E
    E -> E '+' F [0.4] | F [0.6]
    F -> 'x' | 'y'
""")
print("From a string:\n" + g_text.to_grammar_string())

# --------------------------------------------------- Constraints ------------------------------------------------
# Constraints filter the rules at every step; a rule is offered only if every constraint allows it.
gc = Grammar(
    [
        Rule("E", ["E", "+", "E"], name="E_add"),
        Rule("E", ["sin", "(", "E", ")"], name="E_sin"),
        Rule("E", ["X_0"], name="E_x"),
    ],
    start="E",
)
gc.add_constraint(MaxDepth(3))  # rules with non-terminals only at the first 3 parse-tree levels
# Constraints on the expression are those of a task; set them up with the symbol library first.
no_nesting = NoNesting("sin")  # never sin(... sin ...)
no_nesting.setup(sl)
gc.add_constraint(no_nesting)
print("\nConstrained:", [gc.generate_one() for _ in range(3)])

# ConsistentUnits generates only expressions in the target's units: here a speed from a length and a time.
g_units = Grammar.from_symbol_library(sl)
consistent = ConsistentUnits({"X_0": u.m, "X_1": u.s}, u.m / u.s)
consistent.setup(sl)
g_units.add_constraint(consistent)
print("A speed from X_0 [m] and X_1 [s]:", g_units.generate_one(max_retries=200))


# A custom constraint overrides allows (and update, for constraints with state).
class NoConstants(GrammarConstraint):
    def allows(self, slot, rule, global_):
        return "C" not in rule.rhs


g_nc = Grammar([Rule("E", ["C"]), Rule("E", ["x"])])
g_nc.add_constraint(NoConstants())
print("Options without constants:", [r.rhs for r in g_nc.start_derivation("E").options()])

# -------------------------------------------------- Serialization -----------------------------------------------
# to_dict keeps the rules, their names and weights, and the constraints (built-in ones, or custom ones defined in an
# importable module).
with open(OUT / "grammar.json", "w") as f:
    json.dump(gc.to_dict(), f, indent=2)
with open(OUT / "grammar.json") as f:
    print("\nReloaded:", Grammar.from_dict(json.load(f)).generate_one())

# --------------------------------------------- Grammars in the rest of SRToolkit --------------------------------
grammar = Grammar.from_grammar_string("""
    # start: E
    E -> E '+' T [0.2] | T [0.8]
    T -> T '*' F [0.2] | F [0.8]
    F -> 'sqrt' '(' V ')' [0.3] | V [0.5] | 'C' [0.2]
    V -> 'X_0' [1.0]
""")
print("Sampled from a grammar:", generate_n_expressions(grammar, 5, verbose=False))

# ProGED searches the expressions of a grammar.
dataset = Nguyen().create_dataset("NG-8")  # y = sqrt(x)
results = dataset.evaluate_approach(ProGED(grammar=grammar), num_experiments=2, initial_seed=0, verbose=False)
print("ProGED with the grammar:", [(result.best_expr, result.evaluation_calls) for result in results])
