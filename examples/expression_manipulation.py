"""Write, parse, evaluate and rewrite expressions.

The runnable version of the "Expression Manipulation" guide (docs/guides/expression-manipulation.md).
"""

import numpy as np

from SRToolkit.utils import (
    FN_PREFIX,
    LEAF,
    Expression,
    SymbolLibrary,
    canonicalise,
    compile_expr,
    differentiate,
    generate_n_expressions,
    tokens_to_tree,
)
from SRToolkit.utils.expression_simplifier import fold, simplify
from SRToolkit.utils.free_constants import Constant

# ---------------------------------------------------- Token lists ------------------------------------------------
# An expression is a list of string tokens in infix notation, written as on paper.
expr = ["X_0", "+", "C", "*", "sin", "(", "X_1", ")"]
print("Token list:", expr)

# -------------------------------------------------- Symbol library -----------------------------------------------
# A SymbolLibrary says which tokens are valid and what they compute: the full default set, or a subset.
sl = SymbolLibrary.default_symbols(num_variables=2)
restricted = SymbolLibrary.from_symbol_list(
    ["+", "-", "*", "/", "sin", "cos", "exp", "sqrt", "^2", "C"], num_variables=3
)

# Custom symbols can use modules besides NumPy (always available as np), given as alias -> module path.
custom = SymbolLibrary(["+", "*"], num_variables=1, modules={"sp": "scipy.special"})
custom.add_symbol("erf", "fn", precedence=FN_PREFIX, python_str="sp.erf({})", latex_str=r"\mathrm{{erf}}\,{}")

# Variables can have other names too: each new variable reads the next column of X.
named = SymbolLibrary(["+", "*", "^2"])
named.add_symbol("t", "var", LEAF, None)  # column 0
named.add_symbol("v", "var", LEAF, None)  # column 1
f = compile_expr(["v", "*", "t", "+", "C", "*", "t", "^2"], named)
print("Distance travelled:", f(np.array([[1.0, 2.0], [2.0, 2.0]]), np.array([0.5])))  # [2.5 6. ]

# ------------------------------------------------ Symbol library context ----------------------------------------
# Inside a `with` block, functions use the library without an explicit argument.
with sl:
    tree = tokens_to_tree(["X_0", "+", "X_1", "*", "C"])
    print("\nInfix   :", tree.to_list(notation="infix"))
    print("Prefix  :", tree.to_list(notation="prefix"))
    print("Postfix :", tree.to_list(notation="postfix"))

    # tokens_to_tree is the inverse of to_list, in any notation.
    prefix = tokens_to_tree(["+", "X_0", "*", "X_1", "C"], notation="prefix")
    postfix = tokens_to_tree(["X_0", "X_1", "C", "*", "+"], notation="postfix")
    print("Same tree from every notation:", tree.to_list() == prefix.to_list() == postfix.to_list())

# ------------------------------------------------ Executable functions ------------------------------------------
# compile_expr gives f(X, C): X has one column per variable, C one value per parameter.
f = compile_expr(["X_0", "*", "C", "+", "X_1"], sl)
X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
print("\nf(X, C) =", f(X, np.array([2.0])))  # [ 4. 10. 16.]

# ------------------------------------------ Expressions and free constants --------------------------------------
# A bare C is a new parameter at each occurrence; a labelled C_0 is one parameter wherever it occurs.
expr = Expression(["C_0", "*", "X_0", "+", "C", "*", "sin", "(", "C_0", "*", "X_1", ")"], sl)
print("\nParameters:", expr.parameter_labels, expr.num_parameters, expr.variables)

# A labelled constant can carry a spec: a fixed value, bounds or a prior (see fitting_and_comparing.py).
falling = Expression(["C_0", "*", "X_0", "^2"], sl, free_constants=[Constant(label="C_0", value=4.9, fixed=True)])
print("Spec of C_0:", falling.free_constants[0])

# An expression that does not parse says why.
broken = Expression(["X_0", "+"], sl)
print("Parses:", broken.parses, "-", broken.parse_error)

# -------------------------------------------------- LaTeX rendering ---------------------------------------------
print("\nLaTeX:", Expression(["sin", "(", "X_0", ")", "+", "X_1", "^2"], sl).to_latex())
print("LaTeX of a custom symbol:", Expression(["erf", "(", "X_0", ")"], custom).to_latex())

# -------------------------------------------------- Simplification ----------------------------------------------
# simplify keeps every free constant, so the result is the same hypothesis.
simplified = simplify(["C", "*", "X_0", "+", "X_1", "*", "X_0", "/", "X_1", "*", "C"], sl)
print("\nSimplified:", simplified)  # (C+C)*X_0

# ------------------------------------------------ Rewriting constants -------------------------------------------
# fold replaces each part without variables by one C (a different hypothesis under bounds or priors);
# canonicalise only renames constants, so expressions that differ only in their labels look the same.
print("Folded:", fold(["C", "*", "C", "*", "X_0", "+", "sin", "(", "C", "+", "2", ")"], sl))
print("Simplified and folded:", simplify(["C", "*", "X_0", "+", "X_0", "*", "C"], sl, fold="default"))
print("Canonical:", canonicalise(["C_1", "*", "X_0", "+", "C_1", "+", "C_7"], sl))

# ---------------------------------------------------- Derivatives ------------------------------------------------
# differentiate takes a variable, a constant, or a list; a list inside it is a higher or mixed derivative.
print("\nDerivative:", differentiate(["sin", "(", "C", "*", "X_0", ")"], "X_0", sl))  # cos(C_0*X_0)*C_0
print("Several:", *differentiate(["C", "*", "X_0", "^2", "+", "X_1"], ["X_0", "C_0", ["X_0", "X_0"]], sl))

# ------------------------------------------------- Random expressions -------------------------------------------
np.random.seed(0)
print("\nRandom:", generate_n_expressions(SymbolLibrary.from_symbol_list(["+", "*", "sin", "C"], 1), 3, verbose=False))
