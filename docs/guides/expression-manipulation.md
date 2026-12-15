---
title: Expression Manipulation
---

# Expression Manipulation

Expressions in SRToolkit are represented as **infix token lists** — plain Python lists of strings.

## Token lists

A token list is an ordered sequence of strings in infix notation:

```python
expr = ["X_0", "+", "C", "*", "sin", "(", "X_1", ")"]
```

SRToolkit recognises five token types. The examples below are illustrative, not exhaustive — the full set of built-in tokens is listed in [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols].

| Type | Examples | Description |
|---|---|---|
| `op` | `+` `-` `*` `/` `^` | Binary operators |
| `fn` | `sin` `cos` `exp` `sqrt` `ln` `^2` `^3` | Unary functions and postfix powers |
| `var` | `X_0` `X_1` … | Input variables, mapped to columns of `X` in order |
| `const` | `C` | Free constant optimised during parameter estimation |
| `lit` | `pi` `e` | Named constants (fixed values) |

Postfix power tokens (`^2`, `^3`, `^4`, `^5`, `^-1`) are written after their operand:

```python
["X_0", "^2", "+", "X_1", "^3"]   # x0² + x1³
```

## Symbol library

A [SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] defines which tokens are valid in an expression and how they compile to NumPy. Most use cases are covered by the two factory methods:

```python
from SRToolkit.utils import FN_PREFIX, SymbolLibrary

# Full default set (all operators, functions, C, pi, e) with 2 variables
sl = SymbolLibrary.default_symbols(num_variables=2)

# Restrict to a specific subset
sl = SymbolLibrary.from_symbol_list(
    ["+", "-", "*", "/", "sin", "cos", "exp", "sqrt", "^2", "C"],
    num_variables=3,
)
```

Custom symbols can use modules besides NumPy (always available as `np`), listed as alias → module path:

```python
sl = SymbolLibrary(["+", "*"], num_variables=1, modules={"sp": "scipy.special"})
sl.add_symbol("erf", "fn", precedence=FN_PREFIX, python_str="sp.erf({})", latex_str=r"\mathrm{{erf}}\,{}")
```

## Symbol library context

Passing `sl` to every function call is verbose. Two alternatives let you set it once.

**Context manager** — active for the duration of the `with` block:

```python
sl = SymbolLibrary.default_symbols(num_variables=2)

with sl:
    tree = tokens_to_tree(["X_0", "+", "X_1", "*", "C"])
    f = compile_expr(["X_0", "*", "C"])
    latex = Expression(["sin", "(", "X_0", ")", "+", "X_1"]).to_latex()
    d = edit_distance(["X_0", "+", "1"], ["X_0", "-", "1"])
```

**Module-level default** — persists for the whole session, useful in scripts and notebooks:

```python
SymbolLibrary.set_default(SymbolLibrary.default_symbols(num_variables=3))

# No sl argument needed anywhere below this point
tree = tokens_to_tree(["X_0", "+", "X_1"])
f = compile_expr(["X_0", "*", "C"])

SymbolLibrary.set_default(None)   # clear when done
```

The resolution order is: **explicit argument → context manager → module default → `default_symbols()`**. Functions that parse token vocabularies (`tokens_to_tree`) raise `RuntimeError` if no library is available; all other functions fall back to `default_symbols()`.

## Expression trees

[tokens_to_tree][SRToolkit.utils.expression_tree.tokens_to_tree] parses a token list into a binary [Node][SRToolkit.utils.expression_tree.Node] tree:

```python
from SRToolkit.utils import SymbolLibrary, tokens_to_tree

sl = SymbolLibrary.default_symbols(num_variables=2)
tree = tokens_to_tree(["X_0", "+", "X_1", "*", "C"], sl)
```

Convert back to a token list in any notation:

```python
with sl:
    tree.to_list(notation="infix")    # ['X_0', '+', 'X_1', '*', 'C']
    tree.to_list(notation="prefix")   # ['+', 'X_0', '*', 'X_1', 'C']
    tree.to_list(notation="postfix")  # ['X_0', 'X_1', 'C', '*', '+']
```

`tokens_to_tree` is the inverse of `to_list`: pass `notation="prefix"` or
`notation="postfix"` to parse a token list written in that notation. Infix lists are
parsed with the shunting-yard algorithm; prefix and postfix lists with a single stack
pass. All three reconstruct the same tree, so an expression survives a round trip through
any notation:

```python
with sl:
    infix   = tokens_to_tree(["X_0", "+", "X_1", "*", "C"])                  # notation="infix" (default)
    prefix  = tokens_to_tree(["+", "X_0", "*", "X_1", "C"], notation="prefix")
    postfix = tokens_to_tree(["X_0", "X_1", "C", "*", "+"], notation="postfix")

    infix.to_list() == prefix.to_list() == postfix.to_list()   # True
```

Prefix/postfix parsing reads each token's arity from the symbol library (`op` is binary,
`fn` is unary, everything else is a leaf), so no parentheses are needed.

## Executable functions

[compile_expr][SRToolkit.utils.expression_compiler.compile_expr] compiles an expression into a callable function `f(X, C)`:

```python
import numpy as np
from SRToolkit.utils import compile_expr

f = compile_expr(["X_0", "*", "C", "+", "X_1"])

X = np.array([[1.0, 2.0],
              [3.0, 4.0],
              [5.0, 6.0]])
C = np.array([2.0])       # one free constant

print(f(X, C))            # [4.  10.  16.]
```

`X` must have shape `(num_samples, num_variables)`. `C` is a 1-D array with one entry per `C` token in the expression. Pass an empty array (`np.array([])`) when there are no constants.

## LaTeX rendering

[Expression.to_latex][SRToolkit.utils.expression.Expression.to_latex] writes an expression as a LaTeX string.

```python
from SRToolkit.utils import Expression, SymbolLibrary

sl = SymbolLibrary.default_symbols(num_variables=2)
latex = Expression(["sin", "(", "X_0", ")", "+", "X_1", "^2"], sl).to_latex()
print(latex)  # $\sin X_{0} + X_{1}^2$
```

## Simplification

[simplify][SRToolkit.utils.expression_simplifier.simplify] simplifies an expression algebraically with e-graphs. It keeps every free constant, so the result is the same hypothesis. It returns an [Expression][SRToolkit.utils.expression.Expression] holding the simplified tokens and the specs of the labelled constants that remain:

```python
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils.expression_simplifier import simplify

sl = SymbolLibrary.default_symbols(num_variables=2)

simplified = simplify(["C", "*", "X_0", "+", "X_1", "*", "X_0", "/", "X_1", "*", "C"], sl)
print(simplified)         # (C+C)*X_0
print(simplified.tokens)  # ('(', 'C', '+', 'C', ')', '*', 'X_0')
```
