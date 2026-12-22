---
title: Fitting and Comparing Expressions
---

# Fitting and Comparing Expressions

An expression with free constants, such as `C*X_0^2+C`, is a family of functions; fitting picks the
member that matches the data. This guide fits constants, scores the fitted model, and compares
expressions by how they are written and by what they compute. The examples use data from a falling
body, $h = 4.9\, t^2 + 2$:

```python
import numpy as np

from SRToolkit.utils import SymbolLibrary

library = SymbolLibrary.default_symbols(num_variables=1)
rng = np.random.default_rng(0)
X = rng.uniform(0, 3, size=(200, 1))
y = 4.9 * X[:, 0] ** 2 + 2.0
```

## Fitting constants

[LevenbergMarquardt][SRToolkit.evaluation.parameter_estimator.LevenbergMarquardt], the default
[parameter estimator][SRToolkit.evaluation.parameter_estimator], fits an expression's constants to
`(X, y)` by minimising the RMSE, and returns the RMSE with the fitted values (in the order of the
expression's parameters):

```python
from SRToolkit.evaluation import LevenbergMarquardt

estimator = LevenbergMarquardt(X, y, library, seed=0)
print(estimator.estimate_parameters(["C", "*", "X_0", "^2", "+", "C"]))
print(estimator.estimate_parameters(["C", "*", "exp", "(", "C", "*", "X_0", ")"]))
```

```text
(0.0, array([4.9, 2. ]))
(1.3994771597809925, array([3.35799945, 0.89333042]))
```

With RMSE ranking (the default), the evaluator fits every candidate an approach proposes this way. Each constant starts from a
draw from its prior and is fitted within its bounds; by default the prior is uniform on
$[-5, 5]$, which are also the bounds. A seeded fit is reproducible.

A fit can get stuck in a local minimum, so each fit runs from two starting points and keeps the
best. `Settings(estimation={"num_starts": 5})`, passed as `settings=`, runs five;
`Settings(estimation={"estimator_class": "thorough"})` searches much longer (up to 400 starts, usually
under a second per fit), for expressions whose constants matter, e.g. the final ones of a run.
`estimation.estimator_class` can name other estimators too, and most have a section of its own (see [Settings](../concepts/ranking-and-settings.md)).

## Priors, bounds and fixed values

A labelled constant (`C_0`) can carry a [Constant][SRToolkit.utils.free_constants.Constant]
spec, given with an [Expression][SRToolkit.utils.expression.Expression]: a fixed value, which is
not fitted, or other bounds and priors:

```python
from SRToolkit.utils import Expression
from SRToolkit.utils.free_constants import Constant

fixed = Expression(["C_0", "*", "X_0", "^2", "+", "C"], library,
                   free_constants=[Constant(label="C_0", value=4.9, fixed=True)])
print(estimator.estimate_parameters(fixed))

bounded = Expression(["C_0", "*", "X_0", "^2", "+", "C"], library,
                     free_constants=[Constant(label="C_0", bounds=(0, 1))])
print(estimator.estimate_parameters(bounded))
```

```text
(5.908222664730044e-16, array([4.9, 2. ]))
(15.303437656312164, array([1., 5.]))
```

With `C_0` held in $[0, 1]$ it stops at 1, and the other constant at the default bound 5: bounds
are part of the hypothesis. The spec for constants without one of their own is the dataset's
`default_constant` (see [Describing a Task](describing-a-task.md#what-the-constants-are-likely-to-be)).

## Scoring a fitted model

The [regression metrics][SRToolkit.utils.measures] (`rmse`, `mse`, `mae`, `r2`, `nrmse`) take a
`predict` function rather than predictions, so the same model can be scored on any inputs, e.g. on
new data outside the range it was fitted on:

```python
from SRToolkit.utils import compile_expr
from SRToolkit.utils.measures import r2

expr = ["C", "*", "X_0", "^2", "+", "C"]
error, params = estimator.estimate_parameters(expr)
f = compile_expr(expr, library)

def predict(X):
    return f(X, params)

X_new = rng.uniform(3, 6, size=(100, 1))
print(r2(predict, X_new, 4.9 * X_new[:, 0] ** 2 + 2.0))
```

```text
0.999999999999989
```

To score the models of a finished run on held-out data, use the
[HoldoutMetric](analysing-results.md#adding-information-after-the-run) augmenter.

## Comparing expressions

Two expressions can be compared by how they are written or by what they compute:

- [edit_distance][SRToolkit.utils.measures.edit_distance]: token edits between them;
- [tree_edit_distance][SRToolkit.utils.measures.tree_edit_distance]: node edits between their
  trees;
- [bed][SRToolkit.utils.measures.bed], the Behavior-aware Expression Dissimilarity: how differently
  they behave on given points.

```python
from SRToolkit.utils.measures import bed, edit_distance, tree_edit_distance

square = ["X_0", "*", "X_0"]
for other in (["X_0", "^2"], ["X_0", "+", "X_0"]):
    print(edit_distance(square, other, symbol_library=library),
          tree_edit_distance(square, other, symbol_library=library),
          bed(square, other, X, symbol_library=library, seed=0))
```

```text
2 2 0.0
1 1 0.9844511119310237
```

`X_0*X_0` and `X_0^2` are written differently but compute the same, so their BED is 0;
`X_0+X_0` is one token away from `X_0*X_0` but computes something else. For an expression with
constants, BED compares the whole family, sampling the constants from their priors instead of
fitting them, so it can compare candidate structures before any fit. Ranking a search by BED is
`ranking_function="bed"`; how BED works is explained in [Measures](../concepts/measures.md).

## Next steps

- Write, parse and rewrite expressions: [Expression Manipulation](expression-manipulation.md).
- How the evaluator uses fitting during a run: [The evaluator](../concepts/evaluator.md).
- Complete script: [`examples/fitting_and_comparing.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/fitting_and_comparing.py).
