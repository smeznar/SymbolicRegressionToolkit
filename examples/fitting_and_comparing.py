"""Fit the constants of an expression, score the fitted model, and compare expressions.

The runnable version of the "Fitting and Comparing Expressions" guide
(docs/guides/fitting-and-comparing.md). The data come from a falling body, h = 4.9 t^2 + 2.
"""

import numpy as np

from SRToolkit.evaluation import ParameterEstimator
from SRToolkit.utils import Expression, SymbolLibrary, compile_expr
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.measures import bed, edit_distance, r2, tree_edit_distance

library = SymbolLibrary.default_symbols(num_variables=1)
rng = np.random.default_rng(0)
X = rng.uniform(0, 3, size=(200, 1))
y = 4.9 * X[:, 0] ** 2 + 2.0

# ----------------------------------------------- Fitting constants -----------------------------------------------
# estimate_parameters returns the RMSE and the fitted constants, in the order they appear in the expression.
estimator = ParameterEstimator(X, y, library, seed=0)
print(estimator.estimate_parameters(["C", "*", "X_0", "^2", "+", "C"]))  # the right form: RMSE ~ 0
print(estimator.estimate_parameters(["C", "*", "exp", "(", "C", "*", "X_0", ")"]))  # a wrong form

# ---------------------------------------- Priors, bounds and fixed values ----------------------------------------
# A labelled constant (C_0) can carry a Constant spec: a fixed value, which is not fitted, or other bounds.
fixed = Expression(
    ["C_0", "*", "X_0", "^2", "+", "C"], library, free_constants=[Constant(label="C_0", value=4.9, fixed=True)]
)
print(estimator.estimate_parameters(fixed))

# Held in [0, 1], C_0 stops at 1 and the other constant at its default bound 5: bounds are part of the hypothesis.
bounded = Expression(
    ["C_0", "*", "X_0", "^2", "+", "C"], library, free_constants=[Constant(label="C_0", bounds=(0, 1))]
)
print(estimator.estimate_parameters(bounded))

# ----------------------------------------------- Scoring a fitted model ------------------------------------------
# The metrics take a predict function, so the model can be scored on any inputs, here outside the fitted range.
expr = ["C", "*", "X_0", "^2", "+", "C"]
error, params = estimator.estimate_parameters(expr)
f = compile_expr(expr, library)


def predict(X):
    return f(X, params)


X_new = rng.uniform(3, 6, size=(100, 1))
print("R^2 on new data:", r2(predict, X_new, 4.9 * X_new[:, 0] ** 2 + 2.0))

# ---------------------------------------------- Comparing expressions --------------------------------------------
# X_0*X_0 and X_0^2 are written differently but compute the same (BED 0); X_0+X_0 is one token away but differs.
square = ["X_0", "*", "X_0"]
for other in (["X_0", "^2"], ["X_0", "+", "X_0"]):
    print(
        other,
        edit_distance(square, other, symbol_library=library),
        tree_edit_distance(square, other, symbol_library=library),
        bed(square, other, X, symbol_library=library, seed=0),
    )
