"""A custom single-pass approach: sparse linear regression over a library of terms, in the style of SINDy.

The runnable version of the "A single-pass approach" section of the "Implementing a Custom Approach" guide
(docs/guides/custom-approach.md).
"""

import itertools

import numpy as np

from SRToolkit.approaches import Candidate, SinglePassApproach
from SRToolkit.dataset import Dataset
from SRToolkit.utils import SymbolLibrary, compile_expr


class SparseRegression(SinglePassApproach):
    """Fits y as a sum of a few terms: sequentially thresholded least squares, for several thresholds."""

    def __init__(self, thresholds=(0.5, 0.1, 0.02), name: str = "SparseRegression"):
        super().__init__(name)
        self.thresholds = thresholds

    @property
    def adaptation_scope(self):
        return "experiment"  # the terms depend on the task's symbols

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        library = background_knowledge.symbol_library
        variables = library.get_symbols_of_type("var")
        self._terms = [[v] for v in variables]
        self._terms += [[v, p] for v in variables for p in ("^2", "^3", "^4", "^5") if p in library.symbols]
        self._terms += [[f, "(", v, ")"] for v in variables for f in ("sin", "cos", "exp") if f in library.symbols]
        self._terms += [[a, "*", b] for a, b in itertools.combinations(variables, 2)]
        self._functions = [compile_expr(term, library) for term in self._terms]

    def propose(self, X, y, seed=None):
        columns = [np.broadcast_to(f(X, None), y.shape) for f in self._functions]
        A = np.column_stack([*columns, np.ones_like(y)])  # the last column is the intercept
        parts = [["C", "*", *term] for term in self._terms] + [["C"]]
        candidates = []
        for threshold in self.thresholds:
            active = np.arange(A.shape[1])
            while len(active):
                coefficients = np.linalg.lstsq(A[:, active], y)[0]
                keep = np.abs(coefficients) > threshold
                if keep.all():
                    tokens = [token for i in active for token in ["+", *parts[i]]][1:]
                    # Least squares is already the best fit, so score these values as they are.
                    candidates.append(Candidate(tokens, values=coefficients, fixed=True))
                    break
                active = active[keep]
        return candidates


if __name__ == "__main__":
    library = SymbolLibrary.default_symbols(2)
    for ground_truth in (
        ["1.5", "*", "X_0", "-", "0.7", "*", "X_0", "*", "X_1", "+", "12", "*", "sin", "(", "X_1", ")"],
        ["X_0", "^3", "-", "2.5", "*", "X_1", "^2", "+", "0.3"],
        ["sin", "(", "X_0", "*", "X_1", ")"],  # not a sum of terms in the library
    ):
        dataset = Dataset.from_samplers(
            ground_truth,
            [(-3, 3), (-3, 3)],
            symbol_library=library,
            n_samples=500,
            seed=0,
            max_constants=20,  # the default is 8, and fixed constants count too
        )
        result = dataset.evaluate_approach(SparseRegression(), num_experiments=1, verbose=False)[0]
        print(f"{''.join(ground_truth)}  ->  {result.best_expr}")
        print(f"  constants {np.round(result.top_models(1)[0].best_parameters, 3)}, error {result.min_error:.2g}")
        print(f"  {result.evaluation_calls} calls, success: {result.success}, single pass: {result.single_pass}")
