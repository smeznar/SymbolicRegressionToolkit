"""Custom code shared by sharing.py: a constraint that requires the fitted model to increase along given points.

Shareable classes live in a named module like this one, never in a script that is run directly (their path would
be ``__main__.Increasing``, which means nothing on another machine). See the "Extending SRToolkit" guide.
"""

import numpy as np

from SRToolkit.utils import compile_expr
from SRToolkit.utils.expression_constraints import ExpressionConstraint
from SRToolkit.utils.serialization import from_json_safe, to_json_safe
from SRToolkit.utils.types import CheckResult


class Increasing(ExpressionConstraint):
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)  # inputs, in the order to check

    def post_check(self, model):
        f = compile_expr(model.expr, self.symbol_library)
        output = f(self.points, model.parameters)
        drops = int(np.sum(np.diff(output) < 0))
        if drops:
            return CheckResult(passed=False, message=f"decreases at {drops} of the points", amount=drops)
        return CheckResult()

    def describe(self):
        return "increases along the given points"

    def to_dict(self):
        return {**super().to_dict(), "points": to_json_safe(self.points)}

    @classmethod
    def from_dict(cls, d):
        return cls(from_json_safe(d["points"]))
