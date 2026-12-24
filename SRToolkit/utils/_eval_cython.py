"""Pure-Python mirror of the Cython stack machine in ``_eval_cython.pyx``.

Same functions, class, constants and instruction format (documented in the ``.pyx``), and the same
results up to rounding.
It is imported as ``_eval_cython`` when the compiled extension is not built (the extension shadows
it otherwise), and ``expression_compiler`` always loads it by path for the ``"stack_py"`` backend.
"""

import numpy as np

# ── Token ID constants (must match _eval_cython.pyx) ─────────────────────────
ADD = 0
SUB = 1
MUL = 2
DIV = 3
POW = 4
SIN = 10
COS = 11
TAN = 12
EXP = 13
SQRT = 14
LN = 15
LOG = 16
ARCSIN = 17
ARCCOS = 18
ARCTAN = 19
SINH = 20
COSH = 21
TANH = 22
FLOOR = 23
CEIL = 24
NEG = 25
INV = 26
SQ = 27
CUBE = 28
POW4 = 29
POW5 = 30
VAR = 50
CONST = 51
FLOAT = 54
CACHED = 55
PYTHON = -1

_UNARY = {
    SIN: np.sin,
    COS: np.cos,
    TAN: np.tan,
    EXP: np.exp,
    SQRT: np.sqrt,
    LN: np.log,
    LOG: np.log10,
    ARCSIN: np.arcsin,
    ARCCOS: np.arccos,
    ARCTAN: np.arctan,
    SINH: np.sinh,
    COSH: np.cosh,
    TANH: np.tanh,
    FLOOR: np.floor,
    CEIL: np.ceil,
    NEG: np.negative,
    INV: lambda a: 1.0 / a,
    SQ: lambda a: a * a,
    CUBE: lambda a: a * a * a,
    POW4: lambda a: (a * a) * (a * a),
    POW5: lambda a: (a * a) * (a * a) * a,
}
_BINARY = {ADD: np.add, SUB: np.subtract, MUL: np.multiply, DIV: np.divide, POW: np.power}


def _on_copies(op):
    """Return ``op`` applied to copies of its arguments, as a custom symbol could write to them."""
    return lambda *args: op(*(a.copy() for a in args))


def execute(X, C, token_ids, arities, extra_int, float_vals, python_ops, depth):
    """Evaluate an instruction sequence on ``X``; see ``execute`` in ``_eval_cython.pyx``."""
    n = X.shape[0]
    stack = [None] * depth
    sp = -1
    for i in range(len(token_ids)):
        tid = int(token_ids[i])
        ari = int(arities[i])
        if ari == 0:
            sp += 1
            if tid == VAR:
                stack[sp] = X[:, int(extra_int[i])].copy()
            elif tid == CONST:
                stack[sp] = np.full(n, C[int(extra_int[i])])
            elif tid == FLOAT:
                stack[sp] = np.full(n, float_vals[i])
            else:  # CACHED: never written in place, so it is pushed without a copy
                stack[sp] = python_ops[i]
        elif ari == 1:
            fn = _UNARY.get(tid) or _on_copies(python_ops[i])
            stack[sp] = np.asarray(fn(stack[sp]), dtype=np.float64)
        else:
            fn = _BINARY.get(tid) or _on_copies(python_ops[i])
            stack[sp - 1] = np.asarray(fn(stack[sp - 1], stack[sp]), dtype=np.float64)
            sp -= 1
    return np.array(stack[0], dtype=np.float64)  # a copy, as it can be a CACHED array


def execute_error(X, C, y, token_ids, arities, extra_int, float_vals, python_ops, depth):
    """Return the RMSE of ``execute(...)`` against ``y``; see ``execute_error`` in ``_eval_cython.pyx``."""
    residual = execute(X, C, token_ids, arities, extra_int, float_vals, python_ops, depth) - y
    return float(np.sqrt(np.mean(residual * residual)))


# The derivative of a unary operation, from its operand a and its result w.
_UNARY_DERIVATIVES = {
    SIN: lambda a, w: np.cos(a),
    COS: lambda a, w: -np.sin(a),
    TAN: lambda a, w: 1.0 + w * w,
    EXP: lambda a, w: w,
    SQRT: lambda a, w: 1.0 / (2.0 * w),
    LN: lambda a, w: 1.0 / a,
    LOG: lambda a, w: 1.0 / (a * 2.302585092994046),
    ARCSIN: lambda a, w: 1.0 / np.sqrt(1.0 - a * a),
    ARCCOS: lambda a, w: -1.0 / np.sqrt(1.0 - a * a),
    ARCTAN: lambda a, w: 1.0 / (1.0 + a * a),
    SINH: lambda a, w: np.cosh(a),
    COSH: lambda a, w: np.sinh(a),
    TANH: lambda a, w: 1.0 - w * w,
    NEG: lambda a, w: -1.0,
    INV: lambda a, w: -w * w,
    SQ: lambda a, w: 2.0 * a,
    CUBE: lambda a, w: 3.0 * a * a,
    POW4: lambda a, w: 4.0 * a * a * a,
    POW5: lambda a, w: 5.0 * (a * a) * (a * a),
}
# The derivatives of a binary operation by its left and by its right operand.
_BINARY_DERIVATIVES = {
    ADD: (lambda a, b, w: 1.0, lambda a, b, w: 1.0),
    SUB: (lambda a, b, w: 1.0, lambda a, b, w: -1.0),
    MUL: (lambda a, b, w: b, lambda a, b, w: a),
    DIV: (lambda a, b, w: 1.0 / b, lambda a, b, w: -w / b),
    POW: (
        lambda a, b, w: b * np.where(a != 0, w / a, np.power(0.0, b - 1.0)),
        lambda a, b, w: np.where((a == 0) & (b > 0), 0.0, w * np.log(a)),
    ),
}


class Tape:
    """An expression on fixed data with its derivatives by constants; see ``Tape`` in ``_eval_cython.pyx``."""

    def __init__(
        self,
        token_ids,
        arities,
        extra_int,
        python_ops,
        left,
        right,
        derivative_ids,
        partials,
        rows,
        slots,
        n_constants,
        n_samples,
    ):
        self.instructions = list(zip(token_ids.tolist(), arities, extra_int, python_ops, left, right))
        self.derivatives = list(zip(derivative_ids.tolist(), partials, rows))
        self.needed = [slot >= 0 for slot in slots]
        self.shape = (n_constants, n_samples)
        self.last = None  # the constants that vals belongs to

    def values(self, C):
        """Return the expression's values with constants ``C``, the same as ``execute``'s, as a new array."""
        self.last = None
        self.vals = []
        for tid, arity, extra, op, left, right in self.instructions:
            if tid == CONST:
                value = np.full(self.shape[1], C[extra])
            elif tid == CACHED:
                value = op
            else:
                fn = (_UNARY if arity == 1 else _BINARY).get(tid) or _on_copies(op)
                operands = [self.vals[left], self.vals[right]][:arity]
                value = np.asarray(fn(*operands), dtype=np.float64)
            self.vals.append(value)
        self.last = np.array(C)
        return self.vals[-1].copy()

    def jacobian(self, C):
        """Return the derivatives of the expression at ``C``, shape ``(n_constants, n_samples)``, as a new array.

        Uses the values kept by ``values`` if it was last called with the same ``C``.
        """
        if self.last is None or not np.array_equal(self.last, C):
            self.values(C)
        J = np.zeros(self.shape)
        adjoints = {len(self.vals) - 1: np.ones(self.shape[1])}
        for i in range(len(self.vals) - 1, -1, -1):
            if not self.needed[i]:
                continue
            adjoint = adjoints.pop(i)
            tid, arity, _, _, *operands = self.instructions[i]
            derivative_id, partials, row = self.derivatives[i]
            if tid == CONST:
                J[row] += adjoint
                continue
            args = [self.vals[k] for k in operands[:arity]]
            if derivative_id != PYTHON:
                partials = (_UNARY_DERIVATIVES[derivative_id],) if arity == 1 else _BINARY_DERIVATIVES[derivative_id]
                args.append(self.vals[i])
            for k, partial in zip(operands, partials):
                if self.needed[k]:
                    adjoints[k] = adjoint * partial(*args)
        return J
