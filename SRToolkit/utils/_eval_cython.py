"""Pure-Python mirror of the Cython stack machine in ``_eval_cython.pyx``.

Same functions, constants and instruction format (documented in the ``.pyx``), and the same results.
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
            fn = _UNARY.get(tid, python_ops[i])
            stack[sp] = np.asarray(fn(stack[sp]), dtype=np.float64)
        else:
            fn = _BINARY.get(tid, python_ops[i])
            stack[sp - 1] = np.asarray(fn(stack[sp - 1], stack[sp]), dtype=np.float64)
            sp -= 1
    return np.asarray(stack[0], dtype=np.float64)


def execute_error(X, C, y, token_ids, arities, extra_int, float_vals, python_ops, depth):
    """Return the RMSE of ``execute(...)`` against ``y``; see ``execute_error`` in ``_eval_cython.pyx``."""
    residual = execute(X, C, token_ids, arities, extra_int, float_vals, python_ops, depth) - y
    return float(np.sqrt(np.mean(residual * residual)))
