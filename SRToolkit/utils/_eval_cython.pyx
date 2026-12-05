# cython: language_level=3
"""
Cython stack machine for evaluating symbolic expressions; ``_eval_cython.py`` mirrors it.

An expression is a postfix sequence of instructions, given as parallel arrays with one entry each:

- ``token_ids``: the operation (the constants below); ``PYTHON`` for a symbol without a ``cython_id``.
- ``arities``: 0 for a leaf (pushed), 1 for a unary function, 2 for a binary operator.
- ``extra_int``: the column of ``X`` for ``VAR``, the index into ``C`` for ``CONST``, else 0.
- ``float_vals``: the value of a ``FLOAT`` literal, else 0.0.
- ``python_ops``: the callable of a ``PYTHON`` instruction, the precomputed array of shape
  ``(n_samples,)`` of a ``CACHED`` leaf, else ``None``.

``depth`` is the largest number of values on the stack at once (the running sum of ``1 - arity``).

``+ - * / ^``, ``u-`` and the powers ``^-1``, ``^2`` .. ``^5`` run as C loops; the other built-in
functions are NumPy ufuncs applied in place; ``PYTHON`` instructions call back into Python.
"""

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport sqrt as c_sqrt, pow as c_pow

# ── Token ID constants (exported to Python) ──────────────────────────────────
# Binary operators
ADD   = 0
SUB   = 1
MUL   = 2
DIV   = 3
POW   = 4
# Unary functions
SIN   = 10
COS   = 11
TAN   = 12
EXP   = 13
SQRT  = 14
LN    = 15
LOG   = 16
ARCSIN = 17
ARCCOS = 18
ARCTAN = 19
SINH  = 20
COSH  = 21
TANH  = 22
FLOOR = 23
CEIL  = 24
NEG   = 25
INV   = 26
SQ    = 27
CUBE  = 28
POW4  = 29
POW5  = 30
# Leaf types
VAR    = 50
CONST  = 51
FLOAT  = 54
CACHED = 55
# Python fallback
PYTHON = -1


cdef object _python_result(object result, Py_ssize_t n):
    """Return a ``PYTHON`` instruction's result as a C-contiguous float64 array of ``n`` values."""
    result = np.ascontiguousarray(result, dtype=np.float64)  # at least 1-D
    if result.ndim != 1 or result.shape[0] != n:
        raise ValueError(f"A custom symbol returned shape {result.shape}; it must map arrays element-wise.")
    return result


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _eval_stack(
    const double[:, ::1] X,
    const double[::1] C,
    const int[::1] token_ids,
    const int[::1] arities,
    const int[::1] extra_int,
    const double[::1] float_vals,
    list python_ops,
    object stack_arr,
):
    cdef double[:, ::1] s = stack_arr
    cdef Py_ssize_t n = X.shape[0]
    cdef Py_ssize_t n_tokens = token_ids.shape[0]
    cdef Py_ssize_t sp = -1
    cdef Py_ssize_t i, j
    cdef int tid, ari, ei
    cdef double fv, t
    cdef const double[::1] cached_mv, py_r

    for i in range(n_tokens):
        tid = token_ids[i]
        ari = arities[i]
        ei  = extra_int[i]

        # ── Leaf (push onto stack) ────────────────────────────────────────────
        if ari == 0:
            sp += 1
            if tid == 50:           # VAR: copy column from X
                for j in range(n): s[sp, j] = X[j, ei]
            elif tid == 51:         # CONST: broadcast scalar
                fv = C[ei]
                for j in range(n): s[sp, j] = fv
            elif tid == 54:         # FLOAT literal
                fv = float_vals[i]
                for j in range(n): s[sp, j] = fv
            else:                   # CACHED: copy the pre-evaluated constant-free subtree
                cached_mv = python_ops[i]
                for j in range(n): s[sp, j] = cached_mv[j]

        # ── Unary (apply in-place to top of stack) ───────────────────────────
        # NumPy ufuncs with out= dispatch to the system's vectorised libm
        # (AVX2/AVX-512 where available).
        elif ari == 1:
            top = stack_arr[sp]
            if tid == 10:    np.sin(top,    out=top)
            elif tid == 11:  np.cos(top,    out=top)
            elif tid == 12:  np.tan(top,    out=top)
            elif tid == 13:  np.exp(top,    out=top)
            elif tid == 14:  np.sqrt(top,   out=top)
            elif tid == 15:  np.log(top,    out=top)
            elif tid == 16:  np.log10(top,  out=top)
            elif tid == 17:  np.arcsin(top, out=top)
            elif tid == 18:  np.arccos(top, out=top)
            elif tid == 19:  np.arctan(top, out=top)
            elif tid == 20:  np.sinh(top,   out=top)
            elif tid == 21:  np.cosh(top,   out=top)
            elif tid == 22:  np.tanh(top,   out=top)
            elif tid == 23:  np.floor(top,  out=top)
            elif tid == 24:  np.ceil(top,   out=top)
            elif tid == 25:         # u- (unary minus)
                for j in range(n): s[sp, j] = -s[sp, j]
            elif tid == 26:         # ^-1
                for j in range(n): s[sp, j] = 1.0 / s[sp, j]
            elif tid == 27:         # ^2
                for j in range(n): s[sp, j] = s[sp, j] * s[sp, j]
            elif tid == 28:         # ^3
                for j in range(n): s[sp, j] = s[sp, j] * s[sp, j] * s[sp, j]
            elif tid == 29:         # ^4
                for j in range(n):
                    t = s[sp, j] * s[sp, j]
                    s[sp, j] = t * t
            elif tid == 30:         # ^5
                for j in range(n):
                    t = s[sp, j] * s[sp, j]
                    s[sp, j] = t * t * s[sp, j]
            else:                   # PYTHON unary: callable(array) → array
                py_r = _python_result(python_ops[i](np.asarray(s[sp])), n)
                for j in range(n): s[sp, j] = py_r[j]

        # ── Binary (apply to top two; pop one) ───────────────────────────────
        else:
            if tid == 0:
                for j in range(n): s[sp - 1, j] = s[sp - 1, j] + s[sp, j]
            elif tid == 1:
                for j in range(n): s[sp - 1, j] = s[sp - 1, j] - s[sp, j]
            elif tid == 2:
                for j in range(n): s[sp - 1, j] = s[sp - 1, j] * s[sp, j]
            elif tid == 3:
                for j in range(n): s[sp - 1, j] = s[sp - 1, j] / s[sp, j]
            elif tid == 4:
                for j in range(n): s[sp - 1, j] = c_pow(s[sp - 1, j], s[sp, j])
            else:                   # PYTHON binary: callable(a, b) → array
                py_r = _python_result(python_ops[i](np.asarray(s[sp - 1]), np.asarray(s[sp])), n)
                for j in range(n): s[sp - 1, j] = py_r[j]
            sp -= 1


@cython.boundscheck(False)
@cython.wraparound(False)
def execute(
    const double[:, ::1] X,
    const double[::1] C,
    const int[::1] token_ids,
    const int[::1] arities,
    const int[::1] extra_int,
    const double[::1] float_vals,
    list python_ops,
    int depth,
):
    """
    Evaluate an instruction sequence (see the module docstring) on ``X``.

    Nothing is bounds-checked: the caller ensures ``X`` has every column and ``C`` every index the
    instructions read, ``CACHED`` arrays have ``X``'s rows, and ``depth`` is the program's depth.

    Returns:
        New float64 array of shape ``(n_samples,)``.
    """
    stack_arr = np.empty((depth, X.shape[0]), dtype=np.float64)
    _eval_stack(X, C, token_ids, arities, extra_int, float_vals, python_ops, stack_arr)
    return stack_arr[0].copy()


@cython.boundscheck(False)
@cython.wraparound(False)
def execute_error(
    const double[:, ::1] X,
    const double[::1] C,
    const double[::1] y,
    const int[::1] token_ids,
    const int[::1] arities,
    const int[::1] extra_int,
    const double[::1] float_vals,
    list python_ops,
    int depth,
):
    """
    Return ``sqrt(mean((execute(...) - y) ** 2))`` as a ``float``.

    ``y`` must have shape ``(n_samples,)`` and ``X`` at least one row; nothing is bounds-checked.
    """
    cdef Py_ssize_t n = X.shape[0]
    cdef double diff, rss
    cdef double[:, ::1] s
    cdef Py_ssize_t j

    stack_arr = np.empty((depth, n), dtype=np.float64)
    s = stack_arr
    _eval_stack(X, C, token_ids, arities, extra_int, float_vals, python_ops, stack_arr)

    rss = 0.0
    for j in range(n):
        diff = s[0, j] - y[j]
        rss += diff * diff
    return c_sqrt(rss / n)
