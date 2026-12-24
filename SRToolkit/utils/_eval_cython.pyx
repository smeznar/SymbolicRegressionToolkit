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

``Tape`` evaluates such a sequence whose leaves are all ``CONST`` or ``CACHED`` and keeps the values of
each instruction, for the derivatives by constants.
"""

import numpy as np
cimport numpy as np
cimport cython
from libc.math cimport log as c_log, sqrt as c_sqrt, pow as c_pow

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


_UFUNCS = {
    SIN: np.sin, COS: np.cos, TAN: np.tan, EXP: np.exp, SQRT: np.sqrt, LN: np.log, LOG: np.log10,
    ARCSIN: np.arcsin, ARCCOS: np.arccos, ARCTAN: np.arctan, SINH: np.sinh, COSH: np.cosh, TANH: np.tanh,
    FLOOR: np.floor, CEIL: np.ceil,
}
_DERIVATIVE_UFUNCS = {SIN: np.cos, COS: np.sin, SINH: np.cosh, COSH: np.sinh}  # the sign of COS is added


cdef class Tape:
    """
    An expression on fixed data, with its derivatives by some of its constants (backpropagation).

    ``values`` evaluates the instructions in order and keeps the values of each. ``jacobian`` goes
    through them once in reverse: from the derivative of the expression by an instruction's result
    (its adjoint) it computes those by its operands, down to the constants. ``C`` is the full
    constant vector, as for ``execute``. Nothing is bounds-checked, and the caller silences NumPy's
    warnings.

    The first ten arguments have one entry per instruction: ``python_ops`` and ``partials`` are
    lists, the others int32 arrays. The only leaves are ``CONST`` and ``CACHED``, and the last
    instruction is the whole expression.

    Args:
        token_ids, arities, extra_int, python_ops: As in the module docstring.
        left, right: The indices of the instructions that compute the operands; 0 where there is none.
        derivative_ids: The built-in operation whose derivative to use (not ``FLOOR`` or ``CEIL``),
            or ``PYTHON`` to use ``partials``. Read only for operations with a slot.
        partials: With ``PYTHON``, a tuple with one callable per operand: from the values of all
            operands, which it must not change, it returns the derivative by that one, a new float64
            array of shape ``(n_samples,)``. Otherwise ``None``.
        rows: For a constant with a slot, its row of the Jacobian; instructions with the same row are
            added up. Otherwise 0.
        slots: Where to keep the adjoint, from 0; -1 if the instruction contains no constant to
            differentiate by. A left (or only) operand that needs a slot has its instruction's; a
            right one has the next, or also its instruction's if the left needs none.
        n_constants: The number of rows of the Jacobian.
        n_samples: The number of rows of the data.
    """
    cdef int[::1] token_ids, arities, extra_int, left, right, derivative_ids, rows, slots
    cdef list python_ops, partials, views
    cdef Py_ssize_t n_constants
    cdef object last, scratch
    cdef double[:, ::1] vals, adjoints

    def __init__(
        self, token_ids, arities, extra_int, python_ops, left, right, derivative_ids, partials, rows, slots,
        Py_ssize_t n_constants, Py_ssize_t n_samples,
    ):
        self.token_ids, self.arities = token_ids, arities
        self.extra_int, self.python_ops = extra_int, python_ops
        self.left, self.right, self.derivative_ids, self.partials = left, right, derivative_ids, partials
        self.rows, self.slots, self.n_constants = rows, slots, n_constants
        vals = np.empty((len(token_ids), n_samples))
        self.vals, self.views = vals, list(vals)
        for i in range(len(token_ids)):
            if token_ids[i] == CACHED:
                vals[i] = python_ops[i]
        self.adjoints = np.empty((max(slots) + 1, n_samples))
        self.scratch = np.empty(n_samples)
        self.last = None  # the constants that vals belongs to

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def values(self, const double[::1] C):
        """Return the expression's values with constants ``C``, the same as ``execute``'s, as a new array."""
        cdef Py_ssize_t i, j, l, r, w
        cdef Py_ssize_t n = self.vals.shape[1]
        cdef int tid
        cdef double c, t
        cdef double[:, ::1] v = self.vals
        cdef const double[::1] py_r
        self.last = None
        for i in range(self.token_ids.shape[0]):
            tid = self.token_ids[i]
            l, r, w = self.left[i], self.right[i], i
            if tid == 55:             # CACHED: never changes
                pass
            elif tid == 51:           # CONST
                c = C[self.extra_int[i]]
                for j in range(n): v[w, j] = c
            elif tid == 0:
                for j in range(n): v[w, j] = v[l, j] + v[r, j]
            elif tid == 1:
                for j in range(n): v[w, j] = v[l, j] - v[r, j]
            elif tid == 2:
                for j in range(n): v[w, j] = v[l, j] * v[r, j]
            elif tid == 3:
                for j in range(n): v[w, j] = v[l, j] / v[r, j]
            elif tid == 4:
                for j in range(n): v[w, j] = c_pow(v[l, j], v[r, j])
            elif tid == 25:           # u-
                for j in range(n): v[w, j] = -v[l, j]
            elif tid == 26:           # ^-1
                for j in range(n): v[w, j] = 1.0 / v[l, j]
            elif tid == 27:           # ^2
                for j in range(n): v[w, j] = v[l, j] * v[l, j]
            elif tid == 28:           # ^3
                for j in range(n): v[w, j] = v[l, j] * v[l, j] * v[l, j]
            elif tid == 29:           # ^4
                for j in range(n):
                    t = v[l, j] * v[l, j]
                    v[w, j] = t * t
            elif tid == 30:           # ^5
                for j in range(n):
                    t = v[l, j] * v[l, j]
                    v[w, j] = t * t * v[l, j]
            elif tid == -1:           # PYTHON; it gets copies, as it could write to its arguments
                args = [self.views[k].copy() for k in (l, r)[:self.arities[i]]]
                py_r = _python_result(self.python_ops[i](*args), n)
                for j in range(n): v[w, j] = py_r[j]
            else:
                _UFUNCS[tid](self.views[l], out=self.views[w])
        self.last = np.array(C)
        return self.views[len(self.views) - 1].copy()

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def jacobian(self, const double[::1] C):
        """Return the derivatives of the expression at ``C``, shape ``(n_constants, n_samples)``, as a new array.

        Uses the values kept by ``values`` if it was last called with the same ``C``.
        """
        cdef Py_ssize_t i, j, l, r, d, e
        cdef Py_ssize_t n = self.vals.shape[1]
        cdef int tid
        cdef double t
        cdef double[:, ::1] v = self.vals
        cdef double[:, ::1] a = self.adjoints
        cdef double[::1] q = self.scratch
        cdef const double[::1] py_l, py_r
        cdef double[:, ::1] J

        if self.last is None or not np.array_equal(self.last, C):
            self.values(C)
        result = np.zeros((self.n_constants, n))
        J = result
        i = self.token_ids.shape[0] - 1
        if self.slots[i] < 0:
            return result
        for j in range(n): a[self.slots[i], j] = 1.0

        for i in range(self.token_ids.shape[0] - 1, -1, -1):
            d = self.slots[i]
            if d < 0:
                continue
            if self.token_ids[i] == 51:
                r = self.rows[i]
                for j in range(n): J[r, j] += a[d, j]
                continue
            tid = self.derivative_ids[i]
            l, r = self.left[i], self.right[i]

            # An operand's adjoint: this one times the derivative by the operand. The left operand (or
            # the only one) takes over this one's slot d, so the right one's is computed first.
            if tid == -1:             # rules of custom symbols
                partials = self.partials[i]
                args = (self.views[l], self.views[r])[:self.arities[i]]
                if self.arities[i] == 2 and self.slots[r] >= 0:
                    e = self.slots[r]
                    if self.slots[l] >= 0:
                        py_l = partials[0](*args)
                    py_r = partials[1](*args)
                    for j in range(n): q[j] = a[d, j] * py_r[j]
                    if self.slots[l] >= 0:
                        for j in range(n): a[d, j] *= py_l[j]
                    for j in range(n): a[e, j] = q[j]
                else:
                    py_l = partials[0](*args)
                    for j in range(n): a[d, j] *= py_l[j]
            elif tid <= 4:
                e = self.slots[r]
                if e >= 0:
                    if tid == 0:
                        for j in range(n): a[e, j] = a[d, j]
                    elif tid == 1:
                        for j in range(n): a[e, j] = -a[d, j]
                    elif tid == 2:
                        for j in range(n): a[e, j] = a[d, j] * v[l, j]
                    elif tid == 3:
                        for j in range(n): a[e, j] = -a[d, j] * v[i, j] / v[r, j]
                    else:             # 0 ^ b is 0 for every b > 0, although ln(0) is not finite
                        for j in range(n):
                            if v[l, j] == 0 and v[r, j] > 0:
                                a[e, j] = 0.0
                            else:
                                a[e, j] = a[d, j] * v[i, j] * c_log(v[l, j])
                if self.slots[l] >= 0:
                    if tid == 2:
                        for j in range(n): a[d, j] *= v[r, j]
                    elif tid == 3:
                        for j in range(n): a[d, j] /= v[r, j]
                    elif tid == 4:
                        for j in range(n):
                            t = v[i, j] / v[l, j] if v[l, j] != 0 else c_pow(0.0, v[r, j] - 1.0)
                            a[d, j] *= v[r, j] * t
            elif tid == 10 or tid == 11 or tid == 20 or tid == 21:
                _DERIVATIVE_UFUNCS[tid](self.views[l], out=self.scratch)
                t = -1.0 if tid == 11 else 1.0
                for j in range(n): a[d, j] *= t * q[j]
            elif tid == 12:           # tan
                for j in range(n): a[d, j] *= 1.0 + v[i, j] * v[i, j]
            elif tid == 13:           # exp
                for j in range(n): a[d, j] *= v[i, j]
            elif tid == 14:           # sqrt
                for j in range(n): a[d, j] /= 2.0 * v[i, j]
            elif tid == 15:           # ln
                for j in range(n): a[d, j] /= v[l, j]
            elif tid == 16:           # log
                for j in range(n): a[d, j] /= v[l, j] * 2.302585092994046
            elif tid == 17:           # arcsin
                for j in range(n): a[d, j] /= c_sqrt(1.0 - v[l, j] * v[l, j])
            elif tid == 18:           # arccos
                for j in range(n): a[d, j] /= -c_sqrt(1.0 - v[l, j] * v[l, j])
            elif tid == 19:           # arctan
                for j in range(n): a[d, j] /= 1.0 + v[l, j] * v[l, j]
            elif tid == 22:           # tanh
                for j in range(n): a[d, j] *= 1.0 - v[i, j] * v[i, j]
            elif tid == 25:           # u-
                for j in range(n): a[d, j] = -a[d, j]
            elif tid == 26:           # ^-1
                for j in range(n): a[d, j] *= -v[i, j] * v[i, j]
            elif tid == 27:           # ^2
                for j in range(n): a[d, j] *= 2.0 * v[l, j]
            elif tid == 28:           # ^3
                for j in range(n): a[d, j] *= 3.0 * v[l, j] * v[l, j]
            elif tid == 29:           # ^4
                for j in range(n): a[d, j] *= 4.0 * v[l, j] * v[l, j] * v[l, j]
            else:                     # ^5
                for j in range(n):
                    t = v[l, j] * v[l, j]
                    a[d, j] *= 5.0 * t * t
        return result
