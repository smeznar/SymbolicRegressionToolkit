"""Tests for SRToolkit.utils.expression_compiler (compile_expr, compile_expr_rmse, CYTHON_AVAILABLE)
and the derivative tape (_compile_tape, _eval_cython.Tape).

Expected values come from the docstrings and from NumPy evaluated directly in the test (the
``python_str`` semantics of the default symbols). ``"stack_py"`` is always requested explicitly, so
the pure-Python evaluator runs even when the compiled extension exists.
"""

import importlib.machinery
import itertools
import json
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from strategies import labelled_infix_expressions

import SRToolkit.utils
from SRToolkit.utils import expression_compiler
from SRToolkit.utils.differentiation import differentiate
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_compiler import (
    CYTHON_AVAILABLE,
    _compile_tape,
    compile_expr,
    compile_expr_rmse,
)
from SRToolkit.utils.expression_tree import ExpressionParseError
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import FN_PREFIX, LEAF, OP_MULTIPLICATIVE

BACKENDS = ["stack", "stack_py", "codegen"]
CACHING_BACKENDS = ["stack", "stack_py"]
KINDS = ["compile_expr", "rmse", "rmse_X"]
REPO_ROOT = Path(__file__).resolve().parents[2]


def axis(*names):
    return [(name, (name,)) for name in names]


def grid(*axes):
    """Cartesian product of (id, values) axes as pytest.params, ids joined by '-'."""
    return [
        pytest.param(*sum((values for _, values in combo), ()), id="-".join(name for name, _ in combo))
        for combo in itertools.product(*axes)
    ]


def close(actual, expected):
    """Agreement up to rounding, with nan/inf in the same places and with the same sign."""
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-15, equal_nan=True)


def compiled(kind, expr, backend, X0=None, library=None):
    """Return g(X, C, y): compile_expr (y unused) or compile_expr_rmse, with X=X0 for the kinds ending in _X."""
    if kind.startswith("compile_expr"):
        f = compile_expr(expr, library, backend, X=X0 if kind == "compile_expr_X" else None)
        return lambda X, C, y: f(X, C)
    return compile_expr_rmse(expr, library, backend, X=X0 if kind == "rmse_X" else None)


def custom_library():
    """``+``, ``*``, 2 variables, plus var ``z`` (column 1), fn ``sinc``, op ``hyp``, lit ``tau``.

    The fn, op and lit read the library module alias ``m``, so names resolve in its namespace.
    """
    lib = SymbolLibrary(["+", "*"], 2, modules={"m": "numpy"})
    lib.add_symbol("z", "var", LEAF, "X[:, 1]")
    lib.add_symbol("sinc", "fn", FN_PREFIX, "m.sinc({})")
    lib.add_symbol("hyp", "op", OP_MULTIPLICATIVE, "m.hypot({}, {})")
    lib.add_symbol("tau", "lit", LEAF, "2 * m.pi")
    return lib


X_DATA = np.random.default_rng(0).uniform(0.5, 2.0, size=(6, 2))
Y_DATA = np.random.default_rng(1).normal(size=6)
C3 = np.array([1.5, -0.7, 2.3])

# (tokens, C, ref(X, C)); distinct C values, so a wrong parameter order changes the result.
FORMULA_CASES = [
    pytest.param(
        [
            "sin",
            "(",
            "X_0",
            ")",
            "*",
            "C",
            "+",
            "exp",
            "(",
            "X_1",
            ")",
            "/",
            "C_1",
            "-",
            "2",
            "*",
            "X_0",
            "^2",
            "*",
            "C",
        ],
        C3,
        lambda X, C: np.sin(X[:, 0]) * C[0] + np.exp(X[:, 1]) / C[1] - 2 * X[:, 0] ** 2 * C[2],
        id="const-free-subtrees",
    ),
    pytest.param(
        ["sin", "(", "X_0", ")", "+", "X_1", "*", "(", "pi", "-", "e", ")"],
        None,
        lambda X, C: np.sin(X[:, 0]) + X[:, 1] * (np.pi - np.e),
        id="constant-free",
    ),
    pytest.param(
        ["C", "+", "C_1", "*", "C"],
        C3,
        lambda X, C: np.full(X.shape[0], C[0] + C[1] * C[2]),
        id="constants-only",
    ),
    pytest.param(
        ["C_1", "*", "X_0", "+", "C_1", "*", "sin", "(", "X_1", ")", "+", "C"],
        C3[:2],
        lambda X, C: C[0] * X[:, 0] + C[0] * np.sin(X[:, 1]) + C[1],
        id="repeated-label",
    ),
    pytest.param(
        ["C", "*", "X_0", "+", "C_5", "*", "X_1", "+", "C"],
        C3,
        lambda X, C: C[0] * X[:, 0] + C[1] * X[:, 1] + C[2],
        id="bare-and-labelled",
    ),
]

# (token, NumPy reference, (low, high) of the ordinary-value domain)
UNARY = [
    ("u-", lambda x: -x, (-3, 3)),
    ("sqrt", np.sqrt, (0.1, 10)),
    ("sin", np.sin, (-3, 3)),
    ("cos", np.cos, (-3, 3)),
    ("exp", np.exp, (-3, 3)),
    ("tan", np.tan, (-1.5, 1.5)),
    ("arcsin", np.arcsin, (-0.99, 0.99)),
    ("arccos", np.arccos, (-0.99, 0.99)),
    ("arctan", np.arctan, (-3, 3)),
    ("sinh", np.sinh, (-3, 3)),
    ("cosh", np.cosh, (-3, 3)),
    ("tanh", np.tanh, (-3, 3)),
    ("floor", np.floor, (-3, 3)),
    ("ceil", np.ceil, (-3, 3)),
    ("ln", np.log, (0.1, 10)),
    ("log", np.log10, (0.1, 10)),
    ("^-1", lambda x: 1 / x, (0.1, 10)),
    ("^2", lambda x: x**2, (-3, 3)),
    ("^3", lambda x: x**3, (-3, 3)),
    ("^4", lambda x: x**4, (-3, 3)),
    ("^5", lambda x: x**5, (-3, 3)),
]
# (token, NumPy reference, domain of the left operand, domain of the right operand)
BINARY = [
    ("+", np.add, (-3, 3), (-3, 3)),
    ("-", np.subtract, (-3, 3), (-3, 3)),
    ("*", np.multiply, (-3, 3), (-3, 3)),
    ("/", np.divide, (-3, 3), (0.5, 3)),
    ("^", np.power, (0.1, 3), (-2, 2)),
]
SPECIAL_UNARY = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, 1000.0, 1e300])
SPECIAL_BINARY = [0.0, -0.0, 1.0, -1.0, 2.5, -2.5, np.inf, -np.inf, np.nan]
SPECIAL_GRID = np.array([[a, b] for a in SPECIAL_BINARY for b in SPECIAL_BINARY])


def unary_tokens(token):
    """``X_0 ^k`` for a postfix power, ``fn(X_0)`` otherwise."""
    return ["X_0", token] if token.startswith("^") else [token, "(", "X_0", ")"]


def ordinary_X(domains):
    rng = np.random.default_rng(2)
    if isinstance(domains[0], tuple):
        return np.column_stack([rng.uniform(lo, hi, size=20) for lo, hi in domains])
    return rng.uniform(domains[0], domains[1], size=(20, 1))


def symbol_cases():
    """Ordinary in-domain rows stacked on the special-value rows."""
    unary = [
        pytest.param(unary_tokens(tok), ref, np.vstack([ordinary_X(dom), SPECIAL_UNARY[:, None]]), id=tok)
        for tok, ref, dom in UNARY
    ]
    binary = [
        pytest.param(["X_0", tok, "X_1"], ref, np.vstack([ordinary_X((dom_a, dom_b)), SPECIAL_GRID]), id=tok)
        for tok, ref, dom_a, dom_b in BINARY
    ]
    return unary + binary


def numpy_ref(ref, X):
    with np.errstate(all="ignore"):
        return ref(X[:, 0]) if X.shape[1] == 1 else ref(X[:, 0], X[:, 1])


# Small Hypothesis expressions keep the tests fast; test_deep_expression_evaluates covers depth.
EXPRS = labelled_infix_expressions(max_leaves=8)
X_HYP = np.random.default_rng(3).uniform(-3, 3, size=(8, 2))
C_HYP = np.random.default_rng(4).uniform(-2, 2, size=8)
Y_HYP = np.random.default_rng(5).normal(size=8)


class TestCompileExpr:
    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(("tokens", "C", "ref"), FORMULA_CASES)
    def test_compile_expr_matches_numpy_formula(self, tokens, C, ref, backend):
        """C is read in parameter_labels order, one entry per label. (clause)"""
        close(compile_expr(tokens, backend=backend)(X_DATA, C), ref(X_DATA, C))

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(
        ("tokens", "expected"),
        [
            (["pi"], np.full(4, np.pi)),
            (["e"], np.full(4, np.e)),
            (["2.5"], np.full(4, 2.5)),
            (["C"], np.full(4, 1.5)),
            (["X_1"], X_DATA[:4, 1]),
            (["(", "-2", ")", "^2", "+", "1"], np.full(4, 5.0)),
        ],
        ids=["pi", "e", "literal", "C", "X_1", "numbers-only"],
    )
    def test_leaf_broadcasts_to_every_row(self, tokens, expected, backend):
        """A leaf or X-free expression gives one value per row. (clause)"""
        close(compile_expr(tokens, backend=backend)(X_DATA[:4], C3), expected)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(("tokens", "ref", "X"), symbol_cases())
    def test_builtin_symbol_matches_numpy(self, tokens, ref, X, backend):
        """Every built-in fn/op matches NumPy, nan/inf/0/-0 included. (clause)"""
        close(compile_expr(tokens, backend=backend)(X, None), numpy_ref(ref, X))

    @settings(max_examples=60)
    @given(tokens=EXPRS)
    def test_backends_agree_on_random_expressions(self, tokens):
        """All three backends give the same values on any expression. (clause)"""
        stack = compile_expr(tokens, backend="stack")(X_HYP, C_HYP)
        close(compile_expr(tokens, backend="stack_py")(X_HYP, C_HYP), stack)
        close(compile_expr(tokens, backend="codegen")(X_HYP, C_HYP), stack)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_expression_specs_are_ignored(self, backend):
        """A fixed constant's spec value is not used; C holds it. (clause)"""
        sl = SymbolLibrary.default_symbols(1)
        expr = Expression(["C", "*", "X_0", "+", "C_1"], sl, [Constant(label="C_1", value=5.0, fixed=True)])
        close(compile_expr(expr, backend=backend)(X_DATA, np.array([2.0, 3.0])), 2 * X_DATA[:, 0] + 3)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("kind", ["compile_expr", "rmse"])
    def test_library_defaults_to_expression_then_active(self, kind, backend):
        """No library: the Expression's own, else the active one. (clause)"""
        lib = custom_library()
        expected = X_DATA[:, 1] if kind == "compile_expr" else np.sqrt(np.mean((X_DATA[:, 1] - Y_DATA) ** 2))
        from_expr = compiled(kind, Expression(["z"], lib), backend)(X_DATA, None, Y_DATA)
        with lib:
            from_active = compiled(kind, ["z"], backend)(X_DATA, None, Y_DATA)
        close(from_expr, expected)
        close(from_active, expected)

    def test_default_backend_is_stack(self):
        """Both functions use the "stack" backend by default. (clause)"""
        lib = SymbolLibrary.default_symbols(1)
        lib.add_symbol("sin", "fn", FN_PREFIX, "np.cos({})", cython_id=SymbolLibrary.default_symbols()["sin"].cython_id)
        tokens, prediction = ["sin", "(", "X_0", ")"], np.sin(X_DATA[:, 0])
        close(compile_expr(tokens, lib)(X_DATA, None), prediction)
        close(compile_expr_rmse(tokens, lib)(X_DATA, None, Y_DATA), np.sqrt(np.mean((prediction - Y_DATA) ** 2)))

    @pytest.mark.parametrize(
        ("tokens", "X", "expected", "backend"),
        grid(
            [
                ("int64", (["X_0", "+", "1"], np.array([[1], [2], [3], [4]]), [2.0, 3.0, 4.0, 5.0])),
                ("int64-overflow", (["X_0", "^5"], np.array([[100000]]), [1e25])),
                ("float32-precision", (["X_0", "^2"], np.array([[4097.0]], dtype=np.float32), [16785409.0])),
                ("float64-view", (["X_0"], X_DATA, X_DATA[:, 0])),
            ],
            axis(*BACKENDS),
        ),
    )
    def test_returns_new_float64_array(self, tokens, X, expected, backend):
        """Returns a new float64 array, computed in float64. (clause)"""
        out = compile_expr(tokens, backend=backend)(X, None)
        assert out.dtype == np.float64
        assert not np.shares_memory(out, X)
        close(out, expected)

    @pytest.mark.parametrize(
        ("tokens", "expected", "backend"),
        grid(
            [
                ("big-power", (["2", "^", "1000", "*", "X_0"], 2.0**1000 * np.array([1.0, 4.0]))),
                ("division-by-zero", (["2", "/", "0"], [np.inf, np.inf])),
                ("negative-exponent", (["2", "^", "(", "0", "-", "1", ")"], [0.5, 0.5])),
                ("inverse-of-minus-zero", (["u-", "(", "0", ")", "^-1"], [-np.inf, -np.inf])),
            ],
            axis(*BACKENDS),
        ),
    )
    def test_numeric_literals_evaluate_as_float64(self, tokens, expected, backend):
        """Integer literals compute in float64 on every backend. (clause)"""
        out = compile_expr(tokens, backend=backend)(np.array([[1.0], [4.0]]), None)
        assert out.dtype == np.float64
        close(out, expected)

    @pytest.mark.parametrize(
        ("tokens", "X", "y", "kind", "backend"),
        grid(
            [
                (
                    "undefined-and-overflow",
                    (
                        ["ln", "(", "X_0", ")", "+", "exp", "(", "X_1", ")", "+", "X_0", "/", "X_1"]
                        + ["+", "sqrt", "(", "X_0", ")"],
                        np.array([[-1.0, 0.0], [1.0, 1000.0]]),
                        np.zeros(2),
                    ),
                ),
                ("ufunc-only", (["sqrt", "(", "X_0", ")"], np.array([[-1.0, 0.0]]), np.zeros(1))),
                ("empty-X", (["X_0", "+", "1"], np.empty((0, 2)), np.empty(0))),
                ("inf-residual", (["X_0"], np.array([[np.inf], [1.0]]), np.array([np.inf, 1.0]))),
                ("residual-overflow", (["X_0"], np.array([[1e200], [1.0]]), np.zeros(2))),
            ],
            axis(*KINDS),
            axis(*BACKENDS),
        ),
    )
    def test_no_floating_point_warnings(self, tokens, X, y, kind, backend):
        """Undefined, overflowing or empty input emits no warning. (clause)"""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compiled(kind, tokens, backend, X0=X)(X, None, y)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_custom_symbols_evaluate_on_every_backend(self, backend):
        """Custom var, fn, op and lit work, with and without precompute. (clause)"""
        tokens = ["sinc", "(", "z", ")", "hyp", "sinc", "(", "C", "*", "X_0", ")", "+", "tau"]
        lib, C = custom_library(), np.array([1.7])
        expected = np.hypot(np.sinc(X_DATA[:, 1]), np.sinc(1.7 * X_DATA[:, 0])) + 2 * np.pi
        rmse = np.sqrt(np.mean((expected - Y_DATA) ** 2))
        close(compile_expr(tokens, lib, backend)(X_DATA, C), expected)
        close(compile_expr_rmse(tokens, lib, backend, X=X_DATA)(X_DATA, C, Y_DATA), rmse)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(
        ("X", "expected"),
        [(np.array([[2.0]]), [3.0]), (np.empty((0, 1)), np.empty(0))],
        ids=["one-row", "empty"],
    )
    def test_compile_expr_single_and_empty_rows(self, X, expected, backend):
        """One row gives shape (1,); an empty X an empty float64 array. (boundary)"""
        out = compile_expr(["X_0", "+", "1"], backend=backend)(X, None)
        assert out.shape == (X.shape[0],) and out.dtype == np.float64
        close(out, expected)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("kind", KINDS)
    def test_inputs_not_mutated(self, kind, backend):
        """X, C and y are left unchanged by compiling and calling. (implied)"""
        X, C, y = X_DATA.copy(), np.array([0.5]), Y_DATA.copy()
        g = compiled(kind, ["X_0", "/", "C", "+", "sin", "(", "X_1", ")"], backend, X0=X)
        g(X, C, y)
        np.testing.assert_array_equal(X, X_DATA)
        np.testing.assert_array_equal(C, [0.5])
        np.testing.assert_array_equal(y, Y_DATA)

    @pytest.mark.parametrize(
        ("read_only", "backend"),
        grid(
            [("X", ("X",)), ("C", ("C",)), ("y", ("y",)), ("compile-time-X", ("X0",))],
            axis(*BACKENDS),
        ),
    )
    def test_read_only_inputs_are_accepted(self, read_only, backend):
        """Read-only X, C, y or compile-time X evaluate normally. (implied)"""
        arrays = {"X": X_DATA.copy(), "C": np.array([0.8]), "y": Y_DATA.copy(), "X0": X_DATA.copy()}
        arrays[read_only].flags.writeable = False
        tokens = ["C", "*", "X_0", "+", "sin", "(", "X_1", ")"]
        f = compile_expr_rmse(tokens, backend=backend, X=arrays["X0"] if read_only == "X0" else None)
        expected = np.sqrt(np.mean((0.8 * X_DATA[:, 0] + np.sin(X_DATA[:, 1]) - Y_DATA) ** 2))
        close(f(arrays["X"], arrays["C"], arrays["y"]), expected)

    @pytest.mark.slow
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_deep_expression_evaluates(self, backend):
        """A 300-term nested sum evaluates; there is no depth limit. (implied)"""
        script = (
            "import numpy as np\n"
            "from SRToolkit.utils.expression_compiler import compile_expr, compile_expr_rmse\n"
            "tokens = ['X_0', '+', '('] * 299 + ['C', '*', 'X_0'] + [')'] * 299\n"
            "X, C = np.array([[1.0], [2.0]]), np.array([1.0])\n"
            f"out = compile_expr(tokens, backend={backend!r})(X, C)\n"
            f"rmse = compile_expr_rmse(tokens, backend={backend!r}, X=X)(X, C, np.array([300.0, 600.0]))\n"
            "import json; print(json.dumps([out.tolist(), float(rmse)]))\n"
        )
        run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=REPO_ROOT)
        assert run.returncode == 0, run.stderr[-2000:]
        assert json.loads(run.stdout) == [[300.0, 600.0], 0.0]

    @pytest.mark.parametrize(
        ("X", "C", "match", "kind", "backend"),
        grid(
            [
                ("X-1d", (X_DATA[:, 0], np.array([1.0, 2.0]), r"\bX\b")),
                ("X-too-narrow", (X_DATA[:, :1], np.array([1.0, 2.0]), r"\bX\b")),
                ("C-too-short", (X_DATA, np.array([]), r"\bC\b")),
                ("C-none", (X_DATA, None, r"\bC\b")),
                ("C-2d", (X_DATA, np.array([[1.0], [2.0]]), r"\bC\b")),
                ("C-scalar", (X_DATA, 2.0, r"\bC\b")),
            ],
            axis(*KINDS),
            axis(*BACKENDS),
        ),
    )
    def test_call_rejects_bad_X_or_C(self, X, C, match, kind, backend):
        """f raises ValueError for a bad X (not 2-D, too narrow) or C. (clause)"""
        g = compiled(kind, ["C", "*", "X_0", "+", "X_1"], backend, X0=X_DATA)
        with pytest.raises(ValueError, match=match):
            g(X, C, Y_DATA)

    @pytest.mark.parametrize("fn", [compile_expr, compile_expr_rmse], ids=["compile_expr", "rmse"])
    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"expr": "X_0+1"}, TypeError, "expr"),
            ({"expr": ["X_0", "+"]}, ExpressionParseError, None),
            ({"expr": ["X_0"], "backend": "numba"}, ValueError, "backend"),
        ],
        ids=["expr-string", "malformed", "unknown-backend"],
    )
    def test_compile_rejects_invalid_arguments(self, fn, kwargs, error, match):
        """Bad expr type, malformed tokens or unknown backend raise. (clause)"""
        with pytest.raises(error, match=match):
            fn(**kwargs)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("kind", ["compile_expr", "rmse"])
    @pytest.mark.parametrize(
        "python_str",
        ["np.sqrt(X[:, 1])", "X[:, -1]"],
        ids=["expression", "negative-k"],
    )
    def test_custom_variable_must_read_one_column(self, python_str, kind, backend):
        """A var whose python_str is not 'X[:, k]', k >= 0, raises. (clause)"""
        lib = SymbolLibrary.default_symbols(2)
        lib.add_symbol("z", "var", LEAF, python_str)
        with pytest.raises(ValueError, match=r"\bz\b"):
            compiled(kind, ["z"], backend, library=lib)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(
        ("tokens", "C", "expected"),
        [
            (["X_0", "+", "1"], None, X_DATA[:, 0] + 1),
            (["X_0", "+", "1"], np.array([]), X_DATA[:, 0] + 1),
            (["C", "*", "X_0"], np.array([2.0, 9.0, 9.0]), 2 * X_DATA[:, 0]),
            (["C", "*", "X_0", "+", "C_1"], [2, 3], 2 * X_DATA[:, 0] + 3),
        ],
        ids=["none", "empty", "extra-values", "int-list"],
    )
    def test_C_none_empty_extra_or_list(self, tokens, C, expected, backend):
        """C: None/empty if constant-free, extras ignored, int list ok. (detail)"""
        close(compile_expr(tokens, backend=backend)(X_DATA, C), expected)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_scalar_custom_constant_fills_every_row(self, backend):
        """A custom constant "C[{}]" alone gives one value per row. (detail)"""
        lib = SymbolLibrary(["+"], 1, const_symbol=None)
        lib.add_symbol("k", "const", LEAF, "C[{}]")
        out = compile_expr(["k"], lib, backend)(X_DATA[:3], [4.0])
        assert out.shape == (3,)
        close(out, [4.0, 4.0, 4.0])

    @pytest.mark.parametrize(
        "evaluate",
        [
            pytest.param(lambda expr: compile_expr(expr, backend="stack")(X_DATA, [1.0]), id="compile_expr"),
            pytest.param(
                lambda expr: _compile_tape(expr, X_DATA, [], "stack").values(np.array([1.0])),
                id="tape",
                marks=pytest.mark.skipif(not CYTHON_AVAILABLE, reason="only the Cython tape promises an error"),
            ),
        ],
    )
    def test_custom_symbol_of_wrong_length_raises_in_stack(self, evaluate):
        """A custom fn returning too few values raises, never reads past them. (detail)"""
        lib = SymbolLibrary.default_symbols(1)
        lib.add_symbol("head", "fn", FN_PREFIX, "{}[:2]")
        with pytest.raises(ValueError, match="element-wise"):
            evaluate(Expression("head ( C * X_0 )".split(), lib))

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_explicit_library_overrides_expression_library(self, backend):
        """An explicit symbol_library wins over the Expression's own. (detail)"""
        own, explicit = SymbolLibrary.default_symbols(2), SymbolLibrary.default_symbols(2)
        own.add_symbol("z", "var", LEAF, "X[:, 0]")
        explicit.add_symbol("z", "var", LEAF, "X[:, 1]")
        close(compile_expr(Expression(["z"], own), explicit, backend)(X_DATA, None), X_DATA[:, 1])

    @pytest.mark.parametrize(("backend", "ref"), [("stack", np.sin), ("stack_py", np.sin), ("codegen", np.cos)])
    def test_cython_id_overrides_python_str_in_stack_backends(self, backend, ref):
        """Stack backends run the cython_id op; codegen the python_str. (detail)"""
        lib = SymbolLibrary.default_symbols(1)
        lib.add_symbol("sin", "fn", FN_PREFIX, "np.cos({})", cython_id=SymbolLibrary.default_symbols()["sin"].cython_id)
        close(compile_expr(["sin", "(", "X_0", ")"], lib, backend)(X_DATA, None), ref(X_DATA[:, 0]))

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_power_of_minus_inf_follows_c_pow(self, backend):
        """Decided: ^ follows C pow, so (-inf)^0.5 is inf. (detail)"""
        out = compile_expr(["X_0", "^", "0.5"], backend=backend)(np.array([[-np.inf], [4.0]]), None)
        close(out, [np.inf, 2.0])

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(
        ("symbol_type", "precedence", "python_str", "cython_id", "tokens"),
        [
            ("fn", FN_PREFIX, "np.sin({})", 0, ["g", "(", "X_0", ")"]),
            ("fn", FN_PREFIX, "np.sin({})", 31, ["g", "(", "X_0", ")"]),
            ("op", OP_MULTIPLICATIVE, "np.hypot({}, {})", 10, ["X_0", "g", "X_0"]),
        ],
        ids=["fn-with-op-id", "fn-unknown-id", "op-with-fn-id"],
    )
    def test_invalid_cython_id_is_rejected_at_compile_time(
        self, symbol_type, precedence, python_str, cython_id, tokens, backend
    ):
        """Decided: an invalid cython_id raises ValueError naming it. (detail)"""
        lib = SymbolLibrary.default_symbols(1)
        lib.add_symbol("g", symbol_type, precedence, python_str, cython_id=cython_id)
        with pytest.raises(ValueError, match=r"\bg\b"):
            compile_expr(tokens, lib, backend)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(
        ("tokens", "expected"),
        [
            (["X_0", "*", "(", "-2", ")", "^2"], [4.0, 12.0, 20.0]),
            (["X_0", "*", "(", "-2", ")", "^-1"], [-0.5, -1.5, -2.5]),
            (["X_0", "*", "sq", "(", "-2", ")"], [4.0, 12.0, 20.0]),
        ],
        ids=["power-2", "power-minus-1", "sq-template"],
    )
    def test_negative_literal_keeps_its_sign(self, tokens, expected, backend):
        """A negative literal keeps its sign under a tight template. (regression)"""
        lib = SymbolLibrary.default_symbols(1)
        lib.add_symbol("sq", "fn", FN_PREFIX, "{0}**2")  # binds tighter than unary minus
        close(compile_expr(tokens, lib, backend)(np.array([[1.0], [3.0], [5.0]]), None), expected)


class TestPrecomputedPartsStayIntact:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_changing_a_result_does_not_change_later_ones(self, backend):
        """With X, a constant-free expression gives a new array per call. (regression)"""
        f = compile_expr(["X_0", "+", "1"], backend=backend, X=np.ones((2, 1)))
        f(np.ones((2, 1)), None)[:] = 99.0
        np.testing.assert_array_equal(f(np.ones((2, 1)), None), [2.0, 2.0])

    @pytest.mark.parametrize(
        ("tokens", "precompute", "expected", "backend"),
        grid([("precomputed", ("( X_0 + 1 ) times C", True, 4.0))], axis(*BACKENDS))
        + grid([("callers-X", ("X_0 times C", False, 2.0))], axis(*CACHING_BACKENDS)),
    )
    def test_a_symbol_that_writes_to_its_argument(self, tokens, precompute, expected, backend):
        """Such a symbol changes neither precomputed parts nor X. (regression)"""
        library = SymbolLibrary.default_symbols(1)
        library.add_symbol("times", "op", OP_MULTIPLICATIVE, "np.multiply({0}, {1}, out={0})")
        X = np.ones((2, 1))
        f = compile_expr(tokens.split(), library, backend, X=X if precompute else None)
        rmse = compile_expr_rmse(tokens.split(), library, backend, X=X if precompute else None)
        for _ in range(2):
            np.testing.assert_array_equal(f(X, [2.0]), [expected, expected])
            assert rmse(X, [2.0], np.zeros(2)) == expected
        np.testing.assert_array_equal(X, np.ones((2, 1)))


class TestCompileExprRmse:
    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("kind", ["rmse", "rmse_X"])
    @pytest.mark.parametrize(("tokens", "C", "ref"), FORMULA_CASES)
    def test_rmse_matches_numpy_formula(self, tokens, C, ref, kind, backend):
        """f is sqrt(mean((prediction - y)**2)), C in label order. (clause)"""
        expected = np.sqrt(np.mean((ref(X_DATA, C) - Y_DATA) ** 2))
        close(compiled(kind, tokens, backend, X0=X_DATA)(X_DATA, C, Y_DATA), expected)

    @settings(max_examples=60)
    @given(tokens=EXPRS, backend=st.sampled_from(CACHING_BACKENDS))
    def test_precompute_equals_no_precompute(self, tokens, backend):
        """X at compile time, or a Tape, gives the same values and RMSE. (clause)"""
        values = compile_expr(tokens, backend=backend)(X_HYP, C_HYP)
        np.testing.assert_array_equal(compile_expr(tokens, backend=backend, X=X_HYP)(X_HYP, C_HYP), values)
        with np.errstate(all="ignore"):
            tape_values = _compile_tape(Expression(tokens), X_HYP, [], backend).values(C_HYP)
        np.testing.assert_array_equal(tape_values, values)
        plain = compile_expr_rmse(tokens, backend=backend)(X_HYP, C_HYP, Y_HYP)
        close(compile_expr_rmse(tokens, backend=backend, X=X_HYP)(X_HYP, C_HYP, Y_HYP), plain)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_reused_arrays_are_read_and_checked_again(self, backend):
        """Arrays changed in place between calls are re-read and rechecked. (implied)"""
        f = compile_expr_rmse(["C", "*", "X_0", "+", "X_1"], backend=backend)
        X, y, C = X_DATA.copy(), Y_DATA.copy(), [1.0]
        f(X, C, y)
        X *= 2
        y[0] = 5.0
        close(f(X, C, y), np.sqrt(np.mean((X[:, 0] + X[:, 1] - y) ** 2)))
        close(f(np.asfortranarray(X), C, y), np.sqrt(np.mean((X[:, 0] + X[:, 1] - y) ** 2)))  # same shape, new array
        X.shape = (12, 1)  # same object, now too narrow
        with pytest.raises(ValueError, match=r"\bX\b"):
            f(X, C, y)
        with pytest.raises(ValueError, match=r"\by\b"):
            f(X_DATA[:3], C, y)

    @pytest.mark.parametrize("kind", ["compile_expr", "rmse"])
    @pytest.mark.parametrize("backend", CACHING_BACKENDS)
    def test_precompute_evaluates_constant_free_parts_once(self, backend, kind, monkeypatch):
        """With X, C-free parts are evaluated once, not on every call. (clause)"""
        calls = []
        counter = types.ModuleType("srtoolkit_test_counter")
        counter.sin = lambda x: calls.append(1) or np.sin(x)
        monkeypatch.setitem(sys.modules, "srtoolkit_test_counter", counter)
        lib = SymbolLibrary(["+", "*"], 1, modules={"counter": "srtoolkit_test_counter"})
        lib.add_symbol("csin", "fn", FN_PREFIX, "counter.sin({})")
        tokens = ["csin", "(", "X_0", ")", "*", "C"]
        for suffix, expected_calls in [("", 3), ("_X", 1)]:
            calls.clear()
            f = compiled(kind + suffix, tokens, backend, X0=X_DATA, library=lib)
            for C in ([1.0], [2.0], [3.0]):
                values = np.sin(X_DATA[:, 0]) * C[0]
                expected = values if kind == "compile_expr" else np.sqrt(np.mean((values - Y_DATA) ** 2))
                close(f(X_DATA, C, Y_DATA), expected)
            assert len(calls) == expected_calls

    @pytest.mark.parametrize("backend", CACHING_BACKENDS)
    @pytest.mark.parametrize("kind", ["rmse", "rmse_X"])
    @pytest.mark.parametrize(
        "tokens",
        [
            ["(", "sin", "(", "X_0", ")", "-", "C", ")", "*", "(", "X_1", "^2", "/", "C_1", ")"],
            ["X_0", "-", "C"],
        ],
        ids=["mixed", "small"],
    )
    def test_repeated_calls_give_same_result(self, tokens, kind, backend):
        """Calls with varying C do not disturb later calls. (implied)"""
        C1, C2 = np.array([0.3, 1.2]), np.array([-1.1, 0.4])
        f = compiled(kind, tokens, backend, X0=X_DATA)
        first, second, third = f(X_DATA, C1, Y_DATA), f(X_DATA, C2, Y_DATA), f(X_DATA, C1, Y_DATA)
        assert first == third
        assert second == compiled(kind, tokens, backend, X0=X_DATA)(X_DATA, C2, Y_DATA)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("kind", ["rmse", "rmse_X"])
    @pytest.mark.parametrize(
        ("tokens", "X", "C", "y", "expected"),
        [
            (["ln", "(", "X_0", ")"], np.array([[1.0], [-1.0]]), None, np.zeros(2), np.nan),
            (["exp", "(", "C", "*", "X_0", ")"], np.array([[1.0], [2.0]]), np.array([1000.0]), np.zeros(2), np.inf),
            (["X_0"], np.array([[1.0], [2.0]]), None, np.array([0.0, np.nan]), np.nan),
            (["X_0"], np.array([[1.0], [2.0]]), None, np.array([0.0, np.inf]), np.inf),
        ],
        ids=["nan-prediction", "overflow", "nan-target", "inf-target"],
    )
    def test_rmse_nan_and_overflow(self, tokens, X, C, y, expected, kind, backend):
        """nan if a prediction or target is nan; inf on overflow. (clause)"""
        close(compiled(kind, tokens, backend, X0=X)(X, C, y), expected)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_rmse_returns_python_float(self, backend):
        """Int X, C, y and compile-time X give the plain float 0.0. (clause)"""
        X = np.array([[1], [2], [3]])
        r = compile_expr_rmse(["C", "*", "X_0", "+", "1"], backend=backend, X=X)(X, np.array([1]), np.array([2, 3, 4]))
        assert type(r) is float and r == 0.0

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_rmse_accepts_lists_for_C_and_y(self, backend):
        """C and y may be Python lists of ints. (detail)"""
        r = compile_expr_rmse(["C", "*", "X_0"], backend=backend)(np.array([[1.0], [2.0]]), [2], [2, 5])
        assert r == pytest.approx(np.sqrt(0.5), rel=1e-12)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize(
        ("X", "y", "expected"),
        [(np.array([[2.0]]), np.array([5.0]), 3.0), (np.empty((0, 1)), np.empty(0), np.nan)],
        ids=["one-row", "empty"],
    )
    def test_rmse_single_and_empty_rows(self, X, y, expected, backend):
        """One row gives |prediction - y|; an empty X gives nan. (boundary)"""
        close(compile_expr_rmse(["X_0"], backend=backend)(X, None, y), expected)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("kind", ["rmse", "rmse_X"])
    @pytest.mark.parametrize("y", [Y_DATA[:5], np.append(Y_DATA, 0.0), Y_DATA[:, None]], ids=["short", "long", "2d"])
    def test_rmse_rejects_bad_y(self, y, kind, backend):
        """f raises ValueError unless y has shape (n_samples,). (clause)"""
        f = compiled(kind, ["sin", "(", "X_0", ")", "*", "C"], backend, X0=X_DATA)
        with pytest.raises(ValueError, match=r"\by\b"):
            f(X_DATA, np.array([1.0]), y)

    @pytest.mark.parametrize("kind", ["compile_expr_X", "rmse_X"])
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_rejects_X_with_other_row_count(self, backend, kind):
        """f raises ValueError for X with other rows than the compile X. (clause)"""
        f = compiled(kind, ["sin", "(", "X_0", ")", "*", "C"], backend, X0=X_DATA[:5])
        with pytest.raises(ValueError, match=r"\bX\b"):
            f(X_DATA[:3], np.array([1.0]), Y_DATA[:3])

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.parametrize("X0", [X_DATA[:3, 0], X_DATA[:3, :1]], ids=["1d", "too-narrow"])
    @pytest.mark.parametrize("kind", ["compile_expr_X", "rmse_X"])
    def test_rejects_invalid_compile_time_X(self, kind, X0, backend):
        """A non-2-D or too narrow compile-time X raises ValueError. (clause)"""
        with pytest.raises(ValueError, match=r"\bX\b"):
            compiled(kind, ["C", "*", "X_1"], backend, X0=X0)

    @pytest.mark.parametrize("kind", KINDS)
    def test_stack_py_never_uses_compiled_extension(self, kind, monkeypatch):
        """stack_py, precompute included, never calls the shared evaluator. (detail)"""

        def compiled_evaluator_called(*args, **kwargs):
            raise AssertionError("stack_py called the shared (compiled) evaluator")

        real = expression_compiler._eval
        stub = types.SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("__")})
        stub.execute = stub.execute_error = compiled_evaluator_called
        monkeypatch.setattr(expression_compiler, "_eval", stub)
        tokens = ["sin", "(", "X_0", ")", "*", "C", "+", "X_1"]
        prediction = np.sin(X_DATA[:, 0]) * 0.8 + X_DATA[:, 1]
        expected = prediction if kind == "compile_expr" else np.sqrt(np.mean((prediction - Y_DATA) ** 2))
        close(compiled(kind, tokens, "stack_py", X0=X_DATA)(X_DATA, np.array([0.8]), Y_DATA), expected)


EVALUATORS = {"stack": expression_compiler._eval, "stack_py": expression_compiler._eval_py}

# f = N / D with N = C_0*X_0 - C_1 and D = C_2 - C_0*C_3, on X_0 = [1, 3]. C_0 occurs twice.
# By C_0: X_0/D + C_3*N/D^2; by C_1: -1/D; by C_2: -N/D^2; by C_3: C_0*N/D^2.
QUOTIENT = "( C_0 * X_0 - C_1 ) / ( C_2 - C_0 * C_3 )".split()
X_Q = np.array([[1.0], [3.0]])
C_A = [2.0, 1.0, 8.0, 3.0]  # N = [1, 5], D = 2
F_A = [0.5, 2.5]
DF_A = np.array([[1.25, 5.25], [-0.5, -0.5], [-0.25, -1.25], [0.5, 2.5]])  # row k: by C_k
C_B = [1.0, 2.0, 5.0, 1.0]  # N = [-1, 1], D = 4
F_B = [-0.25, 0.25]
DF_B = np.array([[0.1875, 0.8125], [-0.25, -0.25], [0.0625, -0.0625], [-0.0625, 0.0625]])


@st.composite
def polynomials_with_free(draw):
    """Bracketed ``+ - *`` tokens with at least one constant, and some of its constants in any order."""
    leaves = st.sampled_from(["X_0", "X_1", "C_0", "C_1", "C_2", "2"]).map(lambda leaf: [leaf])
    trees = st.recursive(
        leaves,
        lambda sub: st.tuples(sub, st.sampled_from("+-*"), sub).map(lambda t: ["(", *t[0], t[1], *t[2], ")"]),
        max_leaves=8,
    )
    tokens = draw(trees.filter(lambda t: any(token.startswith("C") for token in t)))
    labels = sorted({token for token in tokens if token.startswith("C")})
    return tokens, draw(st.lists(st.sampled_from(labels), min_size=1, unique=True))


@pytest.mark.parametrize("backend", CACHING_BACKENDS)
class TestTape:
    """``Tape`` and ``_compile_tape``: ``"stack"`` is the Cython class, ``"stack_py"`` its Python mirror."""

    @pytest.mark.parametrize(
        ("rows", "slots", "by"),
        [
            ([0, 0, 0, 1, 0, 2, 0, 3, 0, 0, 0], [0, -1, 0, 1, 0, 1, 2, 3, 2, 1, 0], [0, 1, 2, 3]),
            ([1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], [0, -1, 0, -1, 0, -1, 1, 2, 1, 1, 0], [3, 0]),
        ],
        ids=["all-free", "two-free"],
    )
    def test_hand_built_tape(self, rows, slots, by, backend):
        """A Tape built from its documented arrays gives values and rows. (clause)"""
        ev = EVALUATORS[backend]
        # 0 C_0, 1 X_0, 2 *, 3 C_1, 4 -, 5 C_2, 6 C_0, 7 C_3, 8 *, 9 -, 10 /
        ids = [ev.CONST, ev.CACHED, ev.MUL, ev.CONST, ev.SUB, ev.CONST, ev.CONST, ev.CONST, ev.MUL, ev.SUB, ev.DIV]
        tape = ev.Tape(
            np.array(ids, dtype=np.int32),
            np.array([0, 0, 2, 0, 2, 0, 0, 0, 2, 2, 2], dtype=np.int32),  # arities
            np.array([0, 0, 0, 1, 0, 2, 0, 3, 0, 0, 0], dtype=np.int32),  # extra_int: k of C_k
            [None, X_Q[:, 0].copy()] + [None] * 9,  # python_ops
            np.array([0, 0, 0, 0, 2, 0, 0, 0, 6, 5, 4], dtype=np.int32),  # left
            np.array([0, 0, 1, 0, 3, 0, 0, 0, 7, 8, 9], dtype=np.int32),  # right
            np.array(ids, dtype=np.int32),  # derivative_ids
            [None] * 11,  # partials
            np.array(rows, dtype=np.int32),
            np.array(slots, dtype=np.int32),
            len(by),
            2,
        )
        np.testing.assert_array_equal(tape.values(np.array(C_A)), F_A)
        np.testing.assert_array_equal(tape.jacobian(np.array(C_A)), DF_A[by])

    def test_jacobian_belongs_to_the_given_C(self, backend):
        """Row k is by free[k], at the C given, in a new array each time. (clause)"""
        tape, C = _compile_tape(Expression(QUOTIENT), X_Q, [3, 0, 2], backend), np.array(C_A)
        first, again, values = tape.jacobian(C), tape.jacobian(C), tape.values(C)
        C[:] = C_B  # the same array, changed in place
        np.testing.assert_array_equal(tape.jacobian(C), DF_B[[3, 0, 2]])
        latest = tape.values(C)
        np.testing.assert_array_equal(latest, F_B)
        latest[:] = 0  # the caller's copy: the tape keeps its own values
        np.testing.assert_array_equal(tape.jacobian(C), DF_B[[3, 0, 2]])
        np.testing.assert_array_equal(first, DF_A[[3, 0, 2]])
        np.testing.assert_array_equal(again, DF_A[[3, 0, 2]])
        np.testing.assert_array_equal(values, F_A)

    @settings(max_examples=60)
    @given(case=polynomials_with_free())
    def test_jacobian_of_random_polynomials(self, case, backend):
        """Any tree and any choice of free give the symbolic derivative. (clause)"""
        tokens, free = case
        expr = Expression(tokens)
        X, C = np.array([[1.0, -2.0], [3.0, 2.0], [-1.0, 0.0]]), {"C_0": 2.0, "C_1": -3.0, "C_2": 5.0}
        # Small integers stay exact in float64, so the rows are equal, not just close.
        tape = _compile_tape(expr, X, [expr.parameter_labels.index(label) for label in free], backend)
        expected = [compile_expr(d)(X, [C[label] for label in d.parameter_labels]) for d in differentiate(expr, free)]
        np.testing.assert_array_equal(tape.jacobian(np.array([C[label] for label in expr.parameter_labels])), expected)

    @pytest.mark.parametrize(
        ("operation", "expected"),
        [
            ("u- ( C_0 )", -3.0),  # 3 * -1
            ("C_0 ^-1", -0.75),  # 3 * -1/(-2)^2
            ("C_0 ^2", -12.0),  # 3 * 2*(-2)
            ("C_0 ^3", 36.0),  # 3 * 3*(-2)^2
            ("C_0 ^4", -96.0),  # 3 * 4*(-2)^3
            ("C_0 ^5", 240.0),  # 3 * 5*(-2)^4
            ("C_0 ^ 2", -12.0),  # 3 * 2*(-2)
            ("5 - C_0", -3.0),  # 3 * -1
            ("5 / C_0", -3.75),  # 3 * -5/(-2)^2
            ("2 ^ C_0", 0.75 * np.log(2)),  # 3 * 2^-2 * ln(2)
        ],
        ids=["u-", "^-1", "^2", "^3", "^4", "^5", "base-of-^", "right-of-minus", "divisor", "exponent-of-^"],
    )
    def test_builtin_derivative_at_negative_operand(self, operation, expected, backend):
        """C_1 * op(C_0) by C_0 at C_0 = -2, C_1 = 3 has the right sign. (implied)"""
        expr = Expression(f"C_1 * ( {operation} )".split())  # C_1 comes first, so C_0 has index 1
        close(_compile_tape(expr, X_Q, [1], backend).jacobian(np.array([3.0, -2.0])), [[expected, expected]])

    @pytest.mark.parametrize(
        ("tokens", "X", "free", "C", "values", "jacobian"),
        [
            ("C_0", X_Q, [0], [4.0], [4.0, 4.0], np.ones((1, 2))),  # d C_0 / d C_0 = 1
            ("X_0 + 1", X_Q, [], [], [2.0, 4.0], np.empty((0, 2))),
            ("C_0 * X_0", np.empty((0, 1)), [0], [4.0], np.empty(0), np.empty((1, 0))),
        ],
        ids=["only-constant", "nothing-free", "no-rows"],
    )
    def test_smallest_tapes(self, tokens, X, free, C, values, jacobian, backend):
        """The Jacobian is (n_constants, n_samples), also with 0 of either. (boundary)"""
        tape = _compile_tape(Expression(tokens.split()), X, free, backend)
        np.testing.assert_array_equal(tape.values(np.array(C)), values)
        result = tape.jacobian(np.array(C))
        assert result.shape == jacobian.shape
        np.testing.assert_array_equal(result, jacobian)

    @pytest.mark.parametrize(
        ("tokens", "C", "values", "jacobian"),
        [
            # On X_0 = [1, 3]: 2*X_0*3; by C_0: X_0*3, by C_1: 2*X_0
            ("( C_0 * X_0 ) times C_1", [2.0, 3.0], [6.0, 18.0], [[3.0, 9.0], [2.0, 6.0]]),
            # (X_0 + 1)*2; by C_0: X_0 + 1
            ("( X_0 + 1 ) times C_0", [2.0], [4.0, 8.0], [[2.0, 4.0]]),
        ],
        ids=["constants-both-sides", "precomputed-left"],
    )
    def test_custom_symbol_leaves_kept_values_intact(self, tokens, C, values, jacobian, backend):
        """A symbol writing to its argument does not corrupt the tape. (regression)"""
        lib = SymbolLibrary.default_symbols(1)
        rule = "{1} * d{0} + {0} * d{1}".split()  # its derivatives are the operands themselves
        python_str = "np.multiply({0}, {1}, out={0})"
        lib.add_symbol("times", "op", OP_MULTIPLICATIVE, python_str, extras={"derivative": rule})
        tape, C = _compile_tape(Expression(tokens.split(), lib), X_Q, list(range(len(C))), backend), np.array(C)
        for _ in range(2):
            np.testing.assert_array_equal(tape.values(C), values)
            np.testing.assert_array_equal(tape.jacobian(C), jacobian)


FALLBACK_SCRIPT = r"""
import importlib.abc, importlib.util, json, sys, warnings

class ServePurePython(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "SRToolkit.utils._eval_cython":
            return importlib.util.spec_from_file_location(name, sys.argv[1])
        return None

sys.meta_path.insert(0, ServePurePython())
warnings.simplefilter("always")
import numpy as np

def runtime_warnings(action):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = action()
    return result, sum(issubclass(w.category, RuntimeWarning) for w in caught)

ec, on_import = runtime_warnings(lambda: __import__("SRToolkit.utils.expression_compiler", fromlist=["x"]))
X, C, tokens = np.array([[1.0], [2.0], [3.0]]), np.array([2.0]), ["C", "*", "X_0", "+", "1"]
_, other_backends = runtime_warnings(
    lambda: (ec.compile_expr(tokens, backend="codegen"), ec.compile_expr(tokens, backend="stack_py"))
)
f, first_stack = runtime_warnings(lambda: ec.compile_expr(tokens))
_, later_stack = runtime_warnings(lambda: (ec.compile_expr(tokens), ec.compile_expr_rmse(tokens)))
print(json.dumps({
    "available": ec.CYTHON_AVAILABLE, "on_import": on_import, "other_backends": other_backends,
    "first_stack": first_stack, "later_stack": later_stack, "values": f(X, C).tolist(),
}))
"""


class TestCythonAvailable:
    def test_cython_available_matches_built_extension(self):
        """CYTHON_AVAILABLE is True exactly when the extension is built. (clause)"""
        utils_dir = Path(SRToolkit.utils.__file__).parent
        built = any((utils_dir / f"_eval_cython{s}").exists() for s in importlib.machinery.EXTENSION_SUFFIXES)
        assert CYTHON_AVAILABLE is built

    @pytest.mark.slow
    def test_fallback_warns_once_on_first_stack_compile(self):
        """No extension: one RuntimeWarning, on the first stack compile. (clause)"""
        py_evaluator = Path(SRToolkit.utils.__file__).parent / "_eval_cython.py"
        run = subprocess.run(
            [sys.executable, "-c", FALLBACK_SCRIPT, str(py_evaluator)],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        )
        assert run.returncode == 0, run.stderr[-2000:]
        assert json.loads(run.stdout) == {
            "available": False,
            "on_import": 0,
            "other_backends": 0,
            "first_stack": 1,
            "later_stack": 0,
            "values": [3.0, 5.0, 7.0],
        }
