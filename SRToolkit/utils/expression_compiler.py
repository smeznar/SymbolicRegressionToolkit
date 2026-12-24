"""Compile expressions into vectorised callables.

- [compile_expr][SRToolkit.utils.expression_compiler.compile_expr] returns ``f(X, C)``, the value
  of the expression on every row of ``X``.
- [compile_expr_rmse][SRToolkit.utils.expression_compiler.compile_expr_rmse] returns ``f(X, C, y)``,
  the RMSE of those values against ``y``: the objective minimised when fitting parameters.

``X`` has shape ``(n_samples, n_features)`` and is converted to float64. ``C`` is a 1-D array-like
(a list works) with one value per free parameter, in the order of
[parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels]. Results are float64:
``nan`` or ``inf`` where the expression is undefined (``log(-1)``, ``1/0``) or overflows, without
NumPy warnings.

To call ``f`` many times on the same data, also pass that data as ``X`` when compiling: the parts of
the expression without constants are then computed only once.

The ``backend`` argument selects the engine; all three give the same results up to rounding,
including where they give ``nan`` or ``inf``:

- ``"stack"`` (default, fastest in most cases): a postfix stack machine compiled with Cython. If the
  extension was not built (e.g. installed from source without a C compiler), it runs on a slower
  pure-Python evaluator; [CYTHON_AVAILABLE][SRToolkit.utils.expression_compiler.CYTHON_AVAILABLE]
  tells which, and a ``RuntimeWarning`` is issued once per process, on the first ``"stack"`` compile.
- ``"stack_py"``: the same stack machine, always in pure Python.
- ``"codegen"``: generates one NumPy function per expression.

Symbols without a ``cython_id`` are evaluated from their ``python_str`` by every backend; ``"stack"``
calls back into Python once per such operation.

Custom symbols (see [SymbolLibrary.add_symbol][SRToolkit.utils.symbol_library.SymbolLibrary.add_symbol])
must follow the default library's conventions: a variable's ``python_str`` is ``"X[:, k]"`` (checked
when compiling), a constant's reads ``C[{}]``, and functions and operators map arrays element-wise.
In the stack backends a symbol with a non-negative ``cython_id`` runs the built-in operation of that
id; its ``python_str`` is used only by ``"codegen"``.
"""

import importlib.util as _ilu
import pathlib as _pl
import re
import warnings
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

# Python prefers the compiled `_eval_cython.so` (or `.pyd`) over `_eval_cython.py` when both are
# present, so this import selects the Cython evaluator when it is built and the pure-Python one otherwise.
from SRToolkit.utils import _eval_cython as _eval  # type: ignore[attr-defined]
from SRToolkit.utils.differentiation import _partial_derivatives
from SRToolkit.utils.expression import Expression, _as_expression
from SRToolkit.utils.expression_tree import Node, _constant_indices
from SRToolkit.utils.symbol_library import _DEFAULT_SYMBOLS, Symbol, SymbolLibrary

CYTHON_AVAILABLE: bool = not str(_eval.__file__).endswith(".py")
"""Whether the compiled Cython extension is used by the ``"stack"`` backend."""

# Load the pure-Python evaluator by path, bypassing the compiled .so, for backend="stack_py".
_eval_py_spec = _ilu.spec_from_file_location("_eval_cython_py", _pl.Path(__file__).parent / "_eval_cython.py")
_eval_py = _ilu.module_from_spec(_eval_py_spec)  # type: ignore[arg-type]
_eval_py_spec.loader.exec_module(_eval_py)  # type: ignore[union-attr]

_BUILTIN_IDS = {
    "fn": frozenset(range(_eval_py.SIN, _eval_py.POW5 + 1)),
    "op": frozenset(range(_eval_py.ADD, _eval_py.POW + 1)),
}
_C_LOOP_IDS = frozenset(
    {
        _eval_py.ADD,
        _eval_py.SUB,
        _eval_py.MUL,
        _eval_py.DIV,
        _eval_py.POW,
        _eval_py.NEG,
        _eval_py.INV,
        _eval_py.SQ,
        _eval_py.CUBE,
        _eval_py.POW4,
        _eval_py.POW5,
    }
)  # operations the compiled evaluator runs as C loops
# The built-in operation of each predefined symbol that has a derivative rule, with that rule.
_BUILTIN_DERIVATIVES = {
    (s.token, s.type, s.python_str): (s.cython_id, s.extras["derivative"])
    for s in _DEFAULT_SYMBOLS
    if s.extras and "derivative" in s.extras
}
_MAX_TAPE_BYTES = 256 * 1024**2
_VARIABLE = re.compile(r"X\[\s*:\s*,\s*(\d+)\s*\]")
_Instruction = tuple[int, int, int, float, Any]  # (token id, arity, extra int, float value, Python op)

_fallback_warned = False


def _warn_if_no_cython() -> None:
    """Warn once that the ``"stack"`` backend runs on the pure-Python fallback."""
    global _fallback_warned
    if not CYTHON_AVAILABLE and not _fallback_warned:
        _fallback_warned = True
        warnings.warn(
            "SRToolkit's compiled Cython extension is not available, so the 'stack' backend uses the slower "
            "pure-Python evaluator (several times slower parameter fitting). Reinstall with a C compiler available "
            "(or from a prebuilt wheel) to fix this.",
            RuntimeWarning,
            stacklevel=4,
        )


def _variable_column(token: str, symbol_library: SymbolLibrary) -> int:
    """Return the column ``k`` of ``X`` that a variable reads (its ``python_str`` is ``"X[:, k]"``).

    Raises:
        ValueError: If the variable's ``python_str`` does not read one column of ``X``.
    """
    match = _VARIABLE.fullmatch(symbol_library[token].python_str.strip())
    if match is None:
        raise ValueError(
            f"Variable '{token}' has python_str {symbol_library[token].python_str!r}, but a variable must read "
            "one column of X, written 'X[:, k]' with k >= 0."
        )
    return int(match.group(1))


def _operation(token: str, symbol: Symbol, namespace: dict[str, Any]) -> _Instruction:
    """Return the instruction of a function or operator: its ``cython_id``, or a callable of its ``python_str``.

    Raises:
        ValueError: If the ``cython_id`` is neither -1 nor a built-in operation of the symbol's arity.
    """
    arity = 1 if symbol.type == "fn" else 2
    if symbol.cython_id in _BUILTIN_IDS[symbol.type]:
        return symbol.cython_id, arity, 0, 0.0, None
    if symbol.cython_id != _eval_py.PYTHON:
        kind = "function" if arity == 1 else "operator"
        raise ValueError(
            f"Symbol '{token}' has cython_id {symbol.cython_id}, which is not a built-in {kind}; "
            "use -1 to evaluate its python_str."
        )
    params = ["_a_", "_b_"][:arity]
    ns: dict[str, Callable] = {}
    exec(f"def _fn_({', '.join(params)}):\n    return {symbol.python_str.format(*params)}\n", dict(namespace), ns)
    return _eval_py.PYTHON, arity, 0, 0.0, ns["_fn_"]


def _instructions(
    tree: Node, symbol_library: SymbolLibrary, spans_of: set[int]
) -> tuple[list[_Instruction], dict[int, tuple[int, int]]]:
    """Return the postfix instructions of ``tree`` and the span ``(start, end)`` of each node in ``spans_of``.

    The instruction format is documented in ``_eval_cython.pyx``. Constants read ``C`` at the index
    ``_constant_indices`` gives them. ``spans_of`` holds ``id(node)`` values. An invalid variable or
    ``cython_id`` raises ``ValueError`` (see ``_variable_column`` and ``_operation``).
    """
    namespace = symbol_library.module_namespace()
    slots = iter(_constant_indices(tree.to_list(symbol_library, notation="postfix"), symbol_library))
    out: list[_Instruction] = []
    spans: dict[int, tuple[int, int]] = {}

    def emit(node: Node) -> None:
        start = len(out)
        for child in (node.left, node.right):
            if child is not None:
                emit(child)
        symbol = symbol_library.get(node.symbol)
        if symbol is None:  # a number
            out.append((_eval_py.FLOAT, 0, 0, float(node.symbol), None))
        elif symbol.type == "var":
            out.append((_eval_py.VAR, 0, _variable_column(node.symbol, symbol_library), 0.0, None))
        elif symbol.type == "const":
            out.append((_eval_py.CONST, 0, next(slots), 0.0, None))
        elif symbol.type == "lit":
            out.append((_eval_py.FLOAT, 0, 0, float(eval(symbol.python_str, dict(namespace))), None))
        else:
            out.append(_operation(node.symbol, symbol, namespace))
        if id(node) in spans_of:
            spans[id(node)] = (start, len(out))

    emit(tree)
    return out, spans


def _program(instructions: list[_Instruction]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, int]:
    """Return the arguments the evaluators' ``execute`` takes after ``X, C``, stack depth included."""
    token_ids, arities, extra_int, float_vals, python_ops = zip(*instructions)
    arities_array = np.array(arities, dtype=np.int32)
    depth = int(np.cumsum(1 - arities_array).max())
    return (
        np.array(token_ids, dtype=np.int32),
        arities_array,
        np.array(extra_int, dtype=np.int32),
        np.array(float_vals, dtype=np.float64),
        list(python_ops),
        depth,
    )


def _const_free_subtrees(node: Node, symbol_library: SymbolLibrary) -> tuple[bool, list[Node]]:
    """Return whether ``node``'s subtree has a constant, and its largest subtrees without one."""
    symbol = symbol_library.get(node.symbol)
    if symbol is not None and symbol.type == "const":
        return True, []
    children = [child for child in (node.left, node.right) if child is not None]
    results = [_const_free_subtrees(child, symbol_library) for child in children]
    if not any(has_const for has_const, _ in results):
        return False, []
    subtrees: list[Node] = []
    for child, (has_const, below) in zip(children, results):
        subtrees.extend(below if has_const else [child])
    return True, subtrees


def _const_free_ids(tree: Node, symbol_library: SymbolLibrary) -> set[int]:
    """Return the ``id``s of the largest subtrees of ``tree`` without a constant (``tree`` itself if it has none)."""
    has_const, subtrees = _const_free_subtrees(tree, symbol_library)
    return {id(node) for node in subtrees} if has_const else {id(tree)}


def _num_columns(instructions: list[_Instruction]) -> int:
    """Return the number of columns of ``X`` that the instructions need."""
    return 1 + max((extra for tid, _, extra, _, _ in instructions if tid == _eval_py.VAR), default=-1)


def _cache_spans(
    instructions: list[_Instruction], spans: dict[int, tuple[int, int]], X: np.ndarray, evaluator: Any
) -> list[_Instruction]:
    """Return the instructions with each span replaced by one ``CACHED`` leaf: its values on ``X``.

    The spans are constant-free subtrees that do not overlap; ``X`` is already checked.
    """
    no_constants = np.empty(0)
    reduced: list[_Instruction] = []
    position = 0
    with np.errstate(all="ignore"):
        for start, end in sorted(spans.values()):
            values = evaluator.execute(X, no_constants, *_program(instructions[start:end]))
            reduced += [*instructions[position:start], (_eval_py.CACHED, 0, 0, 0.0, values)]
            position = end
    return reduced + instructions[position:]


def _compile_tape(expr: Expression, X: np.ndarray, free: list[int], backend: str) -> Any:
    """Return a ``Tape`` (see ``_eval_cython.pyx``) of ``expr`` on ``X``, with derivatives by the parameters ``free``.

    ``free`` holds indices into ``C``; row ``k`` of the Jacobian belongs to ``free[k]``.

    Returns ``None`` for ``"codegen"``, if the values of all instructions would take more than
    ``_MAX_TAPE_BYTES`` (the adjoints are not counted), or if a symbol applied to something that
    contains one of ``free`` has no derivative rule. If the rule of such a symbol is invalid, or
    ``X`` does not fit the expression, it raises ``ValueError``.
    """
    evaluator = {"stack": _eval, "stack_py": _eval_py}.get(backend)
    if evaluator is None:
        return None
    tree, symbol_library = expr.tree, expr.symbol_library
    instructions, spans = _instructions(tree, symbol_library, _const_free_ids(tree, symbol_library))
    X = _checked_X(X, _num_columns(instructions))
    n = len(instructions) - sum(end - start - 1 for start, end in spans.values())
    if 8 * n * len(X) > _MAX_TAPE_BYTES:
        return None
    instructions = _cache_spans(instructions, spans, X, evaluator)

    # The symbol of each instruction: subtrees that became one leaf have none.
    symbols: list[Symbol | None] = []

    def visit(node: Node) -> None:
        if id(node) not in spans:
            for child in (node.left, node.right):
                if child is not None:
                    visit(child)
        symbols.append(None if id(node) in spans else symbol_library[node.symbol])

    visit(tree)

    left, right, derivative_ids, rows, slots = (np.zeros(n, dtype=np.int32) for _ in range(5))
    partials: list[tuple[Callable, ...] | None] = [None] * n
    needed = [False] * n  # whether the instruction's subtree contains one of free
    stack: list[int] = []
    for i, ((tid, arity, extra, _, _), symbol) in enumerate(zip(instructions, symbols)):
        if arity == 2:
            right[i] = stack.pop()
        if arity >= 1:
            left[i] = stack.pop()
            needed[i] = needed[left[i]] or (arity == 2 and needed[right[i]])
        stack.append(i)
        if tid == _eval_py.CONST and extra in free:
            needed[i], rows[i] = True, free.index(extra)
        elif needed[i]:
            assert symbol is not None
            rule = (symbol.extras or {}).get("derivative")
            if rule is None:
                return None
            built_in, built_in_rule = _BUILTIN_DERIVATIVES.get(
                (symbol.token, symbol.type, symbol.python_str), (_eval_py.PYTHON, None)
            )
            derivative_ids[i] = built_in if rule == built_in_rule else _eval_py.PYTHON
            if derivative_ids[i] == _eval_py.PYTHON:
                compiled = [compile_expr(e, backend=backend) for e in _partial_derivatives(symbol, symbol_library)]
                partials[i] = tuple(lambda *args, f=f: f(np.column_stack(args), None) for f in compiled)

    # The left operand takes over its parent's slot. Its adjoint waits there while the right subtree is
    # processed, so that one uses the slots after it (or the parent's, if the left needs none).
    for i in reversed(range(n)):
        slots[i] = slots[i] if needed[i] else -1
        if needed[i] and instructions[i][1] >= 1:
            slots[left[i]] = slots[i]
            if instructions[i][1] == 2:
                slots[right[i]] = slots[i] + needed[left[i]]

    token_ids, arities, extra_int, _, python_ops, _ = _program(instructions)
    return evaluator.Tape(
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
        len(free),
        len(X),
    )


def _codegen(tree: Node, symbol_library: SymbolLibrary) -> Callable[[np.ndarray, np.ndarray], Any]:
    """Return ``tree`` as a generated NumPy function ``g(X, C)`` (the ``"codegen"`` backend).

    Numbers become float64 arrays, so arithmetic never runs on Python ints and ``^`` always gets an
    array exponent (NumPy computes a scalar exponent 0.5 as ``sqrt``, which differs at ``-inf``).
    """
    slots = iter(_constant_indices(tree.to_list(symbol_library, notation="postfix"), symbol_library))
    lines: list[str] = []

    def emit(node: Node) -> str:
        symbol = symbol_library.get(node.symbol)
        if symbol is None:  # a number
            value = f"np.full(X.shape[0], float({node.symbol!r}))"
        elif symbol.type == "var":
            return symbol.python_str
        elif symbol.type == "const":
            value = symbol.python_str.format(next(slots))
        elif symbol.type == "lit":
            value = f"np.full(X.shape[0], {symbol.python_str})"
        else:
            value = symbol.python_str.format(*[emit(child) for child in (node.left, node.right) if child is not None])
        lines.append(f"    y_{len(lines)} = {value}")
        return f"y_{len(lines) - 1}"

    result = emit(tree)
    namespace = dict(symbol_library.module_namespace())
    exec("def _expression_(X, C):\n" + "\n".join([*lines, f"    return {result}"]) + "\n", namespace)
    return namespace["_expression_"]


def _checked_X(X: Any, num_columns: int, num_rows: int | None = None) -> np.ndarray:
    """Return ``X`` as a C-contiguous float64 array.

    Raises:
        ValueError: If ``X`` is not 2-D, has fewer than ``num_columns`` columns, or has other than
            ``num_rows`` rows (when given).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D with shape (n_samples, n_features), got shape {X.shape}.")
    if X.shape[1] < num_columns:
        raise ValueError(
            f"X has {X.shape[1]} column(s), but the expression uses column {num_columns - 1} "
            f"(X needs at least {num_columns})."
        )
    if num_rows is not None and X.shape[0] != num_rows:
        raise ValueError(
            f"X has {X.shape[0]} row(s), but f was compiled with an X of {num_rows} row(s); call f with that same X."
        )
    return np.ascontiguousarray(X)


def _checked_vector(name: str, a: Any, length: int, exact: bool) -> np.ndarray:
    """Return ``a`` (``None``: empty) as a C-contiguous 1-D float64 array.

    Raises:
        ValueError: If ``a`` is not 1-D, or has fewer than ``length`` values (other than ``length``
            if ``exact``).
    """
    a = np.asarray([] if a is None else a, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}.")
    if a.shape[0] < length or (exact and a.shape[0] != length):
        need = f"{length}" if exact else f"at least {length}"
        raise ValueError(f"{name} must hold {need} value(s), got {a.shape[0]}.")
    return np.ascontiguousarray(a)


def _compile(
    expr: list[str] | Expression, symbol_library: SymbolLibrary | None, backend: str, rmse: bool, X0: Any = None
) -> Callable:
    """Return ``f(X, C)`` or, with ``rmse``, ``f(X, C, y)``; see ``compile_expr`` and ``compile_expr_rmse``.

    Raises:
        ValueError: If ``backend`` is unknown, or as documented in the public functions.
    """
    evaluators = {"stack": _eval, "stack_py": _eval_py, "codegen": None}
    if backend not in evaluators:
        raise ValueError(f"Unknown backend '{backend}'. Must be one of: 'stack', 'codegen', 'stack_py'.")
    evaluator = evaluators[backend]
    expr = _as_expression(expr, symbol_library)
    tree, symbol_library = expr.tree, expr.symbol_library
    if backend == "stack":
        _warn_if_no_cython()

    cached = _const_free_ids(tree, symbol_library) if X0 is not None and evaluator is not None else set()
    instructions, spans = _instructions(tree, symbol_library, cached)
    num_columns = _num_columns(instructions)
    num_constants = 1 + max((extra for tid, _, extra, _, _ in instructions if tid == _eval_py.CONST), default=-1)

    num_rows = None
    if X0 is not None:
        X0 = _checked_X(X0, num_columns)
        num_rows = X0.shape[0]
    if X0 is not None and evaluator is not None:
        instructions = _cache_spans(instructions, spans, X0, evaluator)

    if evaluator is None:
        generated = _codegen(tree, symbol_library)

        def predict(X: np.ndarray, C: np.ndarray) -> np.ndarray:
            out = np.asarray(generated(X, C), dtype=np.float64)
            if out.ndim == 0:
                return np.full(X.shape[0], out)
            return out.copy() if np.may_share_memory(out, X) else out

    else:
        program = _program(instructions)

        def predict(X: np.ndarray, C: np.ndarray) -> np.ndarray:
            return evaluator.execute(X, C, *program)

    def compute(X: np.ndarray, C: np.ndarray, y: np.ndarray | None) -> Any:
        if y is None:
            return predict(X, C)
        if evaluator is not None:
            return float(evaluator.execute_error(X, C, y, *program))
        residual = predict(X, C) - y
        return float(np.sqrt(np.mean(residual * residual)))

    # NumPy warns only from ufuncs; the compiled evaluator's C loops never do, and np.errstate costs
    # about as much as evaluating a small expression on 100 rows.
    compiled_loops_only = (
        evaluator is _eval
        and CYTHON_AVAILABLE
        and all(arity == 0 or tid in _C_LOOP_IDS for tid, arity, _, _, _ in instructions)
    )
    if compiled_loops_only:
        evaluate = compute
    else:

        def evaluate(X: np.ndarray, C: np.ndarray, y: np.ndarray | None) -> Any:
            with np.errstate(all="ignore"):
                return compute(X, C, y)

    # Fitting calls f with the same X and y every time: an array that passed its check unchanged is
    # not checked again while it keeps its shape and dtype (held weakly, so it can still be freed).
    passed: dict[str, tuple] = {}

    def checked(name: str, a: Any, check: Callable[..., np.ndarray], *args: Any) -> np.ndarray:
        key = (getattr(a, "shape", None), getattr(a, "dtype", None), *args)
        last = passed.get(name)
        if last is not None and last[0]() is a and last[1] == key:
            return a
        out = check(a, *args)
        if out is a:
            passed[name] = (weakref.ref(a), key)
        return out

    def check_y(y: Any, num_samples: int) -> np.ndarray:
        return _checked_vector("y", y, num_samples, exact=True)

    if not rmse:

        def f(X: np.ndarray, C: np.ndarray | None) -> np.ndarray:
            X = checked("X", X, _checked_X, num_columns, num_rows)
            return evaluate(X, _checked_vector("C", C, num_constants, exact=False), None)

        return f

    def f_rmse(X: np.ndarray, C: np.ndarray | None, y: np.ndarray) -> float:
        X = checked("X", X, _checked_X, num_columns, num_rows)
        C = _checked_vector("C", C, num_constants, exact=False)
        y = checked("y", y, check_y, X.shape[0])
        if X.shape[0] == 0:
            return float("nan")
        return evaluate(X, C, y)

    return f_rmse


# ── Interface for compiling expressions ──────────────────────────────────────────────


def compile_expr(
    expr: list[str] | Expression,
    symbol_library: SymbolLibrary | None = None,
    backend: str = "stack",
    X: np.ndarray | None = None,
) -> Callable[[np.ndarray, np.ndarray | None], np.ndarray]:
    """Compile an expression into a callable ``f(X, C)`` that evaluates it on data.

    The specs of an [Expression][SRToolkit.utils.expression.Expression] are not used: ``C`` holds
    every parameter, fixed values included.

    Args:
        expr: The expression, as an infix token list or an
            [Expression][SRToolkit.utils.expression.Expression].
        symbol_library: The library to compile ``expr`` in. ``None``: an ``Expression``'s own
            library, otherwise the active or default library.
        backend: ``"stack"`` (default), ``"stack_py"`` or ``"codegen"``; see the
            [module overview][SRToolkit.utils.expression_compiler] for when to use which.
        X: Data of shape ``(n_samples, n_features)`` on which ``f`` will be called repeatedly: the
            parts without constants are computed once, for faster calls with the same results (not
            faster with ``"codegen"``). ``f`` must then be called with this ``X``: other data with as
            many rows gives wrong results without an error. ``None`` (default): no precomputing.

    Returns:
        A callable ``f(X, C)``. ``X`` has shape ``(n_samples, n_features)``; ``C`` is a 1-D
        array-like with at least one value per parameter, in the order of
        [parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels] (``None`` for a
        constant-free expression). ``f`` returns a new float64 array of shape ``(n_samples,)``
        (empty for an empty ``X``), with ``nan`` or ``inf`` where the expression is undefined or
        overflows. It raises ``ValueError`` if ``X`` or ``C`` has the wrong shape or too few columns
        or values, or if ``X`` has another number of rows than the ``X`` given when compiling.

    Raises:
        TypeError: If ``expr`` is neither a token list nor an ``Expression``.
        ExpressionParseError: If ``expr`` is not a well-formed expression.
        ValueError: If ``backend`` is not one of the supported values, ``X`` is not 2-D or has too
            few columns, or a custom variable's ``python_str`` does not read a single column of
            ``X`` (see the module overview).

    See Also:
        - [compile_expr_rmse][SRToolkit.utils.expression_compiler.compile_expr_rmse]: the RMSE
          objective for fitting parameters.
        - [Expression.parameter_labels][SRToolkit.utils.expression.Expression.parameter_labels]:
          which entry of ``C`` belongs to which constant.

    Examples:
        >>> f = compile_expr(["C", "*", "X_0", "+", "1"])
        >>> f(np.array([[1.0], [2.0], [3.0]]), np.array([2.0]))
        array([3., 5., 7.])
    """
    return _compile(expr, symbol_library, backend, rmse=False, X0=X)


def compile_expr_rmse(
    expr: list[str] | Expression,
    symbol_library: SymbolLibrary | None = None,
    backend: str = "stack",
    X: np.ndarray | None = None,
) -> Callable[[np.ndarray, np.ndarray | None, np.ndarray], float]:
    """Compile an expression into its RMSE objective ``f(X, C, y)`` for fitting parameters.

    As in [compile_expr][SRToolkit.utils.expression_compiler.compile_expr], the specs of an
    ``Expression`` are not used.

    Args:
        expr: The expression, as in [compile_expr][SRToolkit.utils.expression_compiler.compile_expr].
        symbol_library: As in [compile_expr][SRToolkit.utils.expression_compiler.compile_expr].
        backend: As in [compile_expr][SRToolkit.utils.expression_compiler.compile_expr].
        X: As in [compile_expr][SRToolkit.utils.expression_compiler.compile_expr].

    Returns:
        A callable ``f(X, C, y)`` returning ``sqrt(mean((prediction - y) ** 2))`` as a ``float``,
        with ``X`` and ``C`` as in [compile_expr][SRToolkit.utils.expression_compiler.compile_expr]
        and ``y`` a 1-D array-like of shape ``(n_samples,)``. The result is ``nan`` if any prediction
        or target is ``nan`` or ``X`` is empty, and ``inf`` on overflow. ``f`` raises ``ValueError``
        if ``X``, ``C`` or ``y`` has the wrong shape, or if ``X`` has another number of rows than the
        ``X`` given when compiling.

    Raises:
        TypeError: If ``expr`` is neither a token list nor an ``Expression``.
        ExpressionParseError: If ``expr`` is not a well-formed expression.
        ValueError: If ``backend`` is not one of the supported values, ``X`` is not 2-D or has too
            few columns, or a custom variable's ``python_str`` does not read a single column of
            ``X``.

    See Also:
        - [compile_expr][SRToolkit.utils.expression_compiler.compile_expr]: the predictions
          themselves.
        - [ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator]: fits
          ``C`` with this objective.

    Examples:
        >>> X, y = np.array([[1.0], [2.0]]), np.array([2.0, 4.0])
        >>> f = compile_expr_rmse(["C", "*", "X_0"], X=X)
        >>> f(X, np.array([2.0]), y)
        0.0
        >>> f(X, np.array([1.0]), y)
        1.5811388300841898
    """
    return _compile(expr, symbol_library, backend, rmse=True, X0=X)
