"""Measures that compare expressions with each other, and metrics that score predictions against data.

**Expression-to-expression measures** take two expressions, each given as a list of token strings in
infix notation or as an [Expression][SRToolkit.utils.expression.Expression]:

- [edit_distance][SRToolkit.utils.measures.edit_distance] and
  [tree_edit_distance][SRToolkit.utils.measures.tree_edit_distance] are syntactic: they count
  token or node edits.
- [bed][SRToolkit.utils.measures.bed] computes the Behavior-aware Expression Dissimilarity (BED),
  which compares what expressions compute rather than how they are written.

An expression with free constants defines a family of functions, not a single one. BED evaluates
each expression at points ``X`` for many constant vectors drawn by Latin Hypercube Sampling from the
constants' priors, giving a *behavior matrix* of shape ``(n_points, n_constant_samples)``
([create_behavior_matrix][SRToolkit.utils.measures.create_behavior_matrix]). The priors come from
the specs ([Constant][SRToolkit.utils.free_constants.Constant]) an ``Expression`` carries; constants
without a spec use the default spec (``default_constant``), by default a uniform prior on ``consts_bounds``.
A fixed constant keeps its value. The specs' fitting bounds play no role in BED. Row ``i`` is read as
the distribution of the expression's output at ``X[i]``, and BED is the mean over points of the
1-D Wasserstein distance between corresponding rows. No constants are fitted, so BED can rank
candidate structures during search; [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking] uses it
as a ranking function. A behavior matrix can be computed once and passed to
[bed][SRToolkit.utils.measures.bed] in place of an expression. See Mežnar et al.,
[arXiv:2408.11515](https://arxiv.org/abs/2408.11515).

**Regression metrics** ([mse][SRToolkit.utils.measures.mse], [rmse][SRToolkit.utils.measures.rmse],
[mae][SRToolkit.utils.measures.mae], [r2][SRToolkit.utils.measures.r2],
[nrmse][SRToolkit.utils.measures.nrmse]) compare a model's predictions with targets. All share the
signature ``metric(predict, X, y) -> float``, where ``predict`` is a
[PredictFn][SRToolkit.utils.measures.PredictFn] with the model's fitted constants already bound
in. Taking ``predict`` rather than precomputed predictions lets a metric also evaluate the model
away from ``X``, e.g. at perturbed or held-out points. Built-in metrics are listed by name in
[REGRESSION_METRICS][SRToolkit.utils.measures.REGRESSION_METRICS], which
[Evaluator.get_metric][SRToolkit.evaluation.evaluator.Evaluator.get_metric] uses; a user
callable with the same signature can be used in place of a name.

All metrics return a Python float; an undefined or infinite result is returned as ``nan`` or
``inf`` (each metric lists when). The metric's own arithmetic emits no NumPy warnings; warnings
raised inside ``predict`` are not suppressed. ``predict(X)`` and ``y`` must both have shape
``(n_samples,)``; anything else raises ``ValueError``.

Functions that take ``symbol_library=None`` use an ``Expression``'s own library, and for a token
list the active or default library
([SymbolLibrary.get_or_default][SRToolkit.utils.symbol_library.SymbolLibrary.get_or_default]). A
given ``symbol_library`` also applies to an ``Expression``, whose tokens are read in it.
Invalid arguments raise ``TypeError`` or ``ValueError`` with a message that names the parameter.
"""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import cast

import numpy as np
import zss
from scipy.stats.qmc import LatinHypercube

from .expression import Expression, _as_expression
from .expression_compiler import _variable_column, compile_expr
from .expression_tree import Node
from .free_constants import Constant, uniform_default
from .symbol_library import SymbolLibrary

_NOTATIONS = ("infix", "prefix", "postfix")


def _check_interval(bounds: tuple[float, float], name: str) -> None:
    """Raise ``ValueError`` unless ``bounds`` is an interval with ``lower < upper``."""
    if not bounds[0] < bounds[1]:
        raise ValueError(f"{name} must satisfy lower < upper, got {tuple(bounds)}.")


def _levenshtein(a: list[str], b: list[str]) -> int:
    """Return the Levenshtein distance between two token sequences.

    Returns:
        Minimum number of token insertions, deletions and substitutions turning ``a`` into ``b``.
    """
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ta in enumerate(a, 1):
        cur = [i]
        for j, tb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ta != tb)))
        prev = cur
    return prev[-1]


def edit_distance(
    expr1: list[str] | Expression,
    expr2: list[str] | Expression,
    notation: str = "postfix",
    symbol_library: SymbolLibrary | None = None,
) -> int:
    """Return the Levenshtein distance between the token sequences of two expressions.

    Both expressions are parsed and re-serialised in ``notation`` before comparison, so redundant
    parentheses in a token list have no effect. Each token insertion, deletion or substitution
    costs 1, so the distance is symmetric.

    Args:
        expr1: First expression, as an infix token list or an
            [Expression][SRToolkit.utils.expression.Expression].
        expr2: Second expression, in either form.
        notation: Notation in which the expressions are compared: ``"infix"``, ``"prefix"`` or
            ``"postfix"`` (default). Token lists are always read as infix. In ``"infix"``, the parentheses
            needed to serialise an expression count as tokens.
        symbol_library: Symbol library used to parse and serialise the expressions. ``None`` uses
            an ``Expression``'s own library, or the active or default one (see the module docstring).

    Returns:
        Number of token edits, ``>= 0``; ``0`` if and only if the serialised sequences are equal.

    Raises:
        TypeError: If an expression is neither a list of token strings nor an ``Expression``.
        ValueError: If ``notation`` is not ``"infix"``, ``"prefix"`` or ``"postfix"``.
        ExpressionParseError: If an expression cannot be parsed with its library.

    See Also:
        - [tree_edit_distance][SRToolkit.utils.measures.tree_edit_distance]: node edits between
          expression trees, independent of notation.

    Examples:
        >>> edit_distance(["X_0", "+", "1"], ["X_0", "-", "1"])
        1
        >>> # The two parentheses count in infix notation
        >>> edit_distance(["(", "X_0", "+", "X_1", ")", "*", "X_0"], ["X_0", "+", "X_1", "*", "X_0"], notation="infix")
        2
    """
    if notation not in _NOTATIONS:
        raise ValueError(f"notation must be one of {_NOTATIONS}, got {notation!r}.")
    e1 = _as_expression(expr1, symbol_library, "expr1")
    e2 = _as_expression(expr2, symbol_library, "expr2")
    tokens1 = e1.tree.to_list(symbol_library=e1.symbol_library, notation=notation)
    tokens2 = e2.tree.to_list(symbol_library=e2.symbol_library, notation=notation)
    return _levenshtein(tokens1, tokens2)


def _expr_to_zss(expr: Node) -> zss.Node:
    """Convert a [Node][SRToolkit.utils.expression_tree.Node] tree to a ``zss.Node`` tree.

    Returns:
        A ``zss.Node`` tree with the same symbols and children ordered left, then right.
    """
    zexpr = zss.Node(expr.symbol)
    if expr.left is not None:
        zexpr.addkid(_expr_to_zss(expr.left))
    if expr.right is not None:
        zexpr.addkid(_expr_to_zss(expr.right))

    return zexpr


def tree_edit_distance(
    expr1: list[str] | Expression,
    expr2: list[str] | Expression,
    symbol_library: SymbolLibrary | None = None,
) -> int:
    """Return the Zhang-Shasha tree edit distance between two expressions.

    Unlike [edit_distance][SRToolkit.utils.measures.edit_distance], this compares expression trees,
    so notation and parentheses play no role. Each node insertion, deletion or relabelling costs 1;
    nodes match when their symbols are equal, and children are ordered (left, then right). The
    distance is symmetric.

    Args:
        expr1: First expression, as an infix token list or an
            [Expression][SRToolkit.utils.expression.Expression].
        expr2: Second expression, in either form.
        symbol_library: Symbol library used to parse the expressions. ``None`` uses an
            ``Expression``'s own library, or the active or default one (see the module docstring).

    Returns:
        Minimum number of node edits, ``>= 0``.

    Raises:
        TypeError: If an expression is neither a list of token strings nor an ``Expression``.
        ExpressionParseError: If an expression cannot be parsed with its library.

    See Also:
        - [edit_distance][SRToolkit.utils.measures.edit_distance]: token edits in a chosen notation.
        - [bed][SRToolkit.utils.measures.bed]: compares what expressions compute, not their syntax.

    Examples:
        >>> tree_edit_distance(["X_0", "+", "1"], ["X_0", "-", "1"])
        1
        >>> tree_edit_distance(["X_0", "+", "1"], ["X_0"])
        2
    """
    zss1 = _expr_to_zss(_as_expression(expr1, symbol_library, "expr1").tree)
    zss2 = _expr_to_zss(_as_expression(expr2, symbol_library, "expr2").tree)

    # Unit costs: zss otherwise uses the `editdistance` package (when installed) to price relabelling
    # by the character edit distance between symbols. zss is untyped; without return_operations=True
    # it returns just the cost.
    distance = cast(float, zss.simple_distance(zss1, zss2, label_dist=_unit_label_cost))
    return int(distance)


def _unit_label_cost(a: str, b: str) -> int:
    """Return the cost of relabelling ``a`` as ``b`` (insertion/deletion compare with ``""``): 0 or 1."""
    return int(a != b)


def create_behavior_matrix(
    expr: list[str] | Expression,
    X: np.ndarray,
    num_consts_sampled: int = 32,
    consts_bounds: tuple[float, float] = (-5, 5),
    symbol_library: SymbolLibrary | None = None,
    seed: int | None = None,
    backend: str = "stack",
    default_constant: Constant | None = None,
) -> np.ndarray:
    """Evaluate an expression at the points ``X`` for many sampled constant vectors.

    Column ``j`` holds the expression's values at ``X`` with the ``j``-th constant vector. Free
    constants are drawn by Latin Hypercube Sampling from the priors of their specs (a
    [Constant][SRToolkit.utils.free_constants.Constant] the expression carries, or the default spec);
    fixed constants keep their ``value`` in every column. Sampling is random unless ``seed`` is set.

    Args:
        expr: The expression, as an infix token list or an
            [Expression][SRToolkit.utils.expression.Expression] carrying the specs of its labelled
            constants.
        X: Evaluation points of shape ``(n_samples, n_features)``, with a column for every variable
            ``expr`` uses.
        num_consts_sampled: Number of constant vectors, i.e. output columns; at least 1.
        consts_bounds: ``(lower, upper)`` range of the default uniform prior; shorthand for
            ``default_constant=uniform_default(consts_bounds)``. Not used when ``default_constant``
            is given.
        symbol_library: Symbol library used to compile ``expr``. ``None`` uses an ``Expression``'s
            own library, or the active or default one (see the module docstring).
        seed: Seed for constant sampling. ``None`` gives a different sample on each call.
        backend: Compilation backend: ``"stack"`` (default), ``"stack_py"`` or ``"codegen"`` (see
            [compile_expr][SRToolkit.utils.expression_compiler.compile_expr]). All give the same values.
        default_constant: The default spec: a template with ``prior`` and ``bounds`` set and no
            ``label``, ``value`` or ``fixed``. ``None``: built from ``consts_bounds``.

    Returns:
        Behavior matrix of shape ``(n_samples, num_consts_sampled)``. Non-finite outputs (``nan``,
        ``±inf``) are kept, without NumPy warnings. An expression without free constants gives
        identical columns.

    Raises:
        TypeError: If ``expr`` is neither a list of token strings nor an ``Expression``, or
            ``consts_bounds`` is not a pair of real numbers.
        ValueError: If ``X`` is not 2-D or lacks a column for a variable ``expr`` uses, a free
            spec's ``value`` lies outside its bounds, or another argument is invalid; the message
            names it.
        ExpressionParseError: If ``expr`` cannot be parsed or compiled with its library.

    See Also:
        - [bed][SRToolkit.utils.measures.bed]: compares two behavior matrices or expressions.

    Examples:
        >>> X = np.array([[0.0], [1.0], [2.0]])
        >>> create_behavior_matrix(["X_0", "+", "C"], X, num_consts_sampled=8, seed=0).shape
        (3, 8)
        >>> from SRToolkit.utils import Expression
        >>> fixed = Constant(label="C_1", value=2.0, fixed=True)
        >>> create_behavior_matrix(Expression(["C_1", "*", "X_0"], free_constants=[fixed]), X, num_consts_sampled=2)
        array([[0., 0.],
               [2., 2.],
               [4., 4.]])
    """
    if num_consts_sampled < 1:
        raise ValueError(f"num_consts_sampled must be at least 1, got {num_consts_sampled}.")
    default = default_constant
    if default is None:
        try:
            default = uniform_default(consts_bounds)
        except (TypeError, ValueError) as e:
            raise type(e)(f"consts_bounds: {e}") from None
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D with shape (n_samples, n_features), got shape {X.shape}.")
    expr = _as_expression(expr, symbol_library, "expr")
    specs = expr.resolve(default)
    callable_expr = compile_expr(expr, backend=backend)

    # One row per constant vector: fixed values in place, free columns sampled below.
    constants = np.tile([s.value if s.fixed else np.nan for s in specs], (num_consts_sampled, 1))
    free = [i for i, s in enumerate(specs) if not s.fixed]
    if not free:
        return np.repeat(callable_expr(X, constants[0] if specs else None)[:, None], num_consts_sampled, axis=1)
    # One generator: the Latin Hypercube sample first, then draws for priors without ppf.
    rng = np.random.default_rng(seed)
    unit = LatinHypercube(len(free), rng=rng).random(num_consts_sampled)
    for k, i in enumerate(free):
        prior = specs[i].prior
        assert prior is not None  # set by resolve
        try:
            constants[:, i] = prior.ppf(unit[:, k])
        except NotImplementedError:
            constants[:, i] = prior(num_consts_sampled, rng=rng)
    columns = [callable_expr(X, c) for c in constants]
    return np.stack(columns, axis=1)


def _custom_wasserstein(u: np.ndarray, v: np.ndarray):
    """Return the 1-D Wasserstein distance between two non-empty samples, as ``scipy.stats.wasserstein_distance``."""
    u = np.sort(u)
    v = np.sort(v)
    all_values = np.sort(np.concatenate((u, v)))
    deltas = np.diff(all_values)
    u_cdf_indices = u.searchsorted(all_values[:-1], "right")
    v_cdf_indices = v.searchsorted(all_values[:-1], "right")
    u_cdf = u_cdf_indices / u.size
    v_cdf = v_cdf_indices / v.size
    return np.sum(np.abs(u_cdf - v_cdf) * deltas)


def _vectorized_wasserstein_batch(expr1: np.ndarray, expr2: np.ndarray) -> np.ndarray:
    """Return the row-wise 1-D Wasserstein distances between two finite behavior matrices.

    Computed in chunks that keep temporary memory under about 50 MB.
    """
    n, k1 = expr1.shape
    k2 = expr2.shape[1]
    u_s = np.sort(expr1, axis=1)  # (n, k1)
    v_s = np.sort(expr2, axis=1)  # (n, k2)
    all_vals = np.sort(np.concatenate([u_s, v_s], axis=1), axis=1)  # (n, k1 + k2)
    deltas = np.diff(all_vals, axis=1)  # (n, m)

    m = k1 + k2 - 1  # number of CDF evaluation points
    # Limit the intermediate (n_chunk × max(k1, k2) × m) boolean array to ≈50 MB
    max_chunk = max(1, 50_000_000 // (max(k1, k2) * m))

    wds = np.empty(n, dtype=np.float64)
    for start in range(0, n, max_chunk):
        end = min(start + max_chunk, n)
        cu = u_s[start:end]  # (chunk, k1)
        cv = v_s[start:end]  # (chunk, k2)
        ca = all_vals[start:end, :-1]  # (chunk, m)
        # Broadcasting: (chunk, k, 1) <= (chunk, 1, m) → (chunk, k, m); sum over k axis
        u_cdf = np.sum(cu[:, :, None] <= ca[:, None, :], axis=1) / k1  # (chunk, m)
        v_cdf = np.sum(cv[:, :, None] <= ca[:, None, :], axis=1) / k2  # (chunk, m)
        wds[start:end] = np.sum(np.abs(u_cdf - v_cdf) * deltas[start:end], axis=1)

    return wds


def bed(
    expr1: list[str] | Expression | np.ndarray,
    expr2: list[str] | Expression | np.ndarray,
    X: np.ndarray | None = None,
    num_consts_sampled: int = 32,
    num_points_sampled: int = 64,
    domain_bounds: list[tuple[float, float]] | None = None,
    consts_bounds: tuple[float, float] = (-5, 5),
    symbol_library: SymbolLibrary | None = None,
    seed: int | None = None,
    backend: str = "stack",
    default_constant: Constant | None = None,
) -> float:
    """Return the Behavior-aware Expression Dissimilarity (BED) between two expressions.

    Each expression is turned into a behavior matrix over the same points (see
    [create_behavior_matrix][SRToolkit.utils.measures.create_behavior_matrix]), and BED is the mean
    over points of the 1-D Wasserstein distance between the two rows. A precomputed behavior matrix
    can be passed in place of an expression to avoid re-evaluating it. The points are:

    - ``X``, if given (required when exactly one argument is a matrix);
    - otherwise, for two expressions, ``num_points_sampled`` points drawn from ``domain_bounds``;
    - for two matrices, the points they were computed at.

    With ``seed`` set, ``bed`` is deterministic and symmetric, and ``bed(e, e) == 0``; with
    ``seed=None``, ``bed(e, e)`` can be greater than 0 for an expression with free constants.

    Args:
        expr1: First expression, as an infix token list, an
            [Expression][SRToolkit.utils.expression.Expression], or a behavior matrix of shape
            ``(n_samples, k1)``.
        expr2: Second expression, in any of the same forms; a matrix may have ``k2 != k1`` columns.
        X: Points of shape ``(n_samples, n_features)``, with a column for every variable used.
            ``None``: points drawn from ``domain_bounds``.
        num_consts_sampled: Constant vectors sampled per expression; at least 1.
        num_points_sampled: Number of points drawn from ``domain_bounds``; at least 1.
        domain_bounds: One ``(lower, upper)`` interval per variable; ``num_points_sampled`` Latin
            Hypercube points are drawn from them when ``X`` is ``None``.
        consts_bounds: Range of the default uniform prior, as in ``create_behavior_matrix``.
        symbol_library: Symbol library used to compile expressions. ``None`` uses an
            ``Expression``'s own library, or the active or default one (see the module docstring).
        seed: Seed for all sampling: the points and the constants of both expressions.
        backend: Compilation backend, as in ``create_behavior_matrix``.
        default_constant: The default spec for both expressions, as in ``create_behavior_matrix``.

    Returns:
        BED, ``>= 0``; lower means more similar, ``0.0`` for identical behavior at the points.
        Non-finite outputs (``nan``, ``±inf``) are undefined and dropped point by point; ``inf`` if
        at some point only one expression has finite outputs (see Notes). No NumPy warnings are
        emitted.

    Raises:
        TypeError: If an argument is neither a list of token strings, an ``Expression`` nor a
            ``numpy.ndarray``, or ``consts_bounds`` is not a pair of real numbers.
        ValueError: If neither ``X`` nor ``domain_bounds`` is given, a matrix's row count does not
            match the points, ``X`` or ``domain_bounds`` lacks a column for a variable used, or
            another argument is invalid; the message names it.
        ExpressionParseError: If an expression cannot be parsed or compiled with its library.

    See Also:
        - [create_behavior_matrix][SRToolkit.utils.measures.create_behavior_matrix]: precompute a
          behavior matrix to reuse across calls.
        - [BEDRanking][SRToolkit.evaluation.ranking.BEDRanking]: ranks candidate expressions by BED.

    Examples:
        >>> X = np.linspace(-1, 1, 20).reshape(-1, 1)
        >>> bed(["X_0"], ["X_0", "+", "1"], X)
        1.0
        >>> # Reuse a precomputed behavior matrix, e.g. of a ground truth
        >>> gt = create_behavior_matrix(["X_0", "+", "C"], X, seed=0)
        >>> bed(["X_0", "+", "C"], gt, X, seed=0)
        0.0

    Notes:
        With rows ``u_i`` and ``v_i`` of the two behavior matrices read as empirical distributions,
        ``BED = (1 / n_samples) * sum_i d_i``. Each ``d_i`` is found in order:

        1. Non-finite entries (``nan``, ``±inf``) are dropped from both rows.
        2. If both rows are now empty, ``d_i = 0``; if only one is, ``inf``.
        3. Otherwise, ``d_i = W1(u_i, v_i)``, the 1-D Wasserstein distance.

        Every point counts in ``n_samples``, including those given distance 0 in step 2.

    References:
        S. Mežnar, S. Džeroski, L. Todorovski. Quantifying Behavioral Dissimilarity Between
        Mathematical Expressions. [arXiv:2408.11515](https://arxiv.org/abs/2408.11515).
    """
    # Expressions are parsed here, so a malformed one raises first; matrices are checked for shape.
    exprs: dict[str, Expression] = {}
    matrices: dict[str, np.ndarray] = {}
    for name, arg in (("expr1", expr1), ("expr2", expr2)):
        if isinstance(arg, np.ndarray):
            if arg.ndim != 2 or arg.shape[1] == 0:
                raise ValueError(
                    f"{name} must be a behavior matrix of shape (n_samples, k) with k >= 1, got {arg.shape}."
                )
            matrices[name] = arg
        elif isinstance(arg, (list, tuple, Expression, Node)):
            exprs[name] = _as_expression(arg, symbol_library, name)
            exprs[name].tree
        else:
            raise TypeError(
                f"{name} must be a list of token strings, an Expression or a numpy.ndarray, got {type(arg).__name__}."
            )

    if X is not None:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D with shape (n_samples, n_features), got shape {X.shape}.")
        if X.shape[0] == 0:
            raise ValueError("X must contain at least one point (row).")
        for name, matrix in matrices.items():
            if matrix.shape[0] != X.shape[0]:
                raise ValueError(f"{name} has {matrix.shape[0]} rows, but X has {X.shape[0]} points.")
    elif len(matrices) == 1:
        raise ValueError("X must be given when exactly one of expr1 and expr2 is a behavior matrix.")
    elif not matrices:
        X = _sample_points(exprs["expr1"], exprs["expr2"], num_points_sampled, domain_bounds, seed)
    else:
        rows1, rows2 = matrices["expr1"].shape[0], matrices["expr2"].shape[0]
        if rows1 != rows2:
            raise ValueError(f"expr1 and expr2 must have the same number of rows, got {rows1} and {rows2}.")
        if rows1 == 0:
            raise ValueError("expr1 and expr2 must have at least one row.")

    def behavior(name: str) -> np.ndarray:
        if name in matrices:
            return matrices[name]
        # An expression argument always has points: X was given, or it was sampled above.
        assert X is not None
        return create_behavior_matrix(
            exprs[name], X, num_consts_sampled, consts_bounds, None, seed, backend, default_constant
        )

    return _mean_row_distance(behavior("expr1"), behavior("expr2"))


def _sample_points(
    expr1: Expression,
    expr2: Expression,
    num_points_sampled: int,
    domain_bounds: list[tuple[float, float]] | None,
    seed: int | None,
) -> np.ndarray:
    """Return ``num_points_sampled`` Latin Hypercube points in ``domain_bounds``; ``ValueError`` if an argument is invalid."""
    if domain_bounds is None:
        raise ValueError("domain_bounds must be given when X is not given and neither argument is a behavior matrix.")
    if num_points_sampled < 1:
        raise ValueError(f"num_points_sampled must be at least 1, got {num_points_sampled}.")
    for i, bounds in enumerate(domain_bounds):
        _check_interval(bounds, f"domain_bounds[{i}]")
    for expr in (expr1, expr2):
        columns = [_variable_column(token, expr.symbol_library) for token in expr.variables]
        if columns and max(columns) >= len(domain_bounds):
            raise ValueError(
                f"domain_bounds has {len(domain_bounds)} interval(s), but an expression uses variable column "
                f"{max(columns)}."
            )
    lower = np.array([lb for lb, _ in domain_bounds], dtype=np.float64)
    width = np.array([ub - lb for lb, ub in domain_bounds], dtype=np.float64)
    return (
        LatinHypercube(len(domain_bounds), optimization="random-cd", rng=seed).random(num_points_sampled) * width
        + lower
    )


def _mean_row_distance(b1: np.ndarray, b2: np.ndarray) -> float:
    """Return BED for two behavior matrices with equal row counts, applying [bed][SRToolkit.utils.measures.bed]'s Notes steps per row."""
    bad1, bad2 = ~np.isfinite(b1), ~np.isfinite(b2)
    empty1, empty2 = bad1.all(axis=1), bad2.all(axis=1)
    if np.any(empty1 != empty2):  # step 2: only one row has finite values left
        return np.inf

    # Step 3: Wasserstein distance; rows with dropped entries go through the slower per-row path.
    distances = np.zeros(b1.shape[0])
    clean = ~bad1.any(axis=1) & ~bad2.any(axis=1)
    if np.any(clean):
        distances[clean] = _vectorized_wasserstein_batch(b1[clean], b2[clean])
    for i in np.flatnonzero(~empty1 & ~clean):
        distances[i] = _custom_wasserstein(b1[i][~bad1[i]], b2[i][~bad2[i]])
    return float(distances.mean())


# ---------------------------------------------------------------------------
# Regression metrics: metric(predict, X, y) -> float (see the module docstring)
# ---------------------------------------------------------------------------

PredictFn = Callable[[np.ndarray], np.ndarray]
"""Type of a prediction function ``predict(X) -> y_pred``, the first argument of every regression metric.

It maps inputs of shape ``(n_samples, n_features)`` to predictions of shape ``(n_samples,)``, with the
model's fitted constants already bound in.
"""


def _predictions_and_targets(predict: PredictFn, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(predict(X), y)`` as float arrays, raising ``ValueError`` unless both have shape ``(n_samples,)``."""
    n_samples = len(X)
    y_pred = np.asarray(predict(X), dtype=np.float64)
    if y_pred.shape != (n_samples,):
        raise ValueError(
            f"predict(X) must return shape ({n_samples},) for X with {n_samples} rows, got {y_pred.shape}."
        )
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (n_samples,):
        raise ValueError(f"y must have shape ({n_samples},) for X with {n_samples} rows, got {y.shape}.")
    return y_pred, y


def _mean_squared_error(y_pred: np.ndarray, y: np.ndarray) -> float:
    """Return ``mean((y_pred - y) ** 2)``, or ``nan`` for empty input."""
    if y.size == 0:
        return float("nan")
    return float(np.mean((y_pred - y) ** 2))


def _normalised_metric_special_value(y_pred: np.ndarray, y: np.ndarray, perfect: float, worst: float) -> float | None:
    """Return the special value of [r2][SRToolkit.utils.measures.r2] / [nrmse][SRToolkit.utils.measures.nrmse], if any.

    Checked in order: ``nan`` for empty input, a non-finite target or a ``nan`` prediction; for
    constant ``y``, ``perfect`` if every prediction is exact, else ``worst``; otherwise ``None``
    (the regular formula applies, giving ``worst`` for an infinite prediction).
    """
    if y.size == 0 or not np.all(np.isfinite(y)) or np.any(np.isnan(y_pred)):
        return float("nan")
    if np.all(y == y[0]):
        return perfect if np.all(y_pred == y) else worst
    return None


def mse(predict: PredictFn, X: np.ndarray, y: np.ndarray) -> float:
    """Return the mean squared error of a model's predictions.

    Args:
        predict: Callable mapping ``X`` to predictions of shape ``(n_samples,)``.
        X: Input data of shape ``(n_samples, n_features)``.
        y: Targets of shape ``(n_samples,)``.

    Returns:
        ``mean((predict(X) - y) ** 2)``, ``>= 0``; lower is better. ``nan`` if there are no samples
        or an error ``predict(X) - y`` is ``nan``; otherwise ``inf`` if an error is infinite.

    Raises:
        ValueError: If ``predict(X)`` or ``y`` is not 1-D of length ``n_samples``.

    See Also:
        - [rmse][SRToolkit.utils.measures.rmse]: the same error in the units of ``y``.

    Examples:
        >>> mse(lambda X: X[:, 0], np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 4.0]))
        0.3333333333333333
    """
    y_pred, y = _predictions_and_targets(predict, X, y)
    with np.errstate(all="ignore"):
        return _mean_squared_error(y_pred, y)


def rmse(predict: PredictFn, X: np.ndarray, y: np.ndarray) -> float:
    """Return the root-mean-square error of a model's predictions.

    Args:
        predict: Callable mapping ``X`` to predictions of shape ``(n_samples,)``.
        X: Input data of shape ``(n_samples, n_features)``.
        y: Targets of shape ``(n_samples,)``.

    Returns:
        ``sqrt(mean((predict(X) - y) ** 2))``, ``>= 0``; lower is better. ``nan`` if there are no
        samples or an error ``predict(X) - y`` is ``nan``; otherwise ``inf`` if an error is infinite.

    Raises:
        ValueError: If ``predict(X)`` or ``y`` is not 1-D of length ``n_samples``.

    See Also:
        - [mse][SRToolkit.utils.measures.mse]: the squared error, without the root.
        - [nrmse][SRToolkit.utils.measures.nrmse]: RMSE normalised by the spread of ``y``.

    Examples:
        >>> rmse(lambda X: X[:, 0], np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 4.0]))
        0.5773502691896257
    """
    y_pred, y = _predictions_and_targets(predict, X, y)
    with np.errstate(all="ignore"):
        return float(np.sqrt(_mean_squared_error(y_pred, y)))


def mae(predict: PredictFn, X: np.ndarray, y: np.ndarray) -> float:
    """Return the mean absolute error of a model's predictions.

    Args:
        predict: Callable mapping ``X`` to predictions of shape ``(n_samples,)``.
        X: Input data of shape ``(n_samples, n_features)``.
        y: Targets of shape ``(n_samples,)``.

    Returns:
        ``mean(abs(predict(X) - y))``, ``>= 0``; lower is better. ``nan`` if there are no samples or
        an error ``predict(X) - y`` is ``nan``; otherwise ``inf`` if an error is infinite.

    Raises:
        ValueError: If ``predict(X)`` or ``y`` is not 1-D of length ``n_samples``.

    See Also:
        - [rmse][SRToolkit.utils.measures.rmse]: penalises large errors more.

    Examples:
        >>> mae(lambda X: X[:, 0], np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 4.0]))
        0.3333333333333333
    """
    y_pred, y = _predictions_and_targets(predict, X, y)
    if y.size == 0:
        return float("nan")
    with np.errstate(all="ignore"):
        return float(np.mean(np.abs(y_pred - y)))


def r2(predict: PredictFn, X: np.ndarray, y: np.ndarray) -> float:
    """Return the coefficient of determination R² of a model's predictions.

    Args:
        predict: Callable mapping ``X`` to predictions of shape ``(n_samples,)``.
        X: Input data of shape ``(n_samples, n_features)``.
        y: Targets of shape ``(n_samples,)``.

    Returns:
        ``1 - SS_res / SS_tot``, with ``SS_res = sum((y - predict(X)) ** 2)`` and
        ``SS_tot = sum((y - mean(y)) ** 2)``; at most 1, higher is better. ``nan`` if there are no
        samples, a target is not finite or a prediction is ``nan``; ``-inf`` if a prediction is
        infinite. If all targets are equal: ``1.0`` if every prediction equals its target exactly,
        else ``-inf``.

    Raises:
        ValueError: If ``predict(X)`` or ``y`` is not 1-D of length ``n_samples``.

    See Also:
        - [nrmse][SRToolkit.utils.measures.nrmse]: a normalised error, lower is better.

    Examples:
        >>> r2(lambda X: X[:, 0], np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 4.0]))
        0.7857142857142857
    """
    y_pred, y = _predictions_and_targets(predict, X, y)
    special = _normalised_metric_special_value(y_pred, y, perfect=1.0, worst=-np.inf)
    if special is not None:
        return special
    with np.errstate(all="ignore"):
        return float(1 - np.sum((y - y_pred) ** 2) / np.sum((y - np.mean(y)) ** 2))


def nrmse(predict: PredictFn, X: np.ndarray, y: np.ndarray) -> float:
    """Return the root-mean-square error of a model's predictions, normalised by the spread of the targets.

    Args:
        predict: Callable mapping ``X`` to predictions of shape ``(n_samples,)``.
        X: Input data of shape ``(n_samples, n_features)``.
        y: Targets of shape ``(n_samples,)``.

    Returns:
        ``rmse / std(y)``, with the population standard deviation (``ddof=0``); ``>= 0``, lower is
        better. ``nan`` if there are no samples, a target is not finite or a prediction is ``nan``;
        ``inf`` if a prediction is infinite. If all targets are equal: ``0.0`` if every prediction
        equals its target exactly, else ``inf``.

    Raises:
        ValueError: If ``predict(X)`` or ``y`` is not 1-D of length ``n_samples``.

    See Also:
        - [rmse][SRToolkit.utils.measures.rmse]: the unnormalised error.
        - [r2][SRToolkit.utils.measures.r2]: the coefficient of determination, higher is better.

    Examples:
        >>> nrmse(lambda X: X[:, 0], np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 4.0]))
        0.46291004988627577
    """
    y_pred, y = _predictions_and_targets(predict, X, y)
    special = _normalised_metric_special_value(y_pred, y, perfect=0.0, worst=np.inf)
    if special is not None:
        return special
    with np.errstate(all="ignore"):
        return float(np.sqrt(np.mean((y - y_pred) ** 2)) / np.std(y))


REGRESSION_METRICS: Mapping[str, Callable[[PredictFn, np.ndarray, np.ndarray], float]] = MappingProxyType(
    {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "nrmse": nrmse,
    }
)
"""Read-only mapping from name to built-in regression metric.

[Evaluator.get_metric][SRToolkit.evaluation.evaluator.Evaluator.get_metric] uses it to resolve a
metric given by name. To use another metric, pass a callable ``metric(predict, X, y) -> float``
instead of a name.
"""
