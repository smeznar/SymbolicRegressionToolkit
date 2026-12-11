"""Specification tests for SRToolkit.utils.measures.

Expected values come from the docstrings (hand-computed, analytic, or from a trusted reference such
as scipy), never from the current output of the code. Every test states its reason: clause (a
documented behaviour), boundary (an edge of the documented input domain), or implied (a contract
users rely on without it being written). Known bugs are recorded as strict xfails, one per bug.
"""

import warnings

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.stats import wasserstein_distance
from strategies import infix_expressions, matrix_pairs, regression_data

from SRToolkit.dataset.sampling import LogUniformSampling, Sampler, UniformSampling
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_tree import ExpressionParseError, tokens_to_tree
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.measures import (
    REGRESSION_METRICS,
    bed,
    create_behavior_matrix,
    edit_distance,
    mae,
    mse,
    nrmse,
    r2,
    rmse,
    tree_edit_distance,
)
from SRToolkit.utils.symbol_library import SymbolLibrary

FAST = settings(max_examples=25)

LIB = SymbolLibrary.default_symbols()
LIB31 = SymbolLibrary.default_symbols(num_variables=31)
X31 = np.arange(31.0).reshape(1, 31)
NOTATIONS = ["infix", "prefix", "postfix"]
X3 = np.array([[0.0], [1.0], [3.0]])
NAN, INF = np.nan, np.inf
X012 = np.array([[0.0], [1.0], [2.0]])

# ppf maps u in [0, 1) to 10 ** (2 * u), so u = log10(x) / 2.
LOG_PRIOR = LogUniformSampling(1, 100)


class TwoPointSampler(Sampler):
    """A user-defined prior without ppf: draws 7.0 or 11.0."""

    def __call__(self, sample_size, rng=None):
        return rng.choice([7.0, 11.0], sample_size)

    def to_dict(self):
        return {"sampler_class": "test_measures.TwoPointSampler"}

    @classmethod
    def from_dict(cls, d):
        return cls()


def ex(tokens, *specs, sl=LIB):
    return Expression(tokens, sl, specs)


def naive_levenshtein(a, b):
    """Reference Levenshtein distance (textbook dynamic programme)."""
    prev = list(range(len(b) + 1))
    for i, ta in enumerate(a, 1):
        cur = [i]
        for j, tb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ta != tb)))
        prev = cur
    return prev[-1]


def scipy_bed(m1, m2):
    """Reference BED: mean over rows of scipy's 1-D Wasserstein distance, after dropping nan."""
    return np.mean([wasserstein_distance(u[~np.isnan(u)], v[~np.isnan(v)]) for u, v in zip(m1, m2)])


def constant_predictor(values):
    values = np.asarray(values, dtype=float)
    return lambda X: values


def ser(tokens, notation):
    return tokens_to_tree(tokens, LIB).to_list(LIB, notation=notation)


class TestEditDistance:
    @pytest.mark.parametrize(
        "a, b, notation, expected",
        [
            # postfix X_0 X_1 +  vs  X_0 X_1 *
            (["X_0", "+", "X_1"], ["X_0", "*", "X_1"], "postfix", 1),
            # postfix X_0 X_1 +  vs  X_1 X_0 +: two substitutions
            (["X_0", "+", "X_1"], ["X_1", "+", "X_0"], "postfix", 2),
            # postfix X_0  vs  X_0 1 +: two insertions
            (["X_0"], ["X_0", "+", "1"], "postfix", 2),
            # X_0 sin / sin X_0 / sin ( X_0 )  vs  X_0
            (["sin", "(", "X_0", ")"], ["X_0"], "postfix", 1),
            (["sin", "(", "X_0", ")"], ["X_0"], "prefix", 1),
            (["sin", "(", "X_0", ")"], ["X_0"], "infix", 3),
            (["(", "X_0", ")", "+", "1"], ["X_0", "+", "1"], "infix", 0),
            # labelled C_1 and bare C are different tokens
            (["C_1", "*", "X_0"], ["C", "*", "X_0"], "postfix", 1),
            # X_0 X_1 X_2 + *  vs  X_1 X_2 + X_3 *: delete X_0, insert X_3 (all 5 positions differ)
            (["X_0", "*", "(", "X_1", "+", "X_2", ")"], ["(", "X_1", "+", "X_2", ")", "*", "X_3"], "postfix", 2),
        ],
        ids=[
            "substitution",
            "operand-order",
            "insertions",
            "function-postfix",
            "function-prefix",
            "function-infix-parentheses",
            "redundant-parentheses",
            "labelled-vs-bare-constant",
            "deletion-and-insertion",
        ],
    )
    def test_edit_distance_hand_computed(self, a, b, notation, expected):
        """Token edits in the chosen notation cost 1 each. (clause, detail)"""
        # detail (decided): a labelled constant C_1 is a different token from a bare C.
        assert edit_distance(a, b, notation=notation) == expected

    @FAST
    @given(a=infix_expressions(), b=infix_expressions(), notation=st.sampled_from(NOTATIONS))
    def test_edit_distance_is_levenshtein_of_serialisations(self, a, b, notation):
        """Symmetric Levenshtein distance of the serialisations. (clause)"""
        expected = naive_levenshtein(ser(a, notation), ser(b, notation))
        assert edit_distance(a, b, notation=notation) == edit_distance(b, a, notation=notation) == expected

    def test_edit_distance_unknown_notation_raises(self):
        """An unknown notation raises ValueError naming notation. (clause)"""
        with pytest.raises(ValueError, match="notation"):
            edit_distance(["X_0"], ["X_0"], notation="polish")


class TestTreeEditDistance:
    @pytest.mark.parametrize(
        "a, b, expected",
        [
            (["X_0", "+", "X_1"], ["X_0", "*", "X_1"], 1),
            # children are ordered: both leaves relabelled
            (["X_0", "-", "X_1"], ["X_1", "-", "X_0"], 2),
            (["sin", "(", "X_0", ")"], ["X_0"], 1),
            (["sin", "(", "X_0", ")"], ["cos", "(", "X_0", ")"], 1),
            (["(", "X_0", ")", "+", "1"], ["X_0", "+", "1"], 0),
            # labelled C_1 and bare C are different node labels
            (["C_1", "*", "X_0"], ["C", "*", "X_0"], 1),
        ],
        ids=["relabel", "ordered-children", "delete", "relabel-function", "parentheses", "labelled-vs-bare"],
    )
    def test_tree_edit_distance_hand_computed(self, a, b, expected):
        """Node insert, delete and relabel cost 1 each. (clause, detail)"""
        # detail (decided): a labelled constant C_1 is a different node from a bare C.
        assert tree_edit_distance(a, b) == expected

    @FAST
    @given(a=infix_expressions(), b=infix_expressions(), c=infix_expressions())
    def test_tree_edit_distance_is_a_metric(self, a, b, c):
        """Symmetric, 0 iff equal trees, triangle inequality. (implied)"""
        ab, ba, bc, ac = (tree_edit_distance(*p) for p in [(a, b), (b, a), (b, c), (a, c)])
        assert ab == ba
        assert (ab == 0) == (ser(a, "postfix") == ser(b, "postfix"))
        assert ac <= ab + bc
        assert ab <= len(ser(a, "postfix")) + len(ser(b, "postfix"))


EXPR_CALLS = {
    "edit_distance-expr1": (lambda e, **kw: edit_distance(e, ["X_0"], **kw), "expr1"),
    "edit_distance-expr2": (lambda e, **kw: edit_distance(["X_0"], e, **kw), "expr2"),
    "tree_edit_distance-expr1": (lambda e, **kw: tree_edit_distance(e, ["X_0"], **kw), "expr1"),
    "tree_edit_distance-expr2": (lambda e, **kw: tree_edit_distance(["X_0"], e, **kw), "expr2"),
    "create_behavior_matrix": (lambda e, **kw: create_behavior_matrix(e, X31, **kw), "expr"),
    "bed-expr1": (lambda e, **kw: bed(e, ["X_0"], X31, **kw), "expr1"),
    "bed-expr2": (lambda e, **kw: bed(["X_0"], e, X31, **kw), "expr2"),
}

# X_30 vs X_30 + 1: postfix X_30  vs  X_30 1 +; at X_30 = 30 the outputs are 30 and 31.
USES_X30 = {
    "edit_distance": (lambda a, b, **kw: edit_distance(a, b, **kw), 2),
    "tree_edit_distance": (lambda a, b, **kw: tree_edit_distance(a, b, **kw), 2),
    "create_behavior_matrix": (
        lambda a, b, **kw: create_behavior_matrix(b, X31, num_consts_sampled=2, **kw),
        [[31.0, 31.0]],
    ),
    "bed": (lambda a, b, **kw: bed(a, b, X31, **kw), 1.0),
}
X30_TOKENS = (["X_30"], ["X_30", "+", "1"])


def resolve_by_argument(call):
    return call(*X30_TOKENS, symbol_library=LIB31)


def resolve_by_context(call):
    with LIB31:
        return call(*X30_TOKENS)


def resolve_by_expression_library(call):
    return call(*(Expression(t, LIB31) for t in X30_TOKENS))


def resolve_by_module_default(call):
    SymbolLibrary.set_default(LIB31)
    return call(*X30_TOKENS)


class TestSharedExpressionInputs:
    @pytest.mark.parametrize("call, name", list(EXPR_CALLS.values()), ids=list(EXPR_CALLS))
    @pytest.mark.parametrize("bad", ["X_0+1", ["X_0", "+", 1], {"X_0"}], ids=["string", "list-with-int", "set"])
    def test_unsupported_expression_type_raises(self, call, name, bad):
        """A non-token-list, non-Expression raises TypeError naming it. (clause)"""
        with pytest.raises(TypeError, match=name):
            call(bad)

    @pytest.mark.parametrize("call, name", list(EXPR_CALLS.values()), ids=list(EXPR_CALLS))
    @pytest.mark.parametrize("bad", [[], ["X_0", "+"], ["X_30"]], ids=["empty", "malformed", "unknown-symbol"])
    def test_unparsable_expression_raises(self, call, name, bad):
        """Empty, malformed or unknown-symbol input raises a parse error. (clause)"""
        with pytest.raises(ExpressionParseError):
            call(bad)

    @pytest.mark.parametrize(
        "call",
        [
            lambda e: edit_distance(e, ["X_0", "+", "1"]),
            lambda e: tree_edit_distance(e, ["X_0", "+", "1"]),
            lambda e: create_behavior_matrix(e, X3, seed=5),
            lambda e: bed(e, ["sin", "(", "X_0", ")"], X3, seed=5),
        ],
        ids=["edit_distance", "tree_edit_distance", "create_behavior_matrix", "bed"],
    )
    def test_expression_input_equals_token_list(self, call):
        """An Expression gives the same result as its token list. (clause)"""
        tokens = ["X_0", "*", "C", "+", "C"]
        np.testing.assert_array_equal(call(Expression(tokens, LIB)), call(tokens))

    @pytest.mark.parametrize("call, expected", list(USES_X30.values()), ids=list(USES_X30))
    @pytest.mark.parametrize(
        "resolve",
        [resolve_by_argument, resolve_by_context, resolve_by_expression_library, resolve_by_module_default],
        ids=["argument", "active-context", "expression-library", "module-default"],
    )
    def test_symbol_library_resolution(self, call, expected, resolve):
        """Given, active, Expression's own or default library is used. (clause)"""
        np.testing.assert_array_equal(resolve(call), expected)

    @pytest.mark.parametrize("call, expected", list(USES_X30.values()), ids=list(USES_X30))
    def test_given_library_overrides_expression_library(self, call, expected):
        """A given library also reads an Expression's tokens. (clause)"""
        with pytest.raises(ExpressionParseError):
            call(*(Expression(t, LIB31) for t in X30_TOKENS), symbol_library=SymbolLibrary.default_symbols())


class TestCreateBehaviorMatrix:
    @pytest.mark.parametrize("n, k", [(5, 3), (1, 1), (0, 4)], ids=["5x3", "1x1", "no-points"])
    def test_shape_is_points_by_constant_samples(self, n, k):
        """Shape is (n_samples, num_consts_sampled). (clause, boundary, detail)"""
        # detail (decided): X with 0 rows is allowed and gives (0, num_consts_sampled).
        M = create_behavior_matrix(["X_0", "+", "C"], np.zeros((n, 1)), num_consts_sampled=k, seed=0)
        assert M.shape == (n, k)

    def test_columns_are_expression_at_x_per_constant(self):
        """Column j is the expression at X with constant vector j. (clause)"""
        M = create_behavior_matrix(["X_0", "+", "C"], X012, num_consts_sampled=4, consts_bounds=(1, 2), seed=0)
        np.testing.assert_allclose(M - M[0], [[0.0] * 4, [1.0] * 4, [2.0] * 4])
        assert np.all((M[0] >= 1) & (M[0] <= 2))

    def test_free_constants_are_latin_hypercube_samples(self):
        """Each free constant has one sample per stratum. (clause)"""
        # C*X_0 + C at X_0 = 0 and 1: row 0 is the second C, row 1 - row 0 the first.
        M = create_behavior_matrix(
            ["C", "*", "X_0", "+", "C"], np.array([[0.0], [1.0]]), num_consts_sampled=10, consts_bounds=(0, 10), seed=0
        )
        np.testing.assert_array_equal(np.sort(np.floor(M[0])), np.arange(10.0))
        np.testing.assert_array_equal(np.sort(np.floor(M[1] - M[0])), np.arange(10.0))

    def test_repeated_label_is_one_constant(self):
        """A label occurring twice is one sampled constant. (implied)"""
        # c*1 + c = 2c and c*3 + c = 4c
        M = create_behavior_matrix(
            ["C_1", "*", "X_0", "+", "C_1"], np.array([[1.0], [3.0]]), num_consts_sampled=8, seed=0
        )
        np.testing.assert_allclose(M[1], 2 * M[0])

    @pytest.mark.parametrize(
        "expr, kwargs",
        [
            (ex(["C_0"], Constant(label="C_0", prior=LOG_PRIOR)), {}),
            (ex(["C_0"], Constant(label="C_0", prior=LOG_PRIOR, bounds=(1, 2), value=1.5)), {}),
            (["C"], {"default_constant": Constant(prior=LOG_PRIOR, bounds=(1, 100)), "consts_bounds": (1, 1)}),
        ],
        ids=["spec-outside-default-bounds", "spec-bounds-and-value-ignored", "default-replaces-consts-bounds"],
    )
    def test_prior_maps_a_stratified_sample_through_its_ppf(self, expr, kwargs):
        """Free constants are LHS samples mapped through the prior's ppf. (clause)"""
        # Inverse ppf u = log10(x) / 2 hits each 1/8 slice; the samples leave the bounds (-5, 5) / (1, 2).
        B = create_behavior_matrix(expr, np.zeros((1, 1)), num_consts_sampled=8, seed=0, **kwargs)
        assert np.all((B >= 1) & (B < 100))
        np.testing.assert_array_equal(np.sort(np.floor(8 * np.log10(B[0]) / 2)), np.arange(8))

    def test_fixed_and_free_constants(self):
        """Fixed constants keep their value, free ones are sampled. (clause)"""
        # Labels are [None, "C_1", "C_0"]; the specs are given as C_0, C_1. Rows: X=(0,0) -> c,
        # X=(1,0) -> c + c_1, X=(0,1) -> c + 5.
        X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        specs = [Constant(label="C_0", value=5.0, fixed=True), Constant(label="C_1")]
        B = create_behavior_matrix(
            ex(["C", "+", "C_1", "*", "X_0", "+", "C_0", "*", "X_1"], *specs),
            X,
            num_consts_sampled=8,
            consts_bounds=(0, 1),
            seed=0,
        )
        np.testing.assert_allclose(B[2] - B[0], np.full(8, 5.0))
        np.testing.assert_array_equal(np.sort(np.floor(8 * B[0])), np.arange(8))
        np.testing.assert_array_equal(np.sort(np.floor(8 * (B[1] - B[0]))), np.arange(8))

    @pytest.mark.parametrize(
        "expr, k, expected",
        [
            (["X_0", "*", "X_0", "+", "1"], 3, np.repeat([[1.0], [2.0], [5.0]], 3, axis=1)),
            (
                Expression(["X_0", "*", "X_0", "+", "C_1"], LIB, [Constant(label="C_1", value=1.0, fixed=True)]),
                1,
                [[1.0], [2.0], [5.0]],
            ),
            # 9.81 lies outside the default bounds (-5, 5) and is used as is
            (
                Expression(["X_0", "*", "X_0", "+", "C_1"], LIB, [Constant(label="C_1", value=9.81, fixed=True)]),
                1,
                [[9.81], [10.81], [13.81]],
            ),
        ],
        ids=["no-constants", "fixed-constant-one-column", "fixed-constant-outside-default-bounds"],
    )
    def test_constant_free_columns_equal_direct_evaluation(self, expr, k, expected):
        """Without free constants every column is the same. (clause, boundary)"""
        M = create_behavior_matrix(expr, X012, num_consts_sampled=k)
        np.testing.assert_allclose(M, expected, rtol=1e-15)

    def test_seed_controls_sampling(self):
        """Same seed same matrix; other seed or None differs. (clause)"""

        def call(seed):
            return create_behavior_matrix(["C", "*", "X_0"], X012, seed=seed)

        np.testing.assert_array_equal(call(0), call(0))
        assert not np.array_equal(call(0), call(1))
        assert not np.array_equal(call(None), call(None))

    @pytest.mark.parametrize("backend", ["stack_py", "codegen"])
    def test_backends_agree(self, backend):
        """All backends give the same values, non-finite ones too. (clause)"""
        expr = ["log", "(", "C", "*", "X_0", ")", "/", "X_0"]
        X = np.array([[-1.0], [0.0], [0.5], [2.0]])
        np.testing.assert_allclose(
            create_behavior_matrix(expr, X, seed=0, backend=backend), create_behavior_matrix(expr, X, seed=0)
        )

    def test_non_finite_outputs_kept_without_warnings(self):
        """nan/inf outputs kept; no warnings; NumPy settings intact. (clause)"""
        X = np.array([[0.0, 1000.0], [-1.0, -1000.0]])
        with warnings.catch_warnings(), np.errstate(all="raise"):
            warnings.simplefilter("error")
            before = np.geterr()
            inv = create_behavior_matrix(["1", "/", "X_0"], X, num_consts_sampled=2)
            log = create_behavior_matrix(["ln", "(", "X_0", ")"], X, num_consts_sampled=2)
            exp = create_behavior_matrix(["exp", "(", "X_1", ")"], X, num_consts_sampled=2)
            bed(["1", "/", "X_0"], ["X_0"], X)
            assert np.geterr() == before
        np.testing.assert_array_equal(inv, [[INF, INF], [-1.0, -1.0]])
        np.testing.assert_array_equal(log, [[-INF, -INF], [NAN, NAN]])
        np.testing.assert_array_equal(exp, [[INF, INF], [0.0, 0.0]])

    @pytest.mark.parametrize(
        "call",
        [
            lambda b: create_behavior_matrix(["C"], X3, consts_bounds=b),
            lambda b: bed(["C"], ["X_0"], X3, consts_bounds=b),
        ],
        ids=["create_behavior_matrix", "bed"],
    )
    @pytest.mark.parametrize(
        "bounds", [(1,), 5, (1, "a"), (1, 2, 3)], ids=["one-value", "scalar", "string", "three-values"]
    )
    def test_consts_bounds_not_a_pair_raises(self, call, bounds):
        """consts_bounds that is not a real pair raises TypeError. (clause)"""
        with pytest.raises(TypeError, match="consts_bounds"):
            call(bounds)

    @pytest.mark.parametrize(
        "expr, X, kwargs, match",
        [
            (["X_0"], np.zeros(3), {}, r"\bX\b"),
            (["X_0", "+", "X_1"], np.zeros((3, 1)), {}, r"\bX\b"),
            (["C"], X3, {"num_consts_sampled": 0}, "num_consts_sampled"),
            (["C"], X3, {"consts_bounds": (1, 1)}, "consts_bounds"),
            (["C"], X3, {"consts_bounds": (2, 1)}, "consts_bounds"),
            (["C"], X3, {"consts_bounds": (0, INF)}, "consts_bounds"),
            (["C"], X3, {"backend": "foo"}, "backend"),
            (
                ["C"],
                X3,
                {"default_constant": Constant(label="C_1", prior=UniformSampling(0, 1), bounds=(0, 1))},
                "default_constant",
            ),
            (["C"], X3, {"default_constant": Constant(value=1.0, fixed=True)}, "default_constant"),
            (["C"], X3, {"default_constant": Constant(bounds=(0, 1))}, "default_constant"),
            (Expression(["C_1"], LIB, [Constant(label="C_1", value=10.0)]), X3, {}, "C_1"),
        ],
        ids=[
            "X-1d",
            "X-missing-column",
            "no-constant-samples",
            "consts_bounds-empty",
            "consts_bounds-reversed",
            "consts_bounds-infinite",
            "unknown-backend",
            "default_constant-labelled",
            "default_constant-fixed",
            "default_constant-no-prior",
            "spec-value-outside-default-bounds",
        ],
    )
    def test_invalid_arguments_raise(self, expr, X, kwargs, match):
        """Invalid arguments raise ValueError naming them. (clause, detail)"""
        # detail (decided): these are the exact ValueError triggers.
        with pytest.raises(ValueError, match=match) as exc:
            create_behavior_matrix(expr, X, **kwargs)
        assert not isinstance(exc.value, ExpressionParseError)

    def test_prior_without_ppf_drawn_with_seed(self):
        """A prior without ppf is drawn with the seeded generator. (detail)"""
        # detail (decided): such a prior is sampled directly (independent draws), reproducibly.
        expr = Expression(["C_1"], LIB, [Constant(label="C_1", prior=TwoPointSampler())])
        M = create_behavior_matrix(expr, np.zeros((1, 1)), num_consts_sampled=32, seed=0)
        assert set(np.unique(M)) == {7.0, 11.0}
        np.testing.assert_array_equal(M, create_behavior_matrix(expr, np.zeros((1, 1)), num_consts_sampled=32, seed=0))
        # equal draws for seeds 0 and 1 have probability 2 ** -32
        assert not np.array_equal(M, create_behavior_matrix(expr, np.zeros((1, 1)), num_consts_sampled=32, seed=1))


M_A = np.array([[0.0, 1.0], [2.0, 2.0]])
M_B = np.array([[1.0, 2.0], [2.0, 2.0]])


class TestBed:
    @pytest.mark.parametrize(
        "a, b, X, expected",
        [
            # |x - 2x| at 0, 1, 3
            (["X_0"], ["2", "*", "X_0"], X3, 4 / 3),
            # |x^2 - x| at 0, 1, 2
            (["X_0", "*", "X_0"], ["X_0"], X012, 2 / 3),
        ],
        ids=["linear", "square"],
    )
    def test_bed_hand_computed_at_x(self, a, b, X, expected):
        """Mean over points of W1 between rows at X. (clause)"""
        assert bed(a, b, X) == pytest.approx(expected)

    @pytest.mark.parametrize(
        "m1, m2, expected",
        [
            # rows: W1({0,1},{1,2}) = 1 and 0
            (M_A, M_B, 0.5),
            # CDFs 2/3 vs 1/3 on [0, 1)
            (np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 1.0]]), 1 / 3),
            (np.array([[0.0, 2.0]]), np.array([[0.0, 0.0, 2.0, 2.0]]), 0.0),
            # half the mass moves from 0 to 2
            (np.array([[0.0]]), np.array([[0.0, 2.0]]), 1.0),
        ],
        ids=["two-rows", "cdf-gap", "different-widths-same-distribution", "different-widths"],
    )
    def test_bed_hand_computed_for_matrices(self, m1, m2, expected):
        """Two matrices, also of different widths. (clause)"""
        assert bed(m1, m2) == pytest.approx(expected)

    @FAST
    @given(pair=matrix_pairs())
    def test_bed_matches_scipy_wasserstein(self, pair):
        """BED equals the mean of scipy's per-row W1. (clause)"""
        m1, m2 = pair
        expected = np.mean([wasserstein_distance(u, v) for u, v in zip(m1, m2)])
        assert bed(m1, m2) == pytest.approx(expected, rel=1e-9, abs=1e-9)

    def test_wide_matrices_processed_in_chunks_match_scipy(self):
        """Rows split into chunks give the scipy value. (implied)"""
        # k = 3000 forces chunks of 2 rows: 7 rows give three full chunks and a partial one.
        rng = np.random.default_rng(0)
        m1, m2 = rng.normal(size=(7, 3000)), rng.normal(0.5, 2.0, size=(7, 3000))
        assert bed(m1, m2) == pytest.approx(scipy_bed(m1, m2), rel=1e-9)

    def test_matrix_in_place_of_expression(self):
        """A behavior matrix stands in for its expression. (clause)"""
        e1, e2 = ["X_0", "*", "X_0"], ["sin", "(", "X_0", ")"]
        m1, m2 = (
            create_behavior_matrix(e1, X3, num_consts_sampled=4),
            create_behavior_matrix(e2, X3, num_consts_sampled=4),
        )
        expected = bed(e1, e2, X3)
        assert bed(m1, e2, X3) == pytest.approx(expected)
        assert bed(e1, m2, X3) == pytest.approx(expected)
        assert bed(m1, m2) == pytest.approx(expected)

    @pytest.mark.parametrize("n", [1, 64], ids=["one-point", "default-count"])
    def test_sampled_points_lie_in_domain_bounds(self, n):
        """Points are drawn per variable from domain_bounds. (clause, boundary)"""
        # |X_1 - 2 X_1| = X_1, so BED is the mean of the sampled X_1 values (width 0.5, not 1, so
        # scaling by the width matters).
        result = bed(["X_1"], ["X_1", "+", "X_1"], num_points_sampled=n, domain_bounds=[(-100, -99), (2, 2.5)], seed=0)
        assert 2 <= result <= 2.5

    @pytest.mark.parametrize(
        "expr, kwargs, low, high",
        [
            (["C"], {"consts_bounds": (1, 2), "num_consts_sampled": 1}, 1.0, 2.0),
            # one LHS sample per stratum [1 + i/10, 1 + (i+1)/10): mean within 0.05 of 1.5
            (["C"], {"consts_bounds": (1, 2), "num_consts_sampled": 10}, 1.45, 1.55),
            (
                ["C"],
                {"default_constant": uniform_default((1, 2)), "consts_bounds": (50, 60), "num_consts_sampled": 10},
                1.45,
                1.55,
            ),
            (
                Expression(["C_1"], LIB, [Constant(label="C_1", prior=UniformSampling(10, 11))]),
                {"num_consts_sampled": 10},
                10.45,
                10.55,
            ),
        ],
        ids=["consts_bounds-one-sample", "consts_bounds-ten-samples", "default_constant", "own-spec"],
    )
    def test_constants_follow_priors(self, expr, kwargs, low, high):
        """Constants come from the documented priors and count. (clause)"""
        # Against X_0 = 0, BED is the mean of the sampled (positive) constants.
        assert low <= bed(expr, ["X_0"], np.zeros((1, 1)), seed=0, **kwargs) <= high

    @pytest.mark.parametrize("points", [{"X": X3}, {"domain_bounds": [(-2, 2)]}], ids=["at-X", "sampled-points"])
    def test_seeded_bed_deterministic_symmetric_zero_on_self(self, points):
        """With a seed: repeatable, symmetric, 0 for itself. (clause)"""
        e1 = Expression(["C_1", "*", "X_0"], LIB, [Constant(label="C_1", prior=UniformSampling(0, 1))])
        e2 = Expression(["C_1", "+", "X_0"], LIB, [Constant(label="C_1", prior=UniformSampling(2, 3))])
        d = bed(e1, e2, seed=3, **points)
        assert d > 0
        assert bed(e1, e2, seed=3, **points) == d
        assert bed(e2, e1, seed=3, **points) == pytest.approx(d)
        assert bed(e1, e1, seed=3, **points) == 0.0
        assert bed(e2, e2, seed=3, **points) == 0.0

    @pytest.mark.parametrize(
        "expr1, expr2, kwargs, low, high",
        [
            (
                ex(["C_0"], Constant(label="C_0", value=1.0, fixed=True)),
                ex(["2", "*", "C_0"], Constant(label="C_0", value=3.0, fixed=True)),
                {},
                5.0,
                5.0,
            ),
            (
                ex(["C_0"], Constant(label="C_0", value=2.0, fixed=True)),
                ["C_0"],
                {"consts_bounds": (0, 1), "num_consts_sampled": 4},
                1.375,
                1.625,
            ),
        ],
        ids=["each-side-its-own-spec", "spec-on-one-side-only"],
    )
    def test_each_expression_uses_its_own_specs(self, expr1, expr2, kwargs, low, high):
        """Each expression's specs apply to it only. (clause)"""
        # Row 1: |1 - 2 * 3| = 5 (swapped specs would give |3 - 2 * 1| = 1). Row 2: W1 from the point
        # mass 2 to 4 LHS samples in [0, 1) is 2 - their mean, which lies in [3/8, 5/8).
        value = bed(expr1, expr2, X3, seed=0, **kwargs)
        assert low <= value <= high

    def test_unseeded_or_reseeded_bed_varies(self):
        """seed=None: bed(e, e) > 0; other seeds give other values. (clause)"""
        assert bed(["C", "*", "X_0"], ["C", "*", "X_0"], X3) > 0
        assert bed(["C", "*", "X_0"], ["X_0"], X3, seed=0) != bed(["C", "*", "X_0"], ["X_0"], X3, seed=1)

    @pytest.mark.parametrize(
        "m1, m2, expected",
        [
            (np.array([[NAN, 0.0, 2.0]]), np.array([[0.0, 2.0]]), 0.0),
            # point 0 both empty -> 0, point 1 -> 2; both points count
            (np.array([[NAN], [0.0]]), np.array([[NAN], [2.0]]), 1.0),
            (np.array([[NAN]]), np.array([[0.0]]), INF),
            # W1({0, 1, 2}, {0, 1}): CDF gap |1/3 - 1/2| on [0, 1), |2/3 - 1| on [1, 2) -> 1/2
            (np.array([[0.0, 1.0, 2.0]]), np.array([[NAN, 0.0, 1.0]]), 0.5),
            (np.array([[INF, INF], [0.0, 0.0]]), np.array([[INF], [2.0]]), 1.0),
            (np.array([[INF]]), np.array([[0.0]]), INF),
        ],
        ids=[
            "nan-dropped",
            "both-empty-counts-as-zero",
            "one-empty-is-inf",
            "nan-dropped-from-expr2",
            "both-only-inf",
            "inf-vs-finite",
        ],
    )
    def test_bed_non_finite_rules(self, m1, m2, expected):
        """Non-finite outputs are dropped point by point, silently. (clause)"""
        with warnings.catch_warnings(), np.errstate(all="raise"):
            warnings.simplefilter("error")
            assert bed(m1, m2) == expected

    @pytest.mark.parametrize(
        "m1, m2",
        [
            (np.array([[INF, 0.0]]), np.array([[INF, 0.0]])),
            (np.array([[INF]]), np.array([[-INF]])),
            (np.array([[INF, 1.0]]), np.array([[1.0]])),
            (
                create_behavior_matrix(["C", "/", "X_0"], X3, seed=0),
                create_behavior_matrix(["C", "/", "X_0"], X3, seed=0),
            ),
        ],
        ids=["identical-rows", "opposite-infinities", "inf-dropped", "pole-in-identical-behavior"],
    )
    def test_infinite_outputs_dropped_like_nan(self, m1, m2):
        """±inf entries are dropped like nan, so bed(e, e) is 0. (regression)"""
        assert bed(m1, m2) == 0.0

    @pytest.mark.parametrize(
        "args, kwargs, match",
        [
            ((["X_0"], ["X_0"]), {}, "domain_bounds"),
            ((M_A, ["X_0"]), {"domain_bounds": [(0, 1)]}, r"\bX\b"),
            ((np.zeros((2, 3)), ["X_0"], X3), {}, "expr1 has 2 rows, but X has 3 points"),
            ((np.zeros((2, 3)), np.zeros((3, 3))), {}, "expr[12]"),
            ((np.zeros(3), ["X_0"], X3), {}, "expr1"),
            ((np.zeros((3, 0)), ["X_0"], X3), {}, "expr1"),
            ((["X_0"], ["X_0"], np.zeros((0, 1))), {}, r"\bX\b"),
            ((["X_0"], ["X_0"], np.zeros(3)), {}, r"\bX\b"),
            ((np.zeros((0, 2)), np.zeros((0, 2))), {}, "expr[12]"),
            ((["X_1"], ["X_0"], np.zeros((3, 1))), {}, r"\bX\b"),
            ((["X_1"], ["X_0"]), {"domain_bounds": [(0, 1)]}, "domain_bounds"),
            ((["X_0"], ["X_0"]), {"domain_bounds": [(0, 1)], "num_points_sampled": 0}, "num_points_sampled"),
            ((["X_0"], ["X_0"]), {"domain_bounds": [(1, 1)]}, "domain_bounds"),
            ((["C"], ["X_0"], X3), {"num_consts_sampled": 0}, "num_consts_sampled"),
            ((np.zeros((3, 2)), np.zeros((3, 2)), np.zeros((4, 1))), {}, "expr1"),
            ((["X_0"], ["X_0"], X3), {"backend": "fortran"}, "backend"),
        ],
        ids=[
            "no-points",
            "matrix-without-X",
            "matrix-rows-differ-from-X",
            "matrices-rows-differ",
            "matrix-1d",
            "matrix-no-columns",
            "X-no-rows",
            "x-not-2d",
            "matrices-no-rows",
            "X-missing-column",
            "domain_bounds-missing-variable",
            "no-points-sampled",
            "domain-interval-empty",
            "no-constant-samples",
            "two-matrices-rows-differ-from-X",
            "unknown-backend",
        ],
    )
    def test_bed_invalid_arguments_raise(self, args, kwargs, match):
        """Invalid arguments raise ValueError naming them. (clause, detail)"""
        # detail (decided): these are the exact ValueError triggers.
        with pytest.raises(ValueError, match=match) as exc:
            bed(*args, **kwargs)
        assert not isinstance(exc.value, ExpressionParseError)

    def test_ignored_inputs_do_not_change_bed(self):
        """X only checks rows for two matrices; X beats domain_bounds. (detail)"""
        # detail (decided): with two matrices X is used only for the row-count check, and
        # domain_bounds is ignored when X is given.
        X_random = np.random.default_rng(0).uniform(size=(2, 4))
        assert bed(M_A, M_B, X_random) == bed(M_A, M_B)
        e1, e2 = ["C", "*", "X_0"], ["X_0", "+", "C"]
        assert bed(e1, e2, X3, domain_bounds=[(100, 101)], seed=0) == bed(e1, e2, X3, seed=0)

    @pytest.mark.parametrize(
        "call, expected",
        [
            (
                lambda: bed(
                    ["C"],
                    ["X_0"],
                    np.zeros((1, 1)),
                    default_constant=uniform_default((1, 2)),
                    consts_bounds=(5, -5),
                    num_consts_sampled=1,
                    seed=0,
                ),
                (1.0, 2.0),
            ),
            (
                lambda: create_behavior_matrix(
                    ["C"],
                    np.zeros((1, 1)),
                    default_constant=uniform_default((1, 2)),
                    consts_bounds=(5, -5),
                    num_consts_sampled=1,
                    seed=0,
                ).item(),
                (1.0, 2.0),
            ),
            (lambda: bed(M_A, M_B, consts_bounds=(5, -5), domain_bounds=[(1, 0)]), (0.5, 0.5)),
            (lambda: bed(["X_0"], ["X_0", "+", "1"], X3, domain_bounds=[(1, 0)]), (1.0, 1.0)),
            (lambda: bed(["X_0"], ["X_0", "+", "1"], X3, num_points_sampled=0), (1.0, 1.0)),
            (lambda: bed(np.array([[0.0]]), np.array([[1.0]]), num_consts_sampled=0), (1.0, 1.0)),
        ],
        ids=[
            "bed-default_constant",
            "create_behavior_matrix-default_constant",
            "bed-two-matrices",
            "bed-with-X",
            "bed-zero-points-with-X",
            "bed-zero-constant-samples-two-matrices",
        ],
    )
    def test_unused_parameters_not_validated(self, call, expected):
        """Parameters that are not used are not validated. (detail)"""
        # detail (decided): consts_bounds and domain_bounds are validated only when used.
        assert expected[0] <= call() <= expected[1]


X_METRIC = np.array([[1.0], [2.0], [3.0], [8.0]])
Y_METRIC = np.array([0.0, 2.0, 4.0, 6.0])
ALL_METRICS = [mse, rmse, mae, r2, nrmse]
METRIC_IDS = ["mse", "rmse", "mae", "r2", "nrmse"]


def predict_first_column(X):
    return X[:, 0]


class TestRegressionMetrics:
    @pytest.mark.parametrize(
        "metric, expected",
        [
            # errors [1, 0, -1, 2]
            (mse, 6 / 4),
            (rmse, np.sqrt(1.5)),
            (mae, 4 / 4),
            # SS_res 6, SS_tot (y mean 3) 9 + 1 + 1 + 9 = 20
            (r2, 1 - 6 / 20),
            # std(y) = sqrt(20 / 4)
            (nrmse, np.sqrt(1.5 / 5)),
        ],
        ids=METRIC_IDS,
    )
    def test_metrics_hand_computed(self, metric, expected):
        """Documented formulas, returned as a Python float. (clause)"""
        result = metric(predict_first_column, X_METRIC, Y_METRIC)
        assert type(result) is float
        assert result == pytest.approx(expected)

    @FAST
    @given(data=regression_data())
    # A large negative R^2, where r2 and 1 - nrmse**2 differ by float rounding (2 ulp at ~-5e6).
    @example(data=(np.zeros((20, 1)), np.eye(1, 20)[0], np.full(20, 486.0)))
    # An error so small that its square underflows to 0, so rmse is 0 while mae is not.
    @example(data=(np.zeros((2, 1)), np.array([1.0, 0.0]), np.array([1.0, 1.39031617e-216])))
    def test_metrics_consistent(self, data):
        """Metrics match NumPy formulas and each other. (implied)"""
        X, y, y_pred = data
        predict = constant_predictor(y_pred)
        e = y_pred - y
        assert mse(predict, X, y) == pytest.approx(np.mean(e**2))
        assert mae(predict, X, y) == pytest.approx(np.mean(np.abs(e)))
        assert rmse(predict, X, y) == pytest.approx(np.sqrt(mse(predict, X, y)))
        assert nrmse(predict, X, y) == pytest.approx(rmse(predict, X, y) / np.std(y))
        assert r2(predict, X, y) == pytest.approx(1 - nrmse(predict, X, y) ** 2, rel=1e-9, abs=1e-9)
        assert mae(predict, X, y) <= rmse(predict, X, y) * (1 + 1e-12) + 1e-150

    @pytest.mark.parametrize(
        "y_pred, y, expected",
        [
            ([], [], (NAN, NAN, NAN)),
            ([NAN, 1.0], [0.0, 1.0], (NAN, NAN, NAN)),
            ([0.0, 1.0], [NAN, 1.0], (NAN, NAN, NAN)),
            ([INF, 1.0], [0.0, 1.0], (INF, INF, INF)),
            ([NAN, INF], [0.0, 0.0], (NAN, NAN, NAN)),
            ([INF], [INF], (NAN, NAN, NAN)),
            ([1e200], [0.0], (INF, INF, 1e200)),
            ([0.0, 1.0], [INF, 1.0], (INF, INF, INF)),
        ],
        ids=[
            "empty",
            "nan-prediction",
            "nan-target",
            "inf-prediction",
            "nan-beats-inf",
            "inf-minus-inf",
            "overflow",
            "inf-target",
        ],
    )
    def test_error_metrics_special_values(self, y_pred, y, expected):
        """(mse, rmse, mae) nan/inf rules. (clause, detail)"""
        # detail (decided): inf - inf is a nan error; an error too large to square gives inf.
        X = np.zeros((len(y), 1))
        args = (constant_predictor(y_pred), X, np.array(y, dtype=float))
        np.testing.assert_equal((mse(*args), rmse(*args), mae(*args)), expected)

    @pytest.mark.parametrize(
        "y_pred, y, expected",
        [
            ([], [], (NAN, NAN)),
            ([0.0, 1.0], [NAN, 1.0], (NAN, NAN)),
            ([0.0, 1.0], [INF, 1.0], (NAN, NAN)),
            ([NAN, 1.0], [0.0, 1.0], (NAN, NAN)),
            ([INF, 1.0], [0.0, 1.0], (-INF, INF)),
            ([3.0, 3.0], [3.0, 3.0], (1.0, 0.0)),
            ([3.0, 3.0 + 1e-12], [3.0, 3.0], (-INF, INF)),
            ([3.0], [3.0], (1.0, 0.0)),
            ([4.0], [3.0], (-INF, INF)),
            ([NAN, 3.0], [3.0, 3.0], (NAN, NAN)),
            ([INF, 1.0], [NAN, 1.0], (NAN, NAN)),
            ([0.1, 0.1, 0.1], [0.1, 0.1, 0.1], (1.0, 0.0)),
            ([0.1, 0.1, 0.2], [0.1, 0.1, 0.1], (-INF, INF)),
            ([NAN, INF], [1.0, 2.0], (NAN, NAN)),
        ],
        ids=[
            "empty",
            "nan-target",
            "inf-target",
            "nan-prediction",
            "inf-prediction",
            "constant-target-exact",
            "constant-target-off",
            "one-sample-exact",
            "one-sample-off",
            "constant-target-nan-prediction",
            "nan-target-inf-prediction",
            "constant-target-inexact-mean-exact",
            "constant-target-inexact-mean-off",
            "nan-beats-inf-prediction",
        ],
    )
    def test_normalised_metrics_special_values(self, y_pred, y, expected):
        """(r2, nrmse) nan/inf and constant-target rules. (clause, detail)"""
        # detail (decided): nan checks come first, then constant targets, then infinite
        # predictions; a single sample counts as constant targets.
        args = (constant_predictor(y_pred), np.zeros((len(y), 1)), np.array(y, dtype=float))
        np.testing.assert_equal((r2(*args), nrmse(*args)), expected)

    @pytest.mark.parametrize("metric", ALL_METRICS, ids=METRIC_IDS)
    @pytest.mark.parametrize(
        "y_pred, y",
        [([], []), ([INF], [INF]), ([NAN, 1.0], [0.0, 1.0]), ([1e200, 0.0], [0.0, 1.0]), ([3.0, 4.0], [3.0, 3.0])],
        ids=["empty", "inf-minus-inf", "nan", "overflow", "constant-target"],
    )
    def test_metrics_emit_no_warnings(self, metric, y_pred, y):
        """No NumPy warnings and NumPy error settings intact. (clause, implied)"""
        with warnings.catch_warnings(), np.errstate(all="raise"):
            warnings.simplefilter("error")
            before = np.geterr()
            metric(constant_predictor(y_pred), np.zeros((len(y), 1)), np.array(y, dtype=float))
            assert np.geterr() == before

    @pytest.mark.parametrize("metric", ALL_METRICS, ids=METRIC_IDS)
    def test_predict_warnings_not_suppressed(self, metric):
        """Warnings raised inside predict reach the caller. (clause)"""
        with pytest.warns(RuntimeWarning, match="divide by zero"):
            metric(lambda X: np.log(X[:, 0]), np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))

    @pytest.mark.parametrize("metric", ALL_METRICS, ids=METRIC_IDS)
    @pytest.mark.parametrize(
        "y_pred, y, match",
        [
            (np.zeros((3, 1)), np.zeros(3), "predict"),
            (np.zeros(3), np.zeros((3, 1)), r"\by\b"),
            (np.zeros(3), np.zeros(2), r"\by\b"),
            (np.float64(0.0), np.zeros(3), "predict"),
            (np.zeros(2), np.zeros(2), "predict"),
        ],
        ids=["prediction-2d", "target-2d", "target-length", "prediction-0d", "prediction-length"],
    )
    def test_shape_mismatch_raises(self, metric, y_pred, y, match):
        """Predictions or targets not (n_samples,) raise ValueError. (clause)"""
        with pytest.raises(ValueError, match=match):
            metric(constant_predictor(y_pred), np.zeros((3, 1)), y)

    @pytest.mark.parametrize("metric", ALL_METRICS, ids=METRIC_IDS)
    def test_predict_exceptions_propagate(self, metric):
        """An exception raised by predict reaches the caller. (detail)"""

        # detail (decided): exceptions from predict propagate unchanged.
        def failing(X):
            raise ZeroDivisionError("boom")

        with pytest.raises(ZeroDivisionError, match="boom"):
            metric(failing, X_METRIC, Y_METRIC)

    @pytest.mark.parametrize("metric", ALL_METRICS, ids=METRIC_IDS)
    def test_target_list_equals_array(self, metric):
        """y given as a list gives the array result. (detail)"""
        # detail (decided): y may be any array-like.
        assert metric(predict_first_column, X_METRIC, list(Y_METRIC)) == metric(
            predict_first_column, X_METRIC, Y_METRIC
        )


class TestRegressionMetricsRegistry:
    def test_registry_maps_names_to_metrics(self):
        """Keys are exactly the five built-in metric names. (detail)"""
        # detail (decided): the registry holds exactly these five entries.
        assert dict(REGRESSION_METRICS) == {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2, "nrmse": nrmse}

    def test_registry_is_read_only(self):
        """The registry cannot be modified. (clause)"""
        with pytest.raises(TypeError):
            REGRESSION_METRICS["x"] = mse
        with pytest.raises(TypeError):
            del REGRESSION_METRICS["mse"]
