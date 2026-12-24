import pickle
import re

import numpy as np
import pytest
from hypothesis import given, settings
from strategies import labelled_infix_expressions

from SRToolkit.dataset import Dataset, UniformSampling
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.evaluation.parameter_estimator import ScipyMinimize
from SRToolkit.utils.expression import Expression, _as_expression, _with_fixed_constants, canonicalise
from SRToolkit.utils.expression_compiler import compile_expr, compile_expr_rmse
from SRToolkit.utils.expression_constraints import MaxTreeDepth
from SRToolkit.utils.expression_simplifier import simplify
from SRToolkit.utils.expression_tree import ExpressionParseError, Node
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.measures import bed, edit_distance
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import FN_PREFIX, LEAF

_X = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 5.0]])
_Y = np.array([1.0, 2.0, 3.0])


class _Tagged(Expression):
    __slots__ = ()


_X_CANON = np.random.default_rng(0).uniform(0.5, 2.0, size=(5, 2))
_D = uniform_default((-5.0, 5.0))
_U = UniformSampling(-5.0, 5.0)


def _sl():
    return SymbolLibrary.default_symbols(2)


def _k_lib():
    """A library whose constant symbol is ``K``."""
    return SymbolLibrary.default_symbols(2, const_symbol="K")


def _no_const_lib():
    return SymbolLibrary.default_symbols(2, const_symbol=None)


def _l0_lib():
    """The default library with ``C_0`` registered as a named constant."""
    sl = SymbolLibrary.default_symbols(2)
    sl.add_symbol("C_0", "lit", LEAF, "1.0")
    return sl


def _rename_labels(tokens):
    """Rename the labels of ``labelled_infix_expressions`` by a fixed bijection."""
    renaming = {"C_0": "C_7", "C_1": "C_0", "C_7": "C_1"}
    return [renaming.get(t, t) for t in tokens]


class TestExpressionSpec:
    @pytest.mark.parametrize("container", [lambda t: t, tuple], ids=["list", "tuple"])
    def test_tokens_kept_as_tuple_and_copied(self, container):
        """Tokens are kept as a tuple, unaffected by later input edits. (clause)"""
        src = ["X_0", "+", "1"]
        expr = Expression(container(src), _sl())
        src.append("+")
        assert expr.tokens == ("X_0", "+", "1")
        assert type(expr.tokens) is tuple

    def test_attributes_cannot_be_set(self):
        """An expression is immutable. (clause)"""
        expr = Expression(["X_0"], _sl())
        with pytest.raises(AttributeError):
            expr.tokens = ("X_1",)

    def test_none_library_is_fixed_when_built(self):
        """A None library takes the active one, kept after it ends. (clause)"""
        k = _k_lib()
        with k:
            expr = Expression(["K", "*", "X_0"])
            assert expr.symbol_library is k
        assert expr.symbol_library is k

    def test_free_constants_kept_in_order(self):
        """Specs are kept in the given order as a tuple, copied. (clause)"""
        c1, c0 = Constant("C_1", bounds=(0, 1)), Constant("C_0", value=1.0)
        specs = [c1, c0]
        expr = Expression(["C_0", "+", "C_1"], _sl(), specs)
        specs.clear()
        assert expr.free_constants == (c1, c0)

    @pytest.mark.parametrize("specs", [None, [], ()], ids=["none", "list", "tuple"])
    def test_no_specs_give_empty_tuple(self, specs):
        """None or empty specs give an empty tuple. (boundary)"""
        assert Expression(["C_0", "*", "X_0"], _sl(), specs).free_constants == ()

    @pytest.mark.parametrize(
        "tokens",
        [["X_0", "+"], ["(", "X_0"], ["X_0", "X_1"], []],
        ids=["dangling-op", "open-bracket", "two-operands", "empty"],
    )
    def test_malformed_expression_builds_but_does_not_parse(self, tokens):
        """A malformed expression builds; parses False, tree raises. (clause)"""
        expr = Expression(tokens, _sl())
        assert expr.parses is False
        assert isinstance(expr.parse_error, ExpressionParseError)
        with pytest.raises(ExpressionParseError, match=re.escape(str(expr.parse_error))):
            expr.tree

    @pytest.mark.parametrize(
        "tokens",
        ["X_0", None, ["X_0", "+", 1], Node("X_0")],
        ids=["str", "none", "int-element", "node"],
    )
    def test_invalid_tokens_raise_type_error(self, tokens):
        """Tokens that are not a list/tuple of strings raise. (clause)"""
        with pytest.raises(TypeError, match="tokens"):
            Expression(tokens, _sl())

    @pytest.mark.parametrize(
        "lib, tokens, specs, match",
        [
            (_sl, ["C_0"], [Constant(bounds=(0, 1))], "label"),
            (_sl, ["C_0"], [Constant("C_0"), Constant("C_0", value=1.0)], "C_0"),
            (_sl, ["C_0"], [Constant("C_3")], "C_3"),
            (_sl, ["C", "+", "X_0"], [Constant("C")], "label"),
            (_l0_lib, ["C_0", "+", "C_1"], [Constant("C_0")], "C_0"),
        ],
        ids=["no-label", "duplicate-label", "label-not-in-expr", "bare-symbol-label", "registered-symbol-label"],
    )
    def test_specs_that_do_not_fit_raise_value_error(self, lib, tokens, specs, match):
        """Specs without label, duplicated or not in the expr raise. (clause)"""
        with pytest.raises(ValueError, match=match):
            Expression(tokens, lib(), specs)

    @pytest.mark.parametrize(
        "specs, match",
        [
            (1.0, "free_constants"),
            ([1.0], "free_constants"),
            (["C_0"], "free_constants"),
            (Constant("C_0"), "free_constants"),
            ([{"label": "C_0"}], "from_dict"),
        ],
        ids=["float", "float-element", "str-element", "single-constant", "dict-element"],
    )
    def test_invalid_free_constants_raise_type_error(self, specs, match):
        """Non-Constant specs raise; a dict points to from_dict. (clause)"""
        with pytest.raises(TypeError, match=match):
            Expression(["C_0", "*", "X_0"], _sl(), specs)

    @pytest.mark.parametrize(
        "make, message",
        [
            (lambda: Expression({"X_0"}), "tokens must be a list of token strings, got set."),
            (
                lambda: Expression(["C_0"], _sl(), 1.0),
                "free_constants must be a sequence of Constant, got float.",
            ),
            (
                lambda: Expression(["C_0"], _sl(), ["C_0"]),
                "free_constants must contain only Constant, but contains str.",
            ),
            (
                lambda: Expression(["C_0"], _sl(), [{"label": "C_0"}]),
                "free_constants must contain only Constant, but contains dict. "
                "Build specs from dicts with Constant.from_dict.",
            ),
            (lambda: Expression.from_tree(["X_0"]), "tree must be a Node, got list."),
            (
                lambda: _as_expression({"X_0"}, _sl()),
                "expr must be a list of token strings or an Expression, got set.",
            ),
        ],
        ids=[
            "tokens-set",
            "specs-float",
            "specs-str-element",
            "specs-dict-element",
            "from-tree-list",
            "as-expression-default-name",
        ],
    )
    def test_invalid_input_error_messages(self, make, message):
        """Type errors state the argument, its type and the fix. (detail)"""
        with pytest.raises(TypeError, match=rf"^{re.escape(message)}$"):
            make()


class TestFromTreeSpec:
    def test_from_tree_equals_expression_of_its_tokens(self):
        """from_tree equals the expression of tree.to_list. (clause)"""
        sl = _sl()
        spec = Constant("C_0", bounds=(0, 1))
        tree = Node("+", left=Node("X_0"), right=Node("*", left=Node("C_0"), right=Node("X_1")))
        expr = Expression.from_tree(tree, sl, [spec])
        assert expr.tokens == ("X_0", "+", "C_0", "*", "X_1")
        assert expr.free_constants == (spec,)
        assert expr.symbol_library is sl
        assert expr == Expression(["X_0", "+", "C_0", "*", "X_1"], sl, [spec])

    def test_from_tree_none_library_uses_active_or_default(self):
        """A None library takes the active one, else the default. (clause)"""
        k = _k_lib()
        with k:
            expr = Expression.from_tree(Node("+", left=Node("X_0"), right=Node("K_1")))
        assert expr.symbol_library is k
        assert expr.tokens == ("X_0", "+", "K_1")
        tree = Node("+", left=Node("X_0"), right=Node("*", left=Node("X_1"), right=Node("C")))
        assert Expression.from_tree(tree).tokens == ("X_0", "+", "X_1", "*", "C")

    def test_from_tree_does_not_keep_the_tree(self):
        """Editing the input tree later leaves the expression as is. (implied)"""
        tree = Node("+", left=Node("X_0"), right=Node("1"))
        expr = Expression.from_tree(tree, _sl())
        tree.left = Node("X_1")
        assert expr.tokens == ("X_0", "+", "1")
        assert expr.tree is not tree

    @pytest.mark.parametrize(
        "tree, specs, error, match",
        [
            ("X_0", None, TypeError, "tree"),
            (Node("foo"), None, ExpressionParseError, "foo"),
            (Node("X_0"), [Constant("C_3")], ValueError, "C_3"),
        ],
        ids=["not-node", "unknown-symbol", "spec-not-in-tree"],
    )
    def test_from_tree_invalid_input_raises(self, tree, specs, error, match):
        """A non-Node, unknown symbol or unfitting spec raises. (clause)"""
        with pytest.raises(error, match=match):
            Expression.from_tree(tree, _sl(), specs)

    def test_from_malformed_tree_does_not_parse(self):
        """A malformed tree builds an expression that does not parse. (detail)"""
        expr = Expression.from_tree(Node("+", left=Node("X_0")), _sl())
        assert expr.parses is False


class TestTreeSpec:
    def test_tree_matches_its_tokens(self):
        """A well-formed expression parses to the tree of its tokens. (clause)"""
        expr = Expression(["X_0", "+", "C", "*", "X_1"], _sl())
        assert expr.parses is True
        assert expr.parse_error is None
        assert expr.tree.to_list(notation="prefix") == ["+", "X_0", "*", "C", "X_1"]

    def test_tree_is_shared(self):
        """The same tree object is returned on every access. (clause)"""
        expr = Expression(["X_0", "+", "C"], _sl())
        assert expr.tree is expr.tree

    def test_tree_raises_a_fresh_error_each_access(self):
        """Each access raises a new error with no stale context. (regression)"""
        expr = Expression(["X_0", "+"], _sl())
        try:
            raise KeyError("earlier")
        except KeyError:
            assert expr.parses is False
        with pytest.raises(ExpressionParseError) as first:
            expr.tree
        assert first.value.__context__ is None
        with pytest.raises(ExpressionParseError) as second:
            expr.tree
        assert first.value is not second.value
        assert str(first.value) == str(second.value)


class TestParameterLabelsSpec:
    @pytest.mark.parametrize(
        "tokens, specs, labels, count",
        [
            (["X_0", "+", "1"], None, (), 0),
            (["C", "*", "X_0"], None, (None,), 1),
            (["C", "*", "X_0", "+", "C"], None, (None, None), 2),
            (["C_1", "*", "C_1"], None, ("C_1",), 1),
            (["C_2", "+", "C", "+", "C_0", "*", "C_2"], None, ("C_2", None, "C_0"), 3),
            (["C", "+", "C_0"], [Constant("C_0", value=1.0, fixed=True)], (None, "C_0"), 2),
        ],
        ids=["no-constants", "one-bare", "two-bare", "shared-label", "mixed", "fixed-spec"],
    )
    def test_parameter_labels(self, tokens, specs, labels, count):
        """A label is one entry, each bare C its own, fixed included. (clause)"""
        expr = Expression(tokens, _sl(), specs)
        assert expr.parameter_labels == labels
        assert expr.num_parameters == count

    @pytest.mark.parametrize(
        "lib, tokens, labels",
        [
            (_k_lib, ["K", "+", "K_3"], (None, "K_3")),
            (_l0_lib, ["C_0", "*", "X_0"], ()),
            (_no_const_lib, ["X_0", "*", "C_1"], ()),
        ],
        ids=["renamed-constant", "registered-label", "no-constant-symbol"],
    )
    def test_parameter_labels_follow_the_library(self, lib, tokens, labels):
        """Constants are recognised by the expression's library. (implied)"""
        assert Expression(tokens, lib()).parameter_labels == labels

    @pytest.mark.parametrize(
        "lib, tokens, variables",
        [
            (_sl, ["X_1", "*", "X_0", "+", "X_1"], ("X_1", "X_0")),
            (_sl, ["C"], ()),
            (lambda: SymbolLibrary.default_symbols(1), ["X_0", "+", "X_1"], ("X_0",)),
        ],
        ids=["repeat", "none", "other-library"],
    )
    def test_variables_once_in_first_appearance_order(self, lib, tokens, variables):
        """Variables appear once each, in order of first appearance. (clause)"""
        assert Expression(tokens, lib()).variables == variables

    def test_counts_work_on_malformed_expression(self):
        """Labels, count and variables work without parsing. (detail)"""
        expr = Expression(["C_1", "X_1", "C", "+"], _sl(), [Constant("C_1", bounds=(0, 1))])
        assert expr.parameter_labels == ("C_1", None)
        assert expr.num_parameters == 2
        assert expr.variables == ("X_1",)


class TestResolveSpec:
    def test_resolve_maps_specs_to_parameters(self):
        """Labelled specs are used; others get the default itself. (clause)"""
        spec = Constant("C_1", prior=UniformSampling(0.0, 1.0), bounds=(0, 1))
        expr = Expression(["C_1", "*", "X_0", "+", "C", "+", "C_2"], _sl(), [spec])
        resolved = expr.resolve(_D)
        assert resolved == (spec, _D, _D)
        assert resolved[1] is _D and resolved[2] is _D

    @pytest.mark.parametrize(
        "spec, expected",
        [
            (Constant("C_0", bounds=(0, 1)), Constant("C_0", prior=_U, bounds=(0, 1))),
            (
                Constant("C_0", prior=UniformSampling(0.0, 2.0)),
                Constant("C_0", prior=UniformSampling(0.0, 2.0), bounds=(-5, 5)),
            ),
            (
                Constant("C_0", value=2.0, fixed=True),
                Constant("C_0", prior=_U, bounds=(-5, 5), value=2.0, fixed=True),
            ),
        ],
        ids=["bounds-only", "prior-only", "fixed"],
    )
    def test_resolve_fills_missing_prior_and_bounds(self, spec, expected):
        """A None prior or bounds is taken from the default. (clause)"""
        assert Expression(["C_0", "*", "X_0"], _sl(), [spec]).resolve(_D) == (expected,)

    def test_resolve_without_parameters_is_empty(self):
        """An expression without parameters resolves to (). (boundary)"""
        assert Expression(["X_0"], _sl()).resolve(_D) == ()

    @pytest.mark.parametrize(
        "spec",
        [Constant("C_0", value=5.0), Constant("C_0", value=7.0, fixed=True)],
        ids=["on-bound", "fixed-outside"],
    )
    def test_resolve_accepts_value_on_bound_or_fixed(self, spec):
        """A value on the closed bound, or fixed outside, is fine. (boundary)"""
        assert Expression(["C_0", "*", "X_0"], _sl(), [spec]).resolve(_D)[0].value == spec.value

    @pytest.mark.parametrize(
        "default, spec, match",
        [
            (Constant(bounds=(-5, 5)), None, "prior"),
            (Constant(prior=_U), None, "bounds"),
            (Constant("C_9", prior=_U, bounds=(-5, 5)), None, "label"),
            (Constant(prior=_U, bounds=(-5, 5), value=1.0), None, "value"),
            (Constant(prior=_U, bounds=(-5, 5), value=1.0, fixed=True), None, "fixed"),
            (_D, Constant("C_0", value=7.0), "bounds"),
        ],
        ids=["no-prior", "no-bounds", "has-label", "has-value", "fixed", "value-outside"],
    )
    def test_resolve_invalid_raises_value_error(self, default, spec, match):
        """An incomplete default or out-of-bounds value raises. (clause)"""
        expr = Expression(["C_0", "+", "C"], _sl(), [spec] if spec else None)
        with pytest.raises(ValueError, match=match):
            expr.resolve(default)


class TestToLatexSpec:
    def test_to_latex(self):
        """LaTeX uses the own library; bare C gets the lowest free number. (clause)"""
        expr = Expression(["C", "*", "X_0", "+", "C_0"], _sl())
        assert expr.to_latex() == r"$C_{1} \cdot X_{0} + C_{0}$"

    def test_to_latex_of_malformed_raises(self):
        """A malformed expression raises ExpressionParseError. (clause)"""
        with pytest.raises(ExpressionParseError):
            Expression(["X_0", "+"], _sl()).to_latex()


class TestEqualitySpec:
    @pytest.mark.parametrize(
        "a, b",
        [
            ((["X_0", "+", "C_0"], _sl, ["C_0"]), (["X_0", "+", "C_0"], _sl, ["C_0"])),
            ((["C_0", "+", "C_1"], _sl, ["C_0", "C_1"]), (["C_0", "+", "C_1"], _sl, ["C_1", "C_0"])),
            ((["X_0", "+", "C"], _sl, []), (["X_0", "+", "C"], _k_lib, [])),
        ],
        ids=["same", "specs-reordered", "other-library"],
    )
    def test_equal_expressions_hash_equal(self, a, b):
        """Equal tokens and specs (any order, any library) are equal. (clause)"""
        ea = Expression(a[0], a[1](), [Constant(lab, bounds=(0, 1)) for lab in a[2]])
        eb = Expression(b[0], b[1](), [Constant(lab, bounds=(0, 1)) for lab in b[2]])
        assert ea == eb
        assert hash(ea) == hash(eb)

    @pytest.mark.parametrize(
        "a, b",
        [
            ((["X_0"], None), (["X_1"], None)),
            ((["C_0"], [Constant("C_0", value=1.0)]), (["C_0"], [Constant("C_0", value=2.0)])),
            ((["C_0"], [Constant("C_0", value=1.0)]), (["C_0"], None)),
        ],
        ids=["tokens", "spec-value", "spec-vs-none"],
    )
    def test_different_tokens_or_specs_are_unequal(self, a, b):
        """Different tokens or specs are unequal. (clause)"""
        assert Expression(a[0], _sl(), a[1]) != Expression(b[0], _sl(), b[1])

    @pytest.mark.parametrize("other", [["X_0"], ("X_0",)], ids=["list", "tuple"])
    def test_never_equals_a_token_list(self, other):
        """An expression never equals a token list. (clause)"""
        expr = Expression(["X_0"], _sl())
        assert expr != other
        assert not expr == other

    @pytest.mark.parametrize(
        "a, b, equal",
        [
            (Constant("C_0"), Constant("C_0", bounds=(-5.0, 5.0)), False),
            (Constant("C_0", bounds=(0, 1)), Constant("C_0", bounds=(0.0, 1.0)), True),
        ],
        ids=["unset-vs-default-bounds", "int-vs-float-bounds"],
    )
    def test_spec_equality_is_literal(self, a, b, equal):
        """Specs compare literally: unset is not the default. (detail)"""
        assert (Expression(["C_0"], _sl(), [a]) == Expression(["C_0"], _sl(), [b])) is equal

    def test_str_joins_tokens(self):
        """str joins the tokens with no separator. (clause)"""
        assert str(Expression(["sin", "(", "X_0", ")"], _sl())) == "sin(X_0)"

    def test_repr_shows_specs_only_when_given(self):
        """repr shows tokens, specs only when given, never the library. (detail)"""
        spec = Constant("C_0", bounds=(0, 1))
        assert repr(Expression(["X_0", "+", "1"], _sl())) == "Expression(['X_0', '+', '1'])"
        with_spec = repr(Expression(["C_0"], _sl(), [spec]))
        assert "free_constants=" in with_spec
        assert repr(spec) in with_spec
        assert "SymbolLibrary" not in with_spec

    def test_pickle_round_trip(self):
        """Pickling keeps tokens, library and specs. (detail)"""
        spec = Constant("K_1", bounds=(0, 1))
        expr = Expression(["K_1", "+", "K_1", "*", "X_0"], _k_lib(), [spec])
        restored = pickle.loads(pickle.dumps(expr))
        assert restored == expr
        assert restored.free_constants == (spec,)
        assert restored.symbol_library.constant_symbol == "K"
        assert restored.parameter_labels == ("K_1",)
        fresh = Expression(["K_1", "+", "K_1", "*", "X_0"], _k_lib(), [spec])
        expr.tree
        assert pickle.dumps(expr) == pickle.dumps(fresh)

    def test_pickled_subclass_stays_a_subclass(self):
        """A pickled subclass instance comes back as the subclass. (detail)"""
        restored = pickle.loads(pickle.dumps(_Tagged(["X_0"], _sl())))
        assert type(restored) is _Tagged


class TestCanonicaliseSpec:
    @pytest.mark.parametrize(
        "expr, lib, expected",
        [
            (["C_3", "*", "X_0"], _sl, ["C", "*", "X_0"]),
            (["C_3", "*", "X_0", "+", "C_3"], _sl, ["C_0", "*", "X_0", "+", "C_0"]),
            (
                ["C_2", "+", "C", "+", "C_2", "*", "C_7", "+", "C_7"],
                _sl,
                ["C_0", "+", "C", "+", "C_0", "*", "C_2", "+", "C_2"],
            ),
            (["C", "+", "C_1", "*", "C_1"], _sl, ["C", "+", "C_1", "*", "C_1"]),
            (["X_0", "+", "1"], _sl, ["X_0", "+", "1"]),
            (["K_4", "*", "X_0", "+", "K_4"], _k_lib, ["K_0", "*", "X_0", "+", "K_0"]),
            (("C_3", "*", "C_3"), _sl, ["C_0", "*", "C_0"]),
            (["C_1", "*", "C_1", "+", "C_0", "*", "C_0"], _sl, ["C_0", "*", "C_0", "+", "C_1", "*", "C_1"]),
            ([], _sl, []),
            (["C_3", "*", "(", "C_3"], _sl, ["C_0", "*", "(", "C_0"]),
        ],
        ids=[
            "label-once",
            "shared-label",
            "position-numbering",
            "already-canonical",
            "no-constants",
            "renamed-constant",
            "tuple-input",
            "swap",
            "empty",
            "malformed",
        ],
    )
    def test_canonical_form(self, expr, lib, expected):
        """Once is bare; shared is labelled by 0-based position. (clause)"""
        assert list(canonicalise(expr, lib()).tokens) == expected

    @pytest.mark.parametrize(
        "tokens, lib",
        [(["C", "+", "C_1", "*", "C_1"], _sl), (["X_0", "+", "C_3", "+", "C_3"], _no_const_lib)],
        ids=["canonical", "no-constant-symbol"],
    )
    def test_unchanged_expression_is_returned_itself(self, tokens, lib):
        """An Expression that does not change is returned itself. (clause)"""
        expr = Expression(tokens, lib())
        assert canonicalise(expr) is expr

    def test_expression_input_uses_its_own_library(self):
        """With None, an Expression is read in its own library. (clause)"""
        k = _k_lib()
        with _sl():
            result = canonicalise(Expression(["K_4", "+", "K_4"], k))
        assert result.tokens == ("K_0", "+", "K_0")
        assert result.symbol_library is k

    @settings(max_examples=60)
    @given(tokens=labelled_infix_expressions())
    def test_canonicalise_is_idempotent(self, tokens):
        """Canonicalising a canonical form changes nothing. (clause)"""
        once = canonicalise(tokens, SymbolLibrary.default_symbols(2))
        assert canonicalise(once) is once

    @settings(max_examples=60)
    @given(tokens=labelled_infix_expressions())
    def test_canonical_form_ignores_label_names(self, tokens):
        """Renaming labels injectively gives the same canonical form. (clause)"""
        sl = SymbolLibrary.default_symbols(2)
        assert canonicalise(tokens, sl) == canonicalise(_rename_labels(tokens), sl)

    @settings(max_examples=40, deadline=None)
    @given(tokens=labelled_infix_expressions())
    def test_canonical_form_computes_the_same_function(self, tokens):
        """The parameter vector keeps its length and order. (clause)"""
        sl = SymbolLibrary.default_symbols(2)
        original = Expression(tokens, sl)
        canonical = canonicalise(original)
        assert canonical.num_parameters == original.num_parameters
        c = np.random.default_rng(1).uniform(0.5, 2.0, size=original.num_parameters)
        np.testing.assert_allclose(
            compile_expr(canonical)(_X_CANON, c), compile_expr(original)(_X_CANON, c), equal_nan=True
        )

    @pytest.mark.parametrize(
        "make, error, match",
        [
            (lambda: "C_0", TypeError, "expr"),
            (lambda: ["C", "+", 1], TypeError, "expr"),
            (lambda: Node("C"), TypeError, "from_tree"),
            (lambda: Expression(["C_0"], _sl(), [Constant("C_0", bounds=(0, 1))]), ValueError, "spec"),
        ],
        ids=["string", "int-element", "node", "with-specs"],
    )
    def test_canonicalise_invalid_input_raises(self, make, error, match):
        """Non-expressions raise TypeError; specs raise ValueError. (clause)"""
        with pytest.raises(error, match=match):
            canonicalise(make())

    def test_registered_label_names_are_skipped(self):
        """Label names the library registers are skipped. (detail)"""
        sl = _l0_lib()
        sl.add_symbol("C_2", "lit", LEAF, "2.0")
        tokens = ["C_5", "*", "X_0", "+", "C_5", "+", "C_6", "*", "C_6", "+", "C_0"]
        expected = ["C_1", "*", "X_0", "+", "C_1", "+", "C_3", "*", "C_3", "+", "C_0"]
        assert list(canonicalise(tokens, sl).tokens) == expected


class TestAsExpressionSpec:
    def test_as_expression_rebuilds_only_in_another_library(self):
        """Own/None library returns itself; another rebuilds. (clause)"""
        sl, other = _sl(), _sl()
        spec = Constant("C_0", bounds=(0, 1))
        expr = Expression(["C_0", "*", "X_0"], sl, [spec])
        assert _as_expression(expr) is expr
        assert _as_expression(expr, sl) is expr
        rebuilt = _as_expression(expr, other)
        assert rebuilt == expr
        assert rebuilt.symbol_library is other
        wrapped = _as_expression(["X_0", "+", "1"], sl)
        assert (wrapped.tokens, wrapped.free_constants) == (("X_0", "+", "1"), ())
        assert wrapped.symbol_library is sl

    @pytest.mark.parametrize(
        "make, error, match",
        [
            (lambda: 3, TypeError, "my_arg"),
            (lambda: Node("X_0"), TypeError, "from_tree"),
            (lambda: Expression(["K_1"], _k_lib(), [Constant("K_1", bounds=(0, 1))]), ValueError, "K_1"),
        ],
        ids=["int", "node", "spec-label-not-constant"],
    )
    def test_as_expression_invalid_raises(self, make, error, match):
        """Bad input names the argument; unfitting rebuilds raise. (detail)"""
        with pytest.raises(error, match=match):
            _as_expression(make(), _sl(), name="my_arg")

    @pytest.mark.parametrize(
        "call",
        [
            lambda node, sl, se: compile_expr(node, sl),
            lambda node, sl, se: compile_expr_rmse(node, sl),
            lambda node, sl, se: se.evaluate_expr(node),
            lambda node, sl, se: se.check_constraints(node),
            lambda node, sl, se: se.get_model(node),
            lambda node, sl, se: se.stored_tokens(node),
            lambda node, sl, se: ScipyMinimize(_X, _Y, symbol_library=sl).estimate_parameters(node),
            lambda node, sl, se: (c := MaxTreeDepth(3), c.setup(sl), c.pre_check(node)),
            lambda node, sl, se: simplify(node, sl),
            lambda node, sl, se: edit_distance(node, ["X_0"], symbol_library=sl),
            lambda node, sl, se: bed(node, ["X_0"], _X, symbol_library=sl),
            lambda node, sl, se: Dataset(_X, sl, y=_Y, ground_truth=node),
        ],
        ids=[
            "compile_expr",
            "compile_expr_rmse",
            "evaluate_expr",
            "check_constraints",
            "get_model",
            "stored_tokens",
            "estimate_parameters",
            "pre_check",
            "simplify",
            "edit_distance",
            "bed",
            "dataset-ground-truth",
        ],
    )
    def test_public_entry_points_reject_a_node(self, call):
        """Every public entry point rejects a Node, naming from_tree. (implied)"""
        sl = _sl()
        se = Evaluator(_X, _Y, symbol_library=sl)
        with pytest.raises(TypeError, match="Expression.from_tree"):
            call(Node("X_0"), sl, se)


class TestWithFixedConstantsSpec:
    def test_with_fixed_constants_keeps_labels(self):
        """Labels stay, bare constants get free ones, each its value. (detail)"""
        # Tested directly: the public callers only show the resulting values.
        library = _sl()
        library.add_symbol("f", "fn", FN_PREFIX, "np.sin({})")  # the result keeps this library
        expr = Expression("C * X_0 + C_0 * f ( X_1 ) + C * C_0".split(), library)
        fixed = _with_fixed_constants(expr, np.array([2.0, 3.0, 5.0]))
        assert list(fixed.tokens) == "C_1 * X_0 + C_0 * f ( X_1 ) + C_2 * C_0".split()
        values = {"C_1": 2.0, "C_0": 3.0, "C_2": 5.0}
        specs = [Constant(label=label, value=value, fixed=True) for label, value in values.items()]
        assert fixed == Expression(fixed.tokens, library, specs)
        assert "f" in fixed.symbol_library  # == does not compare libraries
