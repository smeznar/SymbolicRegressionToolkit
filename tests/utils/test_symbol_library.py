import copy
import dataclasses
import json
import math
import pickle
import re
import threading
from fractions import Fraction

import numpy as np
import pytest

from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.symbol_library import Symbol, SymbolLibrary
from SRToolkit.utils.types import FN_POSTFIX, FN_PREFIX, LEAF, OP_ADDITIVE, OP_MULTIPLICATIVE, OP_POWER
from SRToolkit.utils.units import UnitRule

_FNS = [
    "u-", "sqrt", "sin", "cos", "exp", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "floor", "ceil", "ln", "log", "^-1", "^2", "^3", "^4", "^5",
]  # fmt: skip
_OPS = ["+", "-", "*", "/", "^"]


def _eval(tokens, library, X):
    """Evaluate an infix token list on X through the public compiler."""
    return compile_expr(tokens, library)(np.asarray(X, dtype=float), None)


# ── Symbol ────────────────────────────────────────────────────────────────────


class TestSymbolSpec:
    """Symbol, Symbol.to_dict, Symbol.from_dict."""

    @pytest.mark.parametrize(
        "token, symbol_type, precedence, expected",
        [
            ("+", "op", OP_ADDITIVE, UnitRule.SAME),
            ("sqrt", "fn", FN_PREFIX, UnitRule.power(Fraction(1, 2))),
            ("sqrt", "op", OP_POWER, UnitRule.DIMENSIONLESS),  # same token, other type -> no match
            ("foo", "fn", FN_PREFIX, UnitRule.DIMENSIONLESS),
            ("x", "var", LEAF, None),
        ],
        ids=["predefined-op", "predefined-fn", "type-differs", "custom-fn", "leaf"],
    )
    def test_symbol_default_unit_rule(self, token, symbol_type, precedence, expected):
        """Unit rule defaults to the predefined token's rule, else DIMENSIONLESS. (clause)"""
        assert Symbol(token, symbol_type, precedence, "f({})").unit_rule == expected

    def test_symbol_to_dict_fields(self):
        """to_dict writes every field; unit_rule only for op and fn. (clause)"""
        fn = Symbol("f", "fn", FN_PREFIX, "np.f({})", "f({})", 7, UnitRule.SAME)
        assert fn.to_dict() == {
            "symbol": "f",
            "type": "fn",
            "precedence": 1000,
            "np_fn": "np.f({})",
            "latex_str": "f({})",
            "cython_id": 7,
            "unit_rule": {"kind": "same"},
        }
        var = Symbol("x", "var", LEAF, "X[:, 0]", "x", -1)
        assert var.to_dict() == {
            "symbol": "x",
            "type": "var",
            "precedence": 1000,
            "np_fn": "X[:, 0]",
            "latex_str": "x",
            "cython_id": -1,
        }

    @pytest.mark.parametrize(
        "symbol",
        [
            Symbol("o", "op", 150, "({}) % ({})", r"{} \bmod {}", -1, UnitRule.SAME),
            Symbol("f", "fn", FN_POSTFIX, "({})**7", "{}^7", -1, UnitRule.power(7)),
            Symbol("g", "lit", LEAF, "9.81", "g"),
            Symbol("K", "const", LEAF, "K", "K_{{{}}}"),
            Symbol("x", "var", LEAF, "X[:, 3]", "x"),
        ],
        ids=["op", "fn", "lit", "const", "var"],
    )
    def test_symbol_round_trip_through_json(self, symbol):
        """A symbol of each type survives a JSON round trip. (clause)"""
        assert Symbol.from_dict(json.loads(json.dumps(symbol.to_dict()))) == symbol

    def test_symbol_is_immutable(self):
        """A symbol cannot be changed after creation. (implied)"""
        s = Symbol("t", "fn", FN_PREFIX, "f({})")
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.precedence = 0

    @pytest.mark.parametrize("symbol_type", ["op", "fn"])
    def test_symbol_precedence_boundaries_accepted(self, symbol_type):
        # op: ">= 0"; fn: "zero or negative for postfix" -> 0 is allowed for both.
        """Precedence 0 is accepted for op and fn. (boundary)"""
        assert Symbol("t", symbol_type, 0, "f({})").precedence == 0

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            (dict(token="t", type="foo", precedence=LEAF, python_str="1"), ValueError, "type"),
            (dict(token="t", type="op", precedence=-1, python_str="{} + {}"), ValueError, "precedence"),
            (dict(token="x", type="var", precedence=LEAF, python_str="X[:, 0]", unit_rule=UnitRule.SAME), ValueError, "[Uu]nit ?[Rr]ule"),
            (dict(token="t", type="op", precedence=100, python_str="{} + {}", unit_rule=UnitRule.power(2)), ValueError, "[Uu]nit ?[Rr]ule"),
            (dict(token="t", type="fn", precedence=FN_PREFIX, python_str="f({})", unit_rule=UnitRule.MULTIPLY), ValueError, "[Uu]nit ?[Rr]ule"),
            (dict(token="t", type="fn", precedence=FN_PREFIX, python_str="f({})", unit_rule="same"), TypeError, "unit_rule"),
            (dict(token="t", type="fn", precedence=FN_PREFIX, python_str="f({})", latex_str=r"\foo"), ValueError, "latex_str"),
            (dict(token="t", type="fn", precedence=FN_PREFIX, python_str="f({})", latex_str=r"\mathrm{t} {}"), ValueError, "latex_str"),
            (dict(token="t", type="op", precedence=100, python_str="{} + {}", latex_str="{0} + {0}"), ValueError, "latex_str"),
            (dict(token="C", type="const", precedence=LEAF, python_str="C[{}]", latex_str="C"), ValueError, "latex_str"),
        ],
        ids=["bad-type", "negative-op-precedence", "rule-on-leaf", "unary-rule-on-op", "binary-rule-on-fn", "rule-not-UnitRule",
             "latex-fn-no-slot", "latex-single-braces", "latex-op-one-arg", "latex-const-no-slot"],
    )  # fmt: skip
    def test_symbol_invalid_raises(self, kwargs, error, match):
        """Invalid type, precedence, LaTeX template or unit rule raises. (clause)"""
        with pytest.raises(error, match=match):
            Symbol(**kwargs)

    @pytest.mark.parametrize(
        "symbol_type, latex_str",
        [("fn", r"\frac{{{0}}}{{1 + {0}}}"), ("op", "{1} - {0}"), ("fn", r"\mathrm{{t}} {}"), ("var", r"\alpha")],
        ids=["repeated-index", "swapped-indices", "doubled-braces", "var-plain-latex"],
    )
    def test_symbol_latex_templates_accepted(self, symbol_type, latex_str):
        """Indexed slots, doubled braces and a var's plain LaTeX are accepted. (boundary)"""
        python_str = "X[:, 0]" if symbol_type == "var" else "f({}, {})" if symbol_type == "op" else "f({})"
        precedence = LEAF if symbol_type == "var" else 100 if symbol_type == "op" else FN_PREFIX
        assert Symbol("t", symbol_type, precedence, python_str, latex_str).latex_str == latex_str

    @pytest.mark.parametrize(
        "changes, error, match",
        [
            ({"symbol": None}, KeyError, "symbol"),
            ({"type": "foo"}, ValueError, "type"),
            ({"unit_rule": {"kind": "nope"}}, ValueError, "nope"),
        ],
        ids=["missing-symbol", "bad-type", "bad-unit-rule"],
    )
    def test_symbol_from_dict_invalid_raises(self, changes, error, match):
        """from_dict raises for a missing key, bad type or bad unit rule. (clause)"""
        d = Symbol("f", "fn", FN_PREFIX, "f({})").to_dict()
        d.update(changes)
        d = {k: v for k, v in d.items() if v is not None}
        with pytest.raises(error, match=match):
            Symbol.from_dict(d)

    def test_default_latex_template_by_type(self):
        """Default LaTeX per type; the free constant gives C_{{{}}}. (detail)"""
        assert Symbol("tok", "op", 100, "{} + {}").latex_str.format("a", "b") == r"a \text{tok} b"
        assert Symbol("tok", "fn", FN_PREFIX, "f({})").latex_str.format("a") == r"\text{tok} a"
        assert Symbol("C", "const", LEAF, "C").latex_str == "C_{{{}}}"
        library = SymbolLibrary()
        library.add_symbol("f", "fn", FN_PREFIX, "f({})", None)
        library.add_symbol("g", "fn", FN_PREFIX, "g({})", "")
        assert library["f"].latex_str.format("a") == r"\text{f} a"
        assert library["g"].latex_str.format("a") == r"\text{g} a"
        assert Symbol("K_a", "const", LEAF, "K").latex_str.format(17) == "{K_a}_{17}"
        assert "g" in Symbol("g", "lit", LEAF, "9.81").latex_str  # leaf default mentions the token (fix-agnostic)

    @pytest.mark.parametrize("symbol_type", ["var", "lit"])
    def test_default_latex_of_leaf(self, symbol_type):
        r"""Leaf default LaTeX is plain: x_1 gives x_{1}, g gives \text{g}. (regression)"""
        assert Symbol("x_1", symbol_type, LEAF, "1.0").latex_str == "x_{1}"
        assert Symbol("x_1_2", symbol_type, LEAF, "1.0").latex_str == "x_{1_2}"  # split at the first "_"
        assert Symbol("g", symbol_type, LEAF, "1.0").latex_str == r"\text{g}"

    def test_symbol_from_dict_optional_keys(self):
        """from_dict: missing cython_id gives -1, missing unit_rule the default. (detail)"""
        d = Symbol("f", "fn", FN_PREFIX, "f({})", "f({})", 5).to_dict()
        del d["cython_id"]
        assert Symbol.from_dict(d).cython_id == -1
        plus = {"symbol": "+", "type": "op", "precedence": 100, "np_fn": "{} + {}", "latex_str": "", "cython_id": -1}
        assert Symbol.from_dict(plus).unit_rule == UnitRule.SAME
        custom = {
            "symbol": "h",
            "type": "fn",
            "precedence": FN_PREFIX,
            "np_fn": "h({})",
            "latex_str": "",
            "cython_id": -1,
            "unit_rule": None,
        }
        assert Symbol.from_dict(custom).unit_rule == UnitRule.DIMENSIONLESS


# ── SymbolLibrary construction, get, contains ─────────────────────────────────


class TestLibraryConstructionSpec:
    """SymbolLibrary, SymbolLibrary.get, SymbolLibrary.__getitem__, SymbolLibrary.__contains__, SymbolLibrary.module_namespace."""

    @pytest.mark.parametrize(
        "args, kwargs, expected",
        [
            ((["pi", "sin", "*", "+"], 2), {}, ["+", "*", "sin", "pi", "C", "X_0", "X_1"]),
            ((), {}, ["C"]),
            ((None, 0), {"const_symbol": None}, []),
            ((["+", "+"], 0), {}, ["+", "C"]),  # duplicates are merged
        ],
        ids=["catalogue-order", "no-args", "empty", "duplicates-merged"],
    )
    def test_constructor_keeps_predefined_order(self, args, kwargs, expected):
        """The library keeps the catalogue order; duplicates merge. (clause)"""
        assert list(SymbolLibrary(*args, **kwargs).symbols) == expected

    @pytest.mark.parametrize("token", ["^", "sqrt", "^2", "pi"])
    def test_selected_symbols_equal_predefined(self, token):
        """Selected tokens are the predefined symbols. (clause)"""
        assert SymbolLibrary([token], 1)[token] == SymbolLibrary.default_symbols(1)[token]

    @pytest.mark.parametrize(
        "build, expected",
        [
            (lambda: SymbolLibrary(["+"], 1, const_symbol="K"), "K"),
            (lambda: SymbolLibrary.from_symbol_list(["+"], 1, const_symbol="K"), "K"),
            (lambda: SymbolLibrary.default_symbols(1, const_symbol="K"), "K"),
            (lambda: SymbolLibrary(["+"], 1, const_symbol="k_0"), "k_0"),  # "_" is allowed
            (lambda: SymbolLibrary(["+"], 1, const_symbol=None), None),
            (lambda: SymbolLibrary.from_symbol_list(["+"], 1, const_symbol=None), None),
            (lambda: SymbolLibrary.default_symbols(1, const_symbol=None), None),
        ],
        ids=[
            "constructor",
            "from_symbol_list",
            "default_symbols",
            "underscore",
            "none",
            "none-from-list",
            "none-default",
        ],
    )
    def test_const_symbol_names_the_free_constant(self, build, expected):
        """const_symbol names the free constant; None gives none. (clause)"""
        library = build()
        assert library.constant_symbol == expected
        assert library.get_symbols_of_type("const") == ([] if expected is None else [expected])

    def test_modules_and_namespace(self):
        """module_namespace has np and the modules, as a new dict. (clause)"""
        import math

        modules = {"m": "math"}
        library = SymbolLibrary(modules=modules)
        ns = library.module_namespace()
        assert ns["np"] is np
        assert ns["m"] is math
        ns["junk"] = 1
        modules["other"] = "os"
        assert "junk" not in library.module_namespace()
        assert library.modules == {"m": "math"}
        assert SymbolLibrary().modules == {}

    @pytest.mark.parametrize(
        "const_symbol, token",
        [("C", "C_0"), ("C", "C_17"), ("C", "C_01"), ("K", "K_3"), ("K_a", "K_a_3")],
        ids=["C_0", "C_17", "leading-zero", "custom-const", "underscore-const"],  # "_" allowed
    )
    def test_labelled_constant_resolves(self, const_symbol, token):
        """Labelled constants <const>_<digits> resolve to the free constant. (clause)"""
        library = SymbolLibrary(["+"], 1, const_symbol=const_symbol)
        assert library.get(token) is library[const_symbol]
        assert library[token] is library.get(token)
        assert token in library

    @pytest.mark.parametrize(
        "token, const_symbol",
        [
            ("(", "C"),
            ("1.5", "C"),
            ("foo", "C"),
            ("C_", "C"),  # detail: an empty label is not a labelled constant
            ("C_x", "C"),
            ("C1", "C"),
            ("K_1", "C"),
            ("C_1", None),
        ],
        ids=[
            "bracket",
            "number",
            "unknown",
            "empty-label",
            "non-digit-label",
            "no-underscore",
            "other-base",
            "no-free-constant",
        ],
    )
    def test_unknown_token_is_none_absent_and_keyerror(self, token, const_symbol):
        """Unknown token: get gives None, in gives False, [] raises KeyError. (clause)"""
        library = SymbolLibrary(["+"], 1, const_symbol=const_symbol)
        assert library.get(token) is None
        assert token not in library
        with pytest.raises(KeyError, match=re.escape(token)):
            library[token]

    @pytest.mark.parametrize("backend", ["stack", "codegen", "stack_py"])
    def test_free_constant_reads_c_on_every_backend(self, backend):
        """Each free constant reads the next value of C, on every backend. (implied)"""
        library = SymbolLibrary(["*", "+"], 1, const_symbol="K")
        f = compile_expr(["K", "*", "X_0", "+", "K"], library, backend=backend)
        np.testing.assert_allclose(f(np.array([[1.0], [3.0]]), np.array([2.0, 5.0])), [7.0, 11.0])

    @pytest.mark.parametrize(
        "build, error, match",
        [
            (lambda: SymbolLibrary(["foo"]), ValueError, "foo"),
            (lambda: SymbolLibrary.from_symbol_list(["foo"]), ValueError, "foo"),
            (lambda: SymbolLibrary(modules={"np": "numpy"}), ValueError, "np"),
            (lambda: SymbolLibrary(modules={"z": "no_such_mod_xyz"}), ImportError, "no_such_mod_xyz"),
        ],
        ids=["unknown-token", "unknown-token-from-list", "np-alias", "unimportable-module"],
    )
    def test_constructor_invalid_raises(self, build, error, match):
        """Unknown token, np alias or unimportable module raises. (clause)"""
        with pytest.raises(error, match=match):
            build()

    @pytest.mark.parametrize(
        "build",
        [
            lambda: SymbolLibrary(["+"], -1),
            lambda: SymbolLibrary.from_symbol_list(["+"], -1),
            lambda: SymbolLibrary.default_symbols(-1),
        ],
        ids=["constructor", "from_symbol_list", "default_symbols"],
    )
    def test_negative_num_variables_raises(self, build):
        """A negative num_variables raises ValueError. (clause)"""
        with pytest.raises(ValueError, match="num_variables"):
            build()

    @pytest.mark.parametrize(
        "build",
        [
            pytest.param(lambda: SymbolLibrary(["+"], 1, const_symbol="+"), id="op"),
            pytest.param(lambda: SymbolLibrary(None, 1, const_symbol="X_0"), id="variable"),
            pytest.param(
                lambda: SymbolLibrary.from_symbol_list(["sin"], 1, const_symbol="sin"),
                id="from_symbol_list",
            ),
            pytest.param(lambda: SymbolLibrary.default_symbols(1, const_symbol="pi"), id="default_symbols"),
        ],
    )
    def test_const_symbol_colliding_with_token_raises(self, build):
        """A const_symbol that is a predefined token or variable raises. (clause)"""
        with pytest.raises(ValueError, match="const_symbol"):
            build()

    @pytest.mark.parametrize(
        "build",
        [
            lambda: SymbolLibrary(const_symbol=""),
            lambda: SymbolLibrary.from_symbol_list(["+"], 1, const_symbol=""),
            lambda: SymbolLibrary.default_symbols(1, const_symbol=""),
        ],
        ids=["constructor", "from_symbol_list", "default_symbols"],
    )
    def test_empty_const_symbol_raises(self, build):
        """An empty const_symbol raises; None means no constant. (detail)"""
        with pytest.raises(ValueError, match="const_symbol"):
            build()

    def test_registered_lit_wins_over_label(self):
        """A registered C_1 wins over the labelled-constant rule. (detail)"""
        library = SymbolLibrary(["+"], 1)
        library.add_symbol("C_1", "lit", LEAF, "1.0")
        assert library.get("C_1").type == "lit"
        assert library.get("C_2").type == "const"

    @pytest.mark.parametrize(
        "token",
        [
            pytest.param(5, id="int"),
            pytest.param(None, id="None"),
            pytest.param(
                ["x"],
                id="unhashable",
            ),
        ],
    )
    def test_get_non_str_token_is_none(self, token):
        """A non-str token, even an unhashable one, is not found. (detail)"""
        library = SymbolLibrary.default_symbols(1)
        assert library.get(token) is None
        assert token not in library


# ── add_symbol / remove_symbol ────────────────────────────────────────────────


_INVALID_ADDS = [
    (("K", "const", LEAF, ""), {}, ValueError, "constant"),
    (("C", "lit", LEAF, "1.0"), {}, ValueError, "constant"),
    (("t", "foo", LEAF, "1.0"), {}, ValueError, "type"),
    (("f", "fn", FN_PREFIX, "f({})"), {"unit_rule": "same"}, TypeError, "unit_rule"),
]
_INVALID_ADD_IDS = ["second-free-constant", "free-constant-as-lit", "bad-type", "rule-not-UnitRule"]


class TestAddRemoveSpec:
    """SymbolLibrary.add_symbol, SymbolLibrary.remove_symbol."""

    def test_add_symbol_stores_record(self):
        """add_symbol stores the fields; unit rule defaults to DIMENSIONLESS. (clause)"""
        library = SymbolLibrary(["+"], 1, modules={"sp": "scipy.special"})
        library.add_symbol("gamma", "fn", FN_PREFIX, "sp.gamma({})", r"\Gamma({})")
        assert library.get("gamma") == Symbol(
            "gamma", "fn", 1000, "sp.gamma({})", r"\Gamma({})", -1, UnitRule.DIMENSIONLESS
        )

    def test_add_symbol_replaces_same_token_in_place(self):
        """The same token replaces the symbol in its position. (clause)"""
        library = SymbolLibrary(["+", "*"], 1)
        library.add_symbol("+", "op", OP_ADDITIVE, "np.add({}, {})")
        assert library["+"].python_str == "np.add({}, {})"
        assert list(library) == ["+", "*", "C", "X_0"]  # keeps its position
        library.add_symbol("C", "const", LEAF, "C", r"c_{{{}}}")  # the free constant may be re-added as const
        assert library.constant_symbol == "C"
        assert library["C"].latex_str == r"c_{{{}}}"

    def test_variables_read_their_columns(self):
        """A var without python_str reads the next free column. (clause)"""
        library = SymbolLibrary(None, 3)
        library.add_symbol("y", "var", LEAF, None)
        library.add_symbol("z", "var", LEAF, "")
        library.add_symbol("w", "var", LEAF, "X[:, 0]")  # explicit python_str is used as given
        X = np.arange(10).reshape(2, 5)
        np.testing.assert_array_equal(_eval(["X_2"], library, X), [2, 7])
        np.testing.assert_array_equal(_eval(["X_0"], library, X), [0, 5])
        np.testing.assert_array_equal(_eval(["y"], library, X), [3, 8])
        np.testing.assert_array_equal(_eval(["z"], library, X), [4, 9])
        np.testing.assert_array_equal(_eval(["w"], library, X), [0, 5])

    def test_remove_symbol(self):
        """remove_symbol deletes the token; a missing one raises KeyError. (clause)"""
        library = SymbolLibrary.default_symbols(1)
        assert len(library) == 30
        library.remove_symbol("sin")
        assert len(library) == 29
        assert "sin" not in library
        with pytest.raises(KeyError, match="sin"):
            library.remove_symbol("sin")

    def test_remove_free_constant(self):
        """Removing the free constant leaves constant_symbol None. (clause)"""
        library = SymbolLibrary(["+"], 1)
        library.remove_symbol("C")
        assert library.constant_symbol is None
        assert library.get("C_1") is None
        library.add_symbol("K", "const", LEAF, "")  # a const can be added to a library without one
        assert library.constant_symbol == "K"
        assert library.get("K_1") is library["K"]

    def test_first_var_of_empty_library_reads_column_0(self):
        """Empty library: the first added var reads column 0. (boundary)"""
        library = SymbolLibrary()
        library.add_symbol("x", "var", LEAF, None)
        np.testing.assert_array_equal(_eval(["x"], library, np.array([[1.0, 9.0], [2.0, 9.0]])), [1.0, 2.0])

    @pytest.mark.parametrize("args, kwargs, error, match", _INVALID_ADDS, ids=_INVALID_ADD_IDS)
    def test_add_symbol_invalid_raises(self, args, kwargs, error, match):
        """An invalid add raises and leaves the library unchanged. (clause)"""
        library = SymbolLibrary(["+"], 1)
        before = library.to_dict()
        with pytest.raises(error, match=match):
            library.add_symbol(*args, **kwargs)
        assert library.to_dict() == before  # a failed add leaves the library unchanged

    def test_readding_var_does_not_consume_column(self):
        """A re-added var keeps its column. (regression)"""
        library = SymbolLibrary(None, 2)
        library.add_symbol("X_0", "var", LEAF, "")
        library.add_symbol("y", "var", LEAF, None)
        X = np.arange(8).reshape(2, 4)
        np.testing.assert_array_equal(_eval(["X_0"], library, X), [0, 4])  # keeps its own column
        np.testing.assert_array_equal(_eval(["y"], library, X), [2, 6])
        assert library.to_dict()["num_variables"] == 3

    @pytest.mark.parametrize("symbol_type, precedence", [("fn", FN_PREFIX), ("lit", LEAF)], ids=["fn", "lit"])
    def test_add_symbol_none_python_str_raises(self, symbol_type, precedence):
        """python_str=None for a non-var raises ValueError. (detail)"""
        with pytest.raises(ValueError, match="python_str"):
            SymbolLibrary(["+"], 1).add_symbol("t", symbol_type, precedence, None)


# ── Inspection: get_symbols_of_type, symbols2index, iter/len/str ──────────────


class TestInspectionSpec:
    """SymbolLibrary.get_symbols_of_type, SymbolLibrary.symbols2index, SymbolLibrary.__iter__, SymbolLibrary.__len__, SymbolLibrary.__str__."""

    @pytest.mark.parametrize(
        "library, symbol_type, expected",
        [
            (SymbolLibrary.default_symbols(2), "op", ["+", "-", "*", "/", "^"]),
            (SymbolLibrary.default_symbols(2), "lit", ["pi", "e"]),
            (SymbolLibrary.default_symbols(2), "const", ["C"]),
            (SymbolLibrary.default_symbols(2), "var", ["X_0", "X_1"]),
            (SymbolLibrary(["+"], 0, const_symbol=None), "fn", []),
        ],
        ids=["op", "lit", "const", "var", "none-of-type"],
    )
    def test_get_symbols_of_type(self, library, symbol_type, expected):
        """get_symbols_of_type lists the tokens of a type, in order. (clause)"""
        assert library.get_symbols_of_type(symbol_type) == expected

    @pytest.mark.parametrize(
        "library, tokens, text",
        [
            (SymbolLibrary(["sin", "+"], 1), ["+", "sin", "C", "X_0"], "+, sin, C, X_0"),
            (SymbolLibrary(const_symbol=None), [], ""),
        ],
        ids=["small", "empty"],
    )
    def test_iter_len_str_agree(self, library, tokens, text):
        """iter, len and str agree, also for an empty library. (implied)"""
        assert list(library) == tokens
        assert len(library) == len(tokens)
        assert str(library) == text

    def test_add_remove_update_order_len_and_index(self):
        """Adding and removing update order, len and indices. (implied)"""
        library = SymbolLibrary(const_symbol=None)
        library.add_symbol("x", "lit", LEAF, "1.0")
        library.add_symbol("sin", "fn", FN_PREFIX, "np.sin({})")
        assert str(library) == "x, sin"
        assert len(library) == 2
        assert library.symbols2index() == {"x": 0, "sin": 1}
        library.remove_symbol("x")
        assert library.symbols2index() == {"sin": 0}
        assert len(library) == 1

    def test_get_symbols_of_type_unknown_type_raises(self):
        """An unknown type raises ValueError. (clause)"""
        with pytest.raises(ValueError, match="foo"):
            SymbolLibrary.default_symbols(1).get_symbols_of_type("foo")


# ── default_symbols / from_symbol_list ────────────────────────────────────────


class TestPredefinedSpec:
    """SymbolLibrary.default_symbols, SymbolLibrary.from_symbol_list."""

    def test_default_symbols_catalogue(self):
        """default_symbols has every predefined token, in order. (clause)"""
        library = SymbolLibrary.default_symbols(2)
        assert list(library) == _OPS + _FNS + ["pi", "e", "C", "X_0", "X_1"]
        assert library.get_symbols_of_type("fn") == _FNS
        assert library["X_1"].latex_str == "X_{1}"  # detail: predefined variables render as X_{i}
        assert len(SymbolLibrary.default_symbols()) == 54  # 28 predefined + C + 25 variables
        assert len(SymbolLibrary.default_symbols(0, None)) == 28
        library = SymbolLibrary.default_symbols()
        assert "X_24" in library
        assert "X_25" not in library

    @pytest.mark.parametrize(
        "token, expected",
        [
            *[(t, UnitRule.SAME) for t in ["+", "-", "u-", "floor", "ceil"]],
            ("*", UnitRule.MULTIPLY),
            ("/", UnitRule.DIVIDE),
            ("^", UnitRule.EXPONENT),
            ("sqrt", UnitRule.power(Fraction(1, 2))),
            ("^-1", UnitRule.power(-1)),
            ("^2", UnitRule.power(2)),
            ("^3", UnitRule.power(3)),
            ("^4", UnitRule.power(4)),
            ("^5", UnitRule.power(5)),
            *[(t, UnitRule.DIMENSIONLESS) for t in ["sin", "cos", "exp", "tan", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "ln", "log"]],
        ],
    )  # fmt: skip
    def test_default_unit_rules(self, token, expected):
        """Predefined tokens have their documented unit rules. (clause)"""
        assert SymbolLibrary.default_symbols(1)[token].unit_rule == expected

    @pytest.mark.parametrize(
        "token, check",
        [
            ("pi", lambda p: p == LEAF),
            ("e", lambda p: p == LEAF),
            ("C", lambda p: p == LEAF),
            ("X_0", lambda p: p == LEAF),
            ("sin", lambda p: p > 0),
            ("^2", lambda p: p <= 0),
            ("^-1", lambda p: p <= 0),
            ("+", lambda p: p == OP_ADDITIVE),
            ("-", lambda p: p == OP_ADDITIVE),
            ("*", lambda p: p == OP_MULTIPLICATIVE),
            ("/", lambda p: p == OP_MULTIPLICATIVE),
            ("^", lambda p: p == OP_POWER),
        ],
        ids=["pi", "e", "C", "X_0", "prefix-fn", "postfix-^2", "postfix-^-1", "+", "-", "*", "/", "^"],
    )
    def test_default_precedences(self, token, check):
        """Predefined precedences: leaves LEAF, operators 100/200/300. (clause)"""
        assert check(SymbolLibrary.default_symbols(1)[token].precedence)

    _x = np.array([0.3, 0.7])
    _y = np.array([1.5, 2.0])

    @pytest.mark.parametrize(
        "tokens, expected",
        [
            (["X_0", "+", "X_1"], _x + _y),
            (["X_0", "-", "X_1"], _x - _y),
            (["X_0", "*", "X_1"], _x * _y),
            (["X_0", "/", "X_1"], _x / _y),
            (["X_0", "^", "X_1"], _x**_y),
            (["u-", "(", "X_0", ")"], -_x),
            (["sqrt", "(", "X_0", ")"], np.sqrt(_x)),
            (["sin", "(", "X_0", ")"], np.sin(_x)),
            (["cos", "(", "X_0", ")"], np.cos(_x)),
            (["exp", "(", "X_0", ")"], np.exp(_x)),
            (["tan", "(", "X_0", ")"], np.tan(_x)),
            (["arcsin", "(", "X_0", ")"], np.arcsin(_x)),
            (["arccos", "(", "X_0", ")"], np.arccos(_x)),
            (["arctan", "(", "X_0", ")"], np.arctan(_x)),
            (["sinh", "(", "X_0", ")"], np.sinh(_x)),
            (["cosh", "(", "X_0", ")"], np.cosh(_x)),
            (["tanh", "(", "X_0", ")"], np.tanh(_x)),
            (["floor", "(", "X_1", ")"], np.floor(_y)),
            (["ceil", "(", "X_1", ")"], np.ceil(_y)),
            (["ln", "(", "X_0", ")"], np.log(_x)),
            (["log", "(", "X_0", ")"], np.log10(_x)),
            (["X_0", "^-1"], 1 / _x),
            (["X_0", "^2"], _x**2),
            (["X_0", "^3"], _x**3),
            (["X_0", "^4"], _x**4),
            (["X_0", "^5"], _x**5),
            (["pi", "+", "X_0", "*", "0"], np.full(2, math.pi)),
            (["e", "+", "X_0", "*", "0"], np.full(2, math.e)),
        ],
        ids=lambda v: " ".join(v) if isinstance(v, list) else "",
    )
    def test_default_symbols_evaluate_as_named(self, tokens, expected):
        """Every predefined token computes what its name says. (implied)"""
        X = np.column_stack([self._x, self._y])
        np.testing.assert_allclose(_eval(tokens, SymbolLibrary.default_symbols(2), X), expected, rtol=1e-12)

    def test_from_symbol_list_defaults(self):
        """from_symbol_list has 25 vars by default and accepts C and X_i. (clause)"""
        assert len(SymbolLibrary.from_symbol_list(["+"]).get_symbols_of_type("var")) == 25
        assert list(SymbolLibrary.from_symbol_list(["+"], 1, None).symbols) == ["+", "X_0"]
        # listing the free constant or an in-range variable is accepted, without duplicates
        assert list(SymbolLibrary.from_symbol_list(["+", "C", "X_0"], 1).symbols) == ["+", "C", "X_0"]

    @pytest.mark.parametrize(
        "symbols, num_variables, const_symbol, fragments",
        [
            (["X_5"], 2, "C", ["X_5", "X_0..X_1", "increase num_variables"]),
            (["C"], 1, "K", ["C", "const_symbol"]),
            (["C"], 1, None, ["C", "const_symbol"]),
            (["X_0+X_1"], 2, "C", ["X_0+X_1", "add_symbol"]),  # regression: issue #7
        ],
        ids=["variable-out-of-range", "C-with-other-const", "C-without-const", "whole-expression"],
    )
    def test_from_symbol_list_error_hints(self, symbols, num_variables, const_symbol, fragments):
        """Unknown-token errors name the token and the fix. (detail)"""
        with pytest.raises(ValueError) as exc:
            SymbolLibrary.from_symbol_list(symbols, num_variables, const_symbol)
        assert all(fragment in str(exc.value) for fragment in fragments), str(exc.value)

    def test_from_symbol_list_hint_without_variables(self):
        """With no variables the hint says so, not X_0..X_-1. (regression)"""
        with pytest.raises(ValueError, match="X_0") as exc:
            SymbolLibrary.from_symbol_list(["X_0"], 0)
        assert "X_-1" not in str(exc.value)


# ── Active library ────────────────────────────────────────────────────────────


def _nest_same_library(a):
    with a:
        with a:
            pass
        assert SymbolLibrary.get_active() is a
    with pytest.raises(RuntimeError):
        SymbolLibrary.get_active()


def _same_library_in_two_threads(a):
    """Thread A enters, thread B enters and exits, then A exits: both exits must succeed."""
    a_entered, b_done, errors = threading.Event(), threading.Event(), []

    def thread_a():
        try:
            with a:
                a_entered.set()
                b_done.wait(5)
                assert SymbolLibrary.get_active() is a
        except Exception as e:
            errors.append(e)

    def thread_b():
        a_entered.wait(5)
        try:
            with a:
                pass
        except Exception as e:
            errors.append(e)
        finally:
            b_done.set()

    threads = [threading.Thread(target=thread_a), threading.Thread(target=thread_b)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert errors == []


class TestActiveLibrarySpec:
    """SymbolLibrary.__enter__, SymbolLibrary.__exit__, SymbolLibrary.get_active, SymbolLibrary.get_or_default, SymbolLibrary.set_default."""

    def test_with_block_activates_and_restores(self):
        """A with block activates a library and restores the previous one. (clause)"""
        library, other = SymbolLibrary(["+"], 1), SymbolLibrary(["*"], 1)
        with library as entered:
            assert entered is library
            assert SymbolLibrary.get_active() is library
            with other:
                assert SymbolLibrary.get_active() is other
            assert SymbolLibrary.get_active() is library
        with pytest.raises(RuntimeError, match="No active SymbolLibrary"):
            SymbolLibrary.get_active()
        with pytest.raises(ValueError, match="inside"):
            with library:
                raise ValueError("inside")
        with pytest.raises(RuntimeError):
            SymbolLibrary.get_active()

    def test_set_default(self):
        """set_default is global; with blocks are per thread. (clause)"""
        d, b = SymbolLibrary(["+"], 1), SymbolLibrary(["*"], 1)
        SymbolLibrary.set_default(d)
        assert SymbolLibrary.get_active() is d
        seen = []
        with b:
            assert SymbolLibrary.get_active() is b
            # the default is global, a with block per thread: another thread sees the default
            thread = threading.Thread(target=lambda: seen.append(SymbolLibrary.get_active()))
            thread.start()
            thread.join()
        assert seen == [d]
        SymbolLibrary.set_default(None)
        with pytest.raises(RuntimeError):
            SymbolLibrary.get_active()

    def test_get_or_default(self):
        """get_or_default: the active library, else a new default one. (clause)"""
        a = SymbolLibrary(["+"], 1)
        with a:
            assert SymbolLibrary.get_or_default() is a
        first = SymbolLibrary.get_or_default()
        second = SymbolLibrary.get_or_default()
        assert len(first) == 54
        assert first is not second
        first.add_symbol("gamma", "fn", FN_PREFIX, "f({})")
        assert "gamma" not in SymbolLibrary.get_or_default()
        # "the library get_active returns": the set_default library outside a with block
        d = SymbolLibrary(["*"], 1)
        SymbolLibrary.set_default(d)
        assert SymbolLibrary.get_or_default() is d

    @pytest.mark.parametrize(
        "scenario", [_nest_same_library, _same_library_in_two_threads], ids=["nested", "two-threads"]
    )
    def test_same_library_in_overlapping_with_blocks(self, scenario):
        """The same library works in nested and concurrent with blocks. (regression)"""
        scenario(SymbolLibrary(["+"], 1))


# ── Serialisation ─────────────────────────────────────────────────────────────


def _saved(**changes):
    """A hand-written saved library with one symbol of each type (None deletes a key)."""
    d = {
        "format_version": 1,
        "type": "SymbolLibrary",
        "symbols": {
            "+": {"symbol": "+", "type": "op", "precedence": 100, "np_fn": "({}) + ({})", "latex_str": "", "cython_id": -1},
            "sin": {"symbol": "sin", "type": "fn", "precedence": 1000, "np_fn": "np.sin({})", "latex_str": "", "cython_id": -1},
            "pi": {"symbol": "pi", "type": "lit", "precedence": 1000, "np_fn": "np.pi", "latex_str": "", "cython_id": -1},
            "C": {"symbol": "C", "type": "const", "precedence": 1000, "np_fn": "C", "latex_str": "", "cython_id": -1},
            "X_0": {"symbol": "X_0", "type": "var", "precedence": 1000, "np_fn": "X[:, 0]", "latex_str": "", "cython_id": -1},
        },
        "modules": {},
        "num_variables": 1,
    }  # fmt: skip
    d.update(changes)
    return {k: v for k, v in d.items() if v is not None}


class TestSerialisationSpec:
    """SymbolLibrary.to_dict, SymbolLibrary.from_dict."""

    def test_library_to_dict_fields(self):
        """to_dict writes the documented keys. (clause)"""
        library = SymbolLibrary(["+"], 1, modules={"m": "math"})
        d = library.to_dict()
        assert d["format_version"] == 1
        assert d["type"] == "SymbolLibrary"
        assert list(d["symbols"]) == ["+", "C", "X_0"]
        assert d["symbols"]["+"] == library["+"].to_dict()
        assert d["modules"] == {"m": "math"}
        assert d["num_variables"] == 1

    def test_library_round_trip_keeps_type_strings(self):
        """Round trip keeps symbols, type strings, constant and columns. (clause)"""
        original = SymbolLibrary.default_symbols(1)
        loaded = SymbolLibrary.from_dict(json.loads(json.dumps(original.to_dict())))
        assert loaded.to_dict() == original.to_dict()
        saved_types = {t: original.to_dict()["symbols"][t]["type"] for t in ["+", "sin", "pi", "C", "X_0"]}
        assert saved_types == {"+": "op", "sin": "fn", "pi": "lit", "C": "const", "X_0": "var"}
        assert loaded.constant_symbol == "C"
        no_const = SymbolLibrary(["+"], 1, const_symbol=None)
        assert SymbolLibrary.from_dict(no_const.to_dict()).constant_symbol is None
        # a variable added after loading reads the same column as on the original
        original.add_symbol("y", "var", LEAF, None)
        loaded.add_symbol("y", "var", LEAF, None)
        X = np.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(_eval(["y"], loaded, X), _eval(["y"], original, X))
        # custom module: functions from a registered module survive the round trip
        original = SymbolLibrary(["+"], 1, modules={"sp": "scipy.special"})
        original.add_symbol("gamma", "fn", FN_PREFIX, "sp.gamma({})", r"\Gamma({})")
        loaded = SymbolLibrary.from_dict(json.loads(json.dumps(original.to_dict())))
        assert loaded.to_dict() == original.to_dict()
        np.testing.assert_allclose(_eval(["gamma", "(", "X_0", ")"], loaded, [[4.0], [5.0]]), [6.0, 24.0])
        # hand-written type strings are part of the saved format, so a hand-written file must load
        hand = SymbolLibrary.from_dict(_saved())
        assert {t: hand.get_symbols_of_type(t) for t in ["op", "fn", "lit", "const", "var"]} == {
            "op": ["+"], "fn": ["sin"], "lit": ["pi"], "const": ["C"], "var": ["X_0"]
        }  # fmt: skip

    @pytest.mark.parametrize(
        "changes, error, match",
        [
            ({"format_version": 2}, ValueError, "format_version.*2"),
            ({"modules": None, "preamble": ["import os"]}, ValueError, "import os"),
            ({"symbols": {**_saved()["symbols"], "K": {"symbol": "K", "type": "const", "precedence": 1000, "np_fn": "K", "latex_str": "", "cython_id": -1}}}, ValueError, "const"),
            ({"modules": {"np": "numpy"}}, ValueError, "np"),
            ({"symbols": {"t": {"symbol": "t", "type": "foo", "precedence": 1000, "np_fn": "1", "latex_str": "", "cython_id": -1}}}, ValueError, "type"),
            ({"symbols": None}, KeyError, "symbols"),
            ({"num_variables": None}, KeyError, "num_variables"),
            ({"modules": {"z": "no_such_mod_xyz"}}, ImportError, "no_such_mod_xyz"),
            pytest.param({"symbols": {"plus": {**_saved()["symbols"]["+"]}}}, ValueError, "plus", id="key-differs-from-symbol"),
            pytest.param({"type": "Grammar"}, ValueError, "type", id="wrong-type"),
            pytest.param({"symbols": 3}, ValueError, "symbols", id="symbols-not-dict"),
            pytest.param({"symbols": {"+": "plus"}}, ValueError, "symbols", id="symbol-entry-not-dict"),
        ],
        ids=["format-version", "bad-preamble", "two-constants", "np-alias", "bad-symbol", "no-symbols", "no-num-variables", "unimportable", "key-differs-from-symbol", "wrong-type",
             "symbols-not-dict", "symbol-entry-not-dict"],
    )  # fmt: skip
    def test_library_from_dict_invalid_raises(self, changes, error, match):
        """from_dict raises for invalid or corrupt saved data. (clause)"""
        with pytest.raises(error, match=match):
            SymbolLibrary.from_dict(_saved(**changes))

    @pytest.mark.parametrize(
        "changes",
        [
            {"format_version": None},
            {"type": None},  # detail: saves from before October 2025 have no "type"
            {"modules": None},  # detail: neither modules nor preamble -> no modules
            {"modules": None, "preamble": ["import numpy as np"]},
            {"modules": {}, "preamble": ["import os"]},  # preamble ignored when modules is given
        ],
        ids=["no-format-version", "no-type", "no-modules-no-preamble", "numpy-preamble", "preamble-ignored"],
    )
    def test_library_from_dict_legacy(self, changes):
        """Old saves without format_version, type or modules load. (detail)"""
        loaded = SymbolLibrary.from_dict(_saved(**changes))
        assert list(loaded) == ["+", "sin", "pi", "C", "X_0"]
        assert loaded.modules == {}


# ── Copy ──────────────────────────────────────────────────────────────────────


class TestCopySpec:
    """SymbolLibrary.__copy__, SymbolLibrary.__deepcopy__."""

    @pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"])
    def test_copy_is_independent(self, copier):
        """copy and deepcopy give an independent library. (clause)"""
        original = SymbolLibrary(["+", "sin"], 1, modules={"m": "math"})
        before = original.to_dict()
        new = copier(original)
        assert new.to_dict() == before
        assert new.constant_symbol == "C"
        assert new.get("C_1") == new["C"]
        new.add_symbol("cos", "fn", FN_PREFIX, "np.cos({})")
        new.modules["o"] = "os"
        assert original.to_dict() == before
        original.remove_symbol("sin")
        assert "sin" in new


# ── Symbol.extras ─────────────────────────────────────────────────────────────

_SL = SymbolLibrary.default_symbols(4)
_SIN = ("sin", "fn", FN_PREFIX, "np.sin({})")
_GRID = np.array([-3, -2.5, -2, -1, -0.5, 0, 0.5, 1, 2, 2.5, 3])
_COMPARE = {"==": np.equal, "<": np.less, "<=": np.less_equal, ">": np.greater}


def _apply(token, *operands):
    """Tokens of the symbol applied to bracketed operands."""
    a, *b = (["(", *operand, ")"] for operand in operands)
    if b:
        return [*a, token, *b[0]]
    if _SL[token].precedence > 0:
        return [token, *a]
    return [*a, token]


def _call(token, *columns):
    """Values of the symbol applied to arrays (or numbers) of operands."""
    columns = np.broadcast_arrays(*columns)
    return _eval(_apply(token, *([f"X_{i}"] for i in range(len(columns)))), _SL, np.column_stack(columns))


class TestExtras:
    """Symbol.extras and the extras of the predefined symbols."""

    @pytest.mark.parametrize(
        "token, symbol_type, python_str",
        [
            ("log", "fn", "np.log({})"),
            ("log", "fn", "np.log10( {} )"),
            ("lg", "fn", "np.log10({})"),
            ("log", "lit", "np.log10({})"),
        ],
        ids=["other-function", "only-spaces", "other-token", "other-type"],
    )
    def test_predefined_extras_need_the_predefined_meaning(self, token, symbol_type, python_str):
        """Extras are predefined for the same token, type and python_str only. (clause)"""
        assert Symbol("log", "fn", FN_PREFIX, "np.log10({})").extras == _SL["log"].extras != {}
        assert Symbol(token, symbol_type, LEAF, python_str).extras == {}

    def test_given_extras_are_merged(self):
        """Given extras are added or replace, None removes them. (clause)"""
        # Through add_symbol, which passes them on.
        library = SymbolLibrary(num_variables=1)
        library.add_symbol(*_SIN, extras={"note": [1], "inverse": "arcsin", "parity": None})
        expected = {**_SL["sin"].extras, "note": [1], "inverse": "arcsin"}
        del expected["parity"]
        assert library["sin"].extras == expected

    @pytest.mark.parametrize(
        "extras",
        [{"note": {"a": (1, 2)}, "parity": None}, {"derivative": ["d{0}"], "undefined": [[("{0}", "not integer")]]}],
        ids=["own-and-removed", "replaced"],
    )
    def test_extras_survive_saving_and_copying(self, extras):
        """Extras survive saving and copying and count in equality. (clause)"""
        s = Symbol(*_SIN, extras=extras)
        library = SymbolLibrary(num_variables=1)
        library.add_symbol(*_SIN, extras=extras)
        for new in (
            SymbolLibrary.from_dict(json.loads(json.dumps(library.to_dict())))["sin"],
            Symbol.from_dict(json.loads(json.dumps(s.to_dict()))),
            pickle.loads(pickle.dumps(s)),
            copy.deepcopy(s),
        ):
            assert new == s and hash(new) == hash(s) and new.extras == s.extras
        assert s != Symbol(*_SIN)
        assert dataclasses.asdict(s)["extras"] == s.extras

    def test_only_changed_extras_are_saved(self):
        """Only changed extras are saved; fingerprints stay. (clause)"""
        assert not any("extras" in d for d in _SL.to_dict()["symbols"].values())
        assert Symbol(*_SIN, extras={"parity": None, "note": 1}).to_dict()["extras"] == {"parity": None, "note": 1}
        same = {"derivative": list(_SL["sin"].extras["derivative"]), "parity": "odd", "absent": None}
        assert "extras" not in Symbol(*_SIN, extras=same).to_dict()

    def test_replaced_symbol_gets_its_own_predefined_extras(self):
        """dataclasses.replace keeps given extras, not another function's. (regression)"""
        s = Symbol(*_SIN, extras={"parity": None, "note": 1})
        cosine = dataclasses.replace(s, python_str="np.cos({})")  # no predefined "sin" computes this
        assert cosine.extras == {"note": 1}
        assert dataclasses.replace(s, latex_str=r"\sin {}").extras == s.extras

    def test_extras_of_a_symbol_can_be_given_to_another(self):
        """add_symbol takes all extras of another symbol. (implied)"""
        library = SymbolLibrary(num_variables=1)
        library.add_symbol("sine", "fn", FN_PREFIX, "np.sin({})", extras=_SL["sin"].extras)
        assert library["sine"].extras == _SL["sin"].extras

    def test_extras_cannot_be_changed(self):
        """Extras are read-only and a copy of the given dict. (clause)"""
        given = {"note": [1]}
        s = Symbol("f", "fn", FN_PREFIX, "f({})", extras=given)
        given["note"].append(2)
        assert s.extras == {"note": [1]}
        with pytest.raises(TypeError, match="item assignment"):
            s.extras["note"] = 1

    @pytest.mark.parametrize("token", [t for t in _OPS + _FNS if t not in ("floor", "ceil")])
    def test_predefined_derivative(self, token):
        """The rule gives the derivative (central differences), for any signs. (clause)"""
        rng = np.random.default_rng(0)
        X = rng.uniform(0.15, 0.9, (50, 4)) * rng.choice([-1, 1], (50, 4))
        n, h = 2 if token in _OPS else 1, 1e-6
        numeric = (
            _call(token, *(X + h * X[:, [2, 3, 0, 1]]).T[:n]) - _call(token, *(X - h * X[:, [2, 3, 0, 1]]).T[:n])
        ) / (2 * h)
        names = {"{0}": "X_0", "{1}": "X_1", "d{0}": "X_2", "d{1}": "X_3"}
        rule = _eval([names.get(t, t) for t in _SL[token].extras["derivative"]], _SL, X)
        defined = np.isfinite(numeric)  # e.g. ln has no value for negative operands
        assert defined.sum() >= 10
        np.testing.assert_allclose(rule[defined], numeric[defined], rtol=1e-6, atol=1e-8)

    @pytest.mark.parametrize("token", _OPS + _FNS)
    def test_predefined_undefined(self, token):
        """The result is not finite exactly in the listed cases. (clause)"""
        a, b = (g.ravel() for g in np.meshgrid(_GRID, _GRID))
        operands = {"{0}": a, "{1}": b}
        expected = np.zeros(len(a), dtype=bool)
        for case in _SL[token].extras["undefined"]:
            holds = np.ones(len(a), dtype=bool)
            for operand, comparison, *value in case:
                column = operands[operand]
                holds &= column % 1 != 0 if comparison == "not integer" else _COMPARE[comparison](column, *value)
            expected |= holds
        np.testing.assert_array_equal(~np.isfinite(_call(token, *([a, b] if token in _OPS else [a]))), expected)

    @pytest.mark.parametrize("token", _OPS)
    def test_predefined_operator_properties(self, token):
        """The algebraic properties hold, and those that hold are listed. (clause)"""
        a, b, c = (g.ravel() for g in np.meshgrid(_GRID, _GRID, _GRID))

        def equal(x, y):
            return bool(np.allclose(x, y, rtol=1e-12, atol=1e-12, equal_nan=True))

        expected = {
            "commutative": equal(_call(token, a, b), _call(token, b, a)),
            "associative": equal(_call(token, _call(token, a, b), c), _call(token, a, _call(token, b, c))),
        }
        for number in (0, 1):
            left, right = _call(token, number, a), _call(token, a, number)
            if equal(right, a):
                expected["identity" if equal(left, a) else "right_identity"] = number
            if equal(left, number) and equal(right, number):
                expected["absorbing"] = number
        extras = _SL[token].extras
        assert {k: v for k, v in extras.items() if k not in ("derivative", "undefined")} == expected

    @pytest.mark.parametrize("token", _FNS)
    def test_predefined_function_properties(self, token):
        """Parity and inverse hold, and those that hold are listed. (clause)"""
        x = np.linspace(-3, 3, 241)
        y, mirrored = _call(token, x), _call(token, -x)
        defined = np.isfinite(y)
        parity = [p for p, sign in (("even", 1), ("odd", -1)) if np.allclose(y, sign * mirrored, equal_nan=True)]
        inverse = [f for f in _FNS if np.allclose(_call(f, y[defined]), x[defined], rtol=1e-9, atol=1e-9)]
        extras = _SL[token].extras
        assert [extras[k] for k in ("parity",) if k in extras] == parity
        assert [extras[k] for k in ("inverse",) if k in extras] == inverse

    @pytest.mark.parametrize(
        "symbol_type, extras, expected",
        [
            ("fn", {"undefined": []}, {"undefined": ()}),
            (
                "fn",
                {"undefined": [[("{0}", "==", 0), ("{0}", "!=", 0), ("{0}", "<", 0),
                                ("{0}", "<=", 0), ("{0}", ">", 0), ("{0}", ">=", 0)]]},
                {"undefined": ((("{0}", "==", 0), ("{0}", "!=", 0), ("{0}", "<", 0),
                                ("{0}", "<=", 0), ("{0}", ">", 0), ("{0}", ">=", 0)),)},
            ),
            (
                "op",
                {"derivative": ["d{0}", "-", "d{1}"], "undefined": [[("{0}", "==", 0), ("{1}", "not integer")]]},
                {"derivative": ("d{0}", "-", "d{1}"), "undefined": ((("{0}", "==", 0), ("{1}", "not integer")),)},
            ),
            (
                "op",
                {"commutative": False, "associative": False, "identity": 0, "right_identity": 0, "absorbing": 0},
                {"commutative": False, "associative": False, "identity": 0, "right_identity": 0, "absorbing": 0},
            ),
            ("fn", {"parity": "even"}, {"parity": "even"}),
            ("lit", {"source": "CODATA"}, {"source": "CODATA"}),
        ],
        ids=["never-undefined", "all-comparisons", "op-rule", "false-and-zero", "even", "own-key-on-lit"],
    )  # fmt: skip
    def test_valid_extras_are_accepted(self, symbol_type, extras, expected):
        """Valid values are kept, also empty, False and 0. (boundary)"""
        assert Symbol("f", symbol_type, LEAF, "f", extras=extras).extras == expected

    @pytest.mark.parametrize(
        "symbol_type, extras, error, named",
        [
            ("fn", {"derivative": "d{0}"}, ValueError, "derivative"),
            ("fn", {"derivative": []}, ValueError, "derivative"),
            ("fn", {"derivative": ["d{1}"]}, ValueError, "derivative"),
            ("fn", {"undefined": [("{0}", "<", 0)]}, ValueError, "undefined"),
            ("fn", {"undefined": [[]]}, ValueError, "undefined"),
            ("fn", {"undefined": [[("{1}", "<", 0)]]}, ValueError, "undefined"),
            ("fn", {"undefined": [[("{0}", "~", 0)]]}, ValueError, "undefined"),
            ("fn", {"undefined": [[("{0}", "<", math.inf)]]}, ValueError, "undefined"),
            ("op", {"commutative": 1}, ValueError, "commutative"),
            ("op", {"associative": 1}, ValueError, "associative"),
            ("op", {"identity": True}, ValueError, "identity"),
            ("op", {"right_identity": math.nan}, ValueError, "right_identity"),
            ("op", {"absorbing": "0"}, ValueError, "absorbing"),
            ("fn", {"inverse": ""}, ValueError, "inverse"),
            ("fn", {"note": 1, "parity": "none"}, ValueError, "parity"),
            ("fn", {"commutative": True}, ValueError, "commutative"),
            ("op", {"parity": "odd"}, ValueError, "parity"),
            ("lit", {"derivative": ["0"]}, ValueError, "derivative"),
            ("fn", {"note": object()}, TypeError, "note"),
            ("fn", {1: "note"}, TypeError, "string keys"),
            ("fn", ["note"], TypeError, "string keys"),
        ],
        ids=["derivative-str", "derivative-empty", "derivative-second-operand", "undefined-no-cases", "undefined-empty-case",
             "undefined-second-operand", "undefined-comparison", "undefined-inf", "commutative-int", "associative-int",
             "identity-bool", "right-identity-nan", "absorbing-str", "inverse-empty", "parity-after-own-key", "op-key-on-fn", "fn-key-on-op", "derivative-on-lit", "unsaveable-value",
             "non-str-key", "not-a-dict"],
    )  # fmt: skip
    def test_invalid_extras_raise(self, symbol_type, extras, error, named):
        """Invalid extras raise an error naming the symbol and the key. (clause)"""
        with pytest.raises(error, match="'f'") as raised:
            Symbol("f", symbol_type, LEAF, "f", extras=extras)
        assert named in str(raised.value)

    @pytest.mark.parametrize("token", ["floor", "ceil"])
    def test_floor_and_ceil_have_no_derivative(self, token):
        """floor and ceil have extras, but on purpose no derivative. (detail)"""
        assert "undefined" in _SL[token].extras
        assert "derivative" not in _SL[token].extras
