import warnings

import numpy as np
import pytest

from SRToolkit.utils.expression_generator import generate_n_expressions
from SRToolkit.utils.expression_tree import tokens_to_tree
from SRToolkit.utils.grammar import Grammar, GrammarConstraint, Rule
from SRToolkit.utils.symbol_library import SymbolLibrary

START_TEXT = "# start: S\nS -> 'a'\nF -> 'b'"
TWO_STEP_TEXT = "E -> A A A\nA -> 'x'"
MANY_TOKENS = Grammar([Rule("E", [f"t{i}"]) for i in range(200)], start="E")


class RaisingConstraint(GrammarConstraint):
    def allows(self, slot, rule, global_):
        raise ValueError("boom")


class ScriptedConstraint(GrammarConstraint):
    """Allows only the token at the attempt's position in ``script``; '-' allows none (invalid)."""

    def __init__(self, script):
        self.script = script
        self.calls = {}

    def allows(self, slot, rule, global_):
        # each rule is checked once per derivation attempt, so its own call count is the attempt index
        i = self.calls.get(rule.rhs[0], 0)
        self.calls[rule.rhs[0]] = i + 1
        return i < len(self.script) and self.script[i] == rule.rhs[0]


def scripted(script):
    """Grammar E -> 'x' | 'y' whose n-th derivation attempt yields script[n] ('-': a dead end)."""
    g = Grammar([Rule("E", ["x"]), Rule("E", ["y"])], start="E")
    g.add_constraint(ScriptedConstraint(script))
    return g


class TestGenerateNExpressions:
    @pytest.mark.parametrize(
        ("make", "kwargs", "expected"),
        [
            (
                lambda: Grammar([Rule("E", ["x"]), Rule("E", ["y"]), Rule("E", ["z"])], start="E"),
                {},
                {("x",), ("y",), ("z",)},
            ),
            (lambda: "E -> 'a' | 'b' 'c'", {"start": "E"}, {("a",), ("b", "c")}),
            (
                lambda: SymbolLibrary.from_symbol_list([], 2, const_symbol=None),
                {"max_expression_length": 1},
                {("X_0",), ("X_1",)},
            ),
        ],
        ids=["grammar", "string", "library"],
    )
    def test_finite_language_is_enumerated(self, make, kwargs, expected):
        """Asking for a whole finite language returns all of it. (clause)"""
        np.random.seed(0)
        result = generate_n_expressions(make(), len(expected), verbose=False, **kwargs)
        assert len(result) == len(expected)
        assert {tuple(e) for e in result} == expected

    def test_library_samples_are_unique_parseable_infix(self):
        """Library samples are distinct token lists that parse as infix. (clause)"""
        sl = SymbolLibrary.default_symbols(2)
        np.random.seed(0)
        result = generate_n_expressions(sl, 30, verbose=False)
        assert len({tuple(e) for e in result}) == 30
        for expr in result:
            tokens_to_tree(expr, sl)

    def test_unique_keys_on_token_list(self):
        """['1', '2'] and ['12'] are different expressions. (clause)"""
        np.random.seed(0)
        result = generate_n_expressions("E -> '1' '2' | '12'", 2, start="E", verbose=False)
        assert sorted(result) == [["1", "2"], ["12"]]

    def test_unique_false_allows_duplicates(self):
        """unique=False repeats the only expression of the language. (clause)"""
        sl = SymbolLibrary.from_symbol_list([], 1, const_symbol=None)
        result = generate_n_expressions(sl, 3, unique=False, verbose=False, max_expression_length=1)
        assert result == [["X_0"], ["X_0"], ["X_0"]]

    def test_max_expression_length_bounds_tokens(self):
        """Only expressions with at most max_expression_length tokens, brackets not counted. (clause)"""
        np.random.seed(0)
        result = generate_n_expressions(
            "E -> '(' 'x' ')' '+' E [0.5] | 'x' [0.5]", 2, start="E", verbose=False, max_expression_length=3
        )
        assert sorted(result) == [["(", "x", ")", "+", "x"], ["x"]]

    @pytest.mark.parametrize("max_len", [0, -1], ids=["zero", "negative"])
    def test_nonpositive_max_length_is_unbounded(self, max_len):
        """max_expression_length <= 0 accepts a 60-token expression. (clause)"""
        g = Grammar([Rule("E", ["x"] * 60)], start="E")
        result = generate_n_expressions(g, 1, verbose=False, max_expression_length=max_len)
        assert result == [["x"] * 60]

    @pytest.mark.parametrize(
        ("make", "steps", "expected"),
        [
            (lambda: Grammar.from_grammar_string(TWO_STEP_TEXT, start="E"), 4, [["x"] * 3]),
            (
                lambda: Grammar([Rule("E", ["A"] * 1200), Rule("A", ["x"])], start="E"),
                -1,
                [["x"] * 1200],
            ),
        ],
        ids=["exact", "negative-unlimited"],
    )
    def test_max_derivation_steps_limits_rule_applications(self, make, steps, expected):
        """Exactly enough steps succeed; negative steps are unlimited. (boundary)"""
        result = generate_n_expressions(make(), 1, verbose=False, max_derivation_steps=steps, max_expression_length=0)
        assert result == expected

    @pytest.mark.parametrize(
        ("make", "kwargs", "expected"),
        [
            pytest.param(
                lambda: START_TEXT,
                {},
                [["a"]],
                id="string-start-line",
            ),
            pytest.param(lambda: START_TEXT, {"start": "F"}, [["b"]], id="string-override"),
            pytest.param(
                lambda: Grammar([Rule("S", ["a"]), Rule("F", ["b"])], start="S"),
                {"start": "F"},
                [["b"]],
                id="grammar-override",
            ),
        ],
    )
    def test_start_selects_nonterminal(self, make, kwargs, expected):
        """start=None uses the grammar's start; a value overrides it. (clause)"""
        description = make()
        assert generate_n_expressions(description, 1, verbose=False, **kwargs) == expected
        # a Grammar input keeps its own start symbol
        assert getattr(description, "start", "S") == "S"

    def test_exhausted_language_warns_and_returns_fewer(self):
        """Too many duplicates in a row: warn and return what was found. (clause)"""
        g = Grammar([Rule("E", ["x"]), Rule("E", ["y"])], start="E")
        np.random.seed(0)
        with pytest.warns(UserWarning):
            result = generate_n_expressions(g, 5, verbose=False, max_consecutive_uniqueness_failures=10)
        assert sorted(result) == [["x"], ["y"]]

    def test_same_seed_same_output_regardless_of_verbose(self):
        """Same np.random seed, same output; verbose only shows progress. (implied)"""
        sl = SymbolLibrary.default_symbols(2)
        # seed 1's first sample has 18 tokens: with the cap it is invalid, so verbose
        # runs through an invalid attempt before the first valid sample.
        np.random.seed(1)
        quiet = generate_n_expressions(sl, 10, verbose=False, max_expression_length=10)
        np.random.seed(1)
        loud = generate_n_expressions(sl, 10, verbose=True, max_expression_length=10)
        np.random.seed(2)
        other = generate_n_expressions(sl, 10, verbose=False, max_expression_length=10)
        assert quiet == loud
        assert quiet != other

    @pytest.mark.parametrize(
        ("make", "kwargs"),
        [
            (lambda: "E -> 'x' 'x'", {"max_expression_length": 1}),
            (lambda: TWO_STEP_TEXT, {"max_derivation_steps": 3}),
            (lambda: scripted("x--x"), {"max_consecutive_generation_failures": 2}),
        ],
        ids=["too-long", "step-limit", "exactly-limit"],
    )
    def test_consecutive_invalid_samples_raise(self, make, kwargs):
        """Invalid attempts in a row up to the limit raise RuntimeError. (clause)"""
        kwargs = {"max_consecutive_generation_failures": 3, **kwargs}
        with pytest.raises(RuntimeError, match="max_consecutive_generation_failures"):
            generate_n_expressions(make(), 2, start="E", unique=False, verbose=False, **kwargs)

    @pytest.mark.parametrize(
        ("make", "kwargs", "error", "match"),
        [
            pytest.param(
                lambda: 42,
                {},
                TypeError,
                "expression_description",
                id="wrong-type",
            ),
            pytest.param(
                lambda: "E -> 'a'",
                {},
                ValueError,
                "(?i)start",
                id="string-without-start",
            ),
            pytest.param(
                lambda: SymbolLibrary.default_symbols(1),
                {"start": "Q"},
                ValueError,
                "Q",
                id="library-unknown-start",
            ),
        ],
    )
    def test_invalid_input_raises(self, make, kwargs, error, match):
        """Invalid inputs raise a clear error. (clause)"""
        with pytest.raises(error, match=match):
            generate_n_expressions(make(), 1, verbose=False, **kwargs)

    @pytest.mark.parametrize("n", [0, -1], ids=["zero", "negative"])
    def test_nonpositive_num_expressions_returns_empty(self, n):
        """num_expressions <= 0 returns []. (detail: decided)"""
        g = Grammar([Rule("E", ["x"])], start="E")
        assert generate_n_expressions(g, n, verbose=False) == []

    @pytest.mark.parametrize(
        ("make", "n", "expected_warnings"),
        [
            (lambda: scripted("x" * 99 + "-" * 402 + "x"), 100, 1),
            (lambda: scripted("x" * 99 + "-" * 401 + "x"), 100, 1),
            (lambda: scripted("x" * 98 + "-" * 401 + "xx"), 100, 0),
            (lambda: scripted("x----" * 100 + "x"), 101, 0),
        ],
        ids=["twice-above-once", "401-of-500", "401-of-499", "400-of-500"],
    )
    def test_invalid_ratio_warning_emitted_once(self, make, n, expected_warnings):
        """>80 % invalid after >= 500 attempts warns once. (detail: decided)"""
        np.random.seed(0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            generate_n_expressions(
                make(),
                n,
                start="E",
                unique=False,
                verbose=False,
                max_expression_length=1,
                max_consecutive_generation_failures=10000,
            )
        assert sum(issubclass(w.category, UserWarning) for w in caught) == expected_warnings

    def test_generation_failure_counter_resets(self):
        """A valid sample resets the generation-failure count. (detail: decided)"""
        result = generate_n_expressions(
            scripted("-x-x"), 2, unique=False, verbose=False, max_consecutive_generation_failures=2
        )
        assert result == [["x"], ["x"]]

    def test_uniqueness_failure_counter_resets(self):
        """A new sample resets the duplicate count. (detail: decided)"""
        np.random.seed(0)
        result = generate_n_expressions(MANY_TOKENS, 200, verbose=False, max_consecutive_uniqueness_failures=500)
        assert sorted(tuple(e) for e in result) == sorted((f"t{i}",) for i in range(200))

    @pytest.mark.parametrize(
        ("script", "expected", "expected_warnings"),
        [("xx-xy", [["x"], ["y"]], 0), ("xx-xxy", [["x"]], 1)],
        ids=["invalid-not-counted", "invalid-not-reset"],
    )
    def test_duplicate_run_ignores_invalid_attempts(self, script, expected, expected_warnings):
        """Invalid attempts neither count as nor break a duplicate run. (detail: decided)"""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = generate_n_expressions(scripted(script), 2, verbose=False, max_consecutive_uniqueness_failures=3)
        assert result == expected
        assert sum(issubclass(w.category, UserWarning) for w in caught) == expected_warnings

    def test_constraint_exception_propagates(self):
        """An exception raised by a constraint reaches the caller. (detail: decided)"""
        g = Grammar([Rule("E", ["x"])], start="E")
        g.add_constraint(RaisingConstraint())
        with pytest.raises(ValueError, match="boom"):
            generate_n_expressions(g, 1, verbose=False)
