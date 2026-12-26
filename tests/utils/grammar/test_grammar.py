"""Tests for SRToolkit/utils/grammar/grammar.py (written from the docstrings)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from SRToolkit.utils import tokens_to_tree
from SRToolkit.utils import units as u
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_constraints import (
    ConsistentUnits,
    ExpressionConstraint,
    MaxConstants,
    MaxSymbolCount,
    MaxTreeDepth,
    NoNesting,
    OutputBounds,
    RequiredVariables,
)
from SRToolkit.utils.grammar import (
    DerivationError,
    Grammar,
    GrammarConstraint,
    MaxDepth,
    MaxNodes,
    ParseTree,
    ParseTreeNode,
    Rule,
)
from SRToolkit.utils.symbol_library import LEAF, SymbolLibrary
from SRToolkit.utils.types import CheckResult


def _leaf(symbol: str) -> ParseTreeNode:
    """Terminal leaf node (no rule applied, no children)."""
    return ParseTreeNode(symbol, None)


_R_EADD = Rule("E", ["E", "+", "F"])
_R_EF = Rule("E", ["F"])
_R_FX = Rule("F", ["x"])
_R_FY = Rule("F", ["y"])


def _g_ef() -> Grammar:
    """E -> E '+' F | F ; F -> 'x' | 'y', start E."""
    return Grammar([_R_EADD, _R_EF, _R_FX, _R_FY], start="E")


def _ab_tree() -> ParseTree:
    """Asymmetric tree for ``x + y``: pre-order, post-order and BFS rule orders differ."""
    left = ParseTreeNode("E", _R_EF, [ParseTreeNode("F", _R_FX, [_leaf("x")])])
    right = ParseTreeNode("F", _R_FY, [_leaf("y")])
    return ParseTree(ParseTreeNode("E", _R_EADD, [left, _leaf("+"), right]))


class RejectY(GrammarConstraint):
    """Serialisable user constraint: never offers a rule with rhs ``["y"]``."""

    def allows(self, slot, rule, global_):
        return rule.rhs != ["y"]

    @classmethod
    def from_dict(cls, d):
        return cls()


class _CountAttempts(GrammarConstraint):
    """Rejects every rule (a dead end) and counts the calls, one per attempt on E -> x."""

    def __init__(self):
        self.calls = 0

    def allows(self, slot, rule, global_):
        self.calls += 1
        return False


class _RaiseInAllows(GrammarConstraint):
    """User constraint whose allows raises the given exception and counts the calls."""

    def __init__(self, exc):
        self.exc = exc
        self.calls = 0

    def allows(self, slot, rule, global_):
        self.calls += 1
        raise self.exc


class TestRuleSpec:
    def test_rule_defaults(self):
        """Weight defaults to 1.0 and name to None, also in from_dict. (clause, detail)"""
        assert Rule("E", ["x"]) == Rule("E", ["x"], 1.0, None) == Rule.from_dict({"lhs": "E", "rhs": ["x"]})

    def test_rule_dict_round_trip(self):
        """to_dict lists lhs, rhs, weight, name and survives JSON. (clause)"""
        r = Rule("E", ["E", "+", "F"], weight=0.4, name="E_add_+")
        d = r.to_dict()
        assert d == {"lhs": "E", "rhs": ["E", "+", "F"], "weight": 0.4, "name": "E_add_+"}
        assert Rule.from_dict(json.loads(json.dumps(d))) == r

    @pytest.mark.parametrize(
        "line, expected",
        [
            (
                "F -> F '*' T | 'sin' '(' E ')' [2]",
                [Rule("F", ["F", "*", "T"], 1.0), Rule("F", ["sin", "(", "E", ")"], 2.0)],
            ),
            ("E -> 'F' | F", [Rule("E", ["F"]), Rule("E", ["F"])]),
            ("E->'x'", [Rule("E", ["x"])]),
            # decided: a quoted token may contain spaces
            ("E -> 'hello world'", [Rule("E", ["hello world"])]),
        ],
        ids=["alternatives-and-weights", "quotes-do-not-mark-terminals", "no-spaces", "quoted-space"],
    )
    def test_from_line_parses_alternatives(self, line, expected):
        """One unnamed rule per alternative, quotes stripped. (clause)"""
        assert Rule.from_line(line) == expected

    @pytest.mark.parametrize(
        "line, match",
        [
            ("E 'x'", "->"),
            ("E -> 'x' [a]", "'a'"),
            (" -> 'x'", "(?i)lhs|left"),
            ("E -> ", "(?i)alternative|rhs|right"),
        ],
        ids=["no-arrow", "bad-weight", "empty-lhs", "no-alternatives"],
    )
    def test_from_line_invalid_raises(self, line, match):
        """An invalid production raises ValueError naming the problem. (clause)"""
        with pytest.raises(ValueError, match=match):
            Rule.from_line(line)

    @pytest.mark.parametrize(
        "parse",
        [
            lambda: Rule.from_line("E -> 'x' |"),
            lambda: Rule.from_line("E -> | 'x'"),
            lambda: Grammar.from_grammar_string("E -> 'x' |", start="E"),
            lambda: Rule.from_line("E -> 'x' | [2]"),
        ],
        ids=["from_line-trailing", "from_line-leading", "from_grammar_string", "weight-only"],
    )
    def test_empty_alternative_raises(self, parse):
        """An empty alternative raises ValueError (decided). (detail)"""
        with pytest.raises(ValueError):
            parse()

    def test_empty_rhs_raises(self):
        """A rule with an empty rhs raises ValueError (decided). (detail)"""
        with pytest.raises(ValueError, match="(?i)rhs|empty"):
            Rule("E", [])

    @pytest.mark.parametrize(
        "line, expected",
        [
            ("E -> E '|' F", [Rule("E", ["E", "|", "F"])]),
            ("E -> E '->' F", [Rule("E", ["E", "->", "F"])]),
        ],
        ids=["pipe", "arrow"],
    )
    def test_from_line_quoted_separator_is_a_token(self, line, expected):
        """A quoted '|' or '->' is a terminal, not a separator (decided). (detail)"""
        assert Rule.from_line(line) == expected

    @pytest.mark.parametrize(
        "build",
        [lambda: Rule("E", ["x"], -1.0), lambda: Rule.from_line("E -> 'x' [-1]")],
        ids=["Rule", "from_line"],
    )
    def test_negative_weight_raises(self, build):
        """A negative weight raises ValueError naming it (decided). (detail)"""
        with pytest.raises(ValueError, match="-1"):
            build()


class TestParseTreeSpec:
    def test_to_token_list_is_left_to_right(self):
        """Tokens are the leaves, left to right. (clause)"""
        assert _ab_tree().to_token_list() == ["x", "+", "y"]

    def test_productions_used_is_preorder(self):
        """Rules come in pre-order and are the applied objects. (clause)"""
        used = _ab_tree().productions_used()
        assert [id(r) for r in used] == [id(_R_EADD), id(_R_EF), id(_R_FX), id(_R_FY)]

    def test_leaf_only_tree(self):
        """A single-leaf tree has that token and no productions. (boundary)"""
        pt = ParseTree(_leaf("y"))
        assert (pt.to_token_list(), pt.productions_used()) == (["y"], [])


class TestGrammarRulesSpec:
    def test_nonterminals_are_lhs_symbols(self):
        """Non-terminals are the lhs symbols; add_rule updates all views. (clause)"""
        g = _g_ef()
        assert g.nonterminals == {"E", "F"}
        assert g.is_pcfg() is False
        rg = Rule("G", ["z"], 0.5)
        g.add_rule(rg)
        assert g.nonterminals == {"E", "F", "G"}
        assert g.rules_for("G") == [rg]
        assert g.is_pcfg() is True

    def test_rules_for_keeps_insertion_order(self):
        """rules_for returns only that lhs, in insertion order. (clause)"""
        ra, rb, rc = Rule("E", ["a"]), Rule("F", ["b"]), Rule("E", ["c"])
        assert Grammar([ra, rb, rc]).rules_for("E") == [ra, rc]

    @pytest.mark.parametrize(
        "weights, expected",
        [((1.0, 1.0), False), ((1.0, 0.5), True), ((2.0, 2.0), True), ((0.0, 1.0), True)],
        ids=["all-one", "one-0.5", "all-2.0", "zero-weight"],
    )
    def test_is_pcfg(self, weights, expected):
        """PCFG iff some weight differs from 1.0, even if all equal. (clause)"""
        g = Grammar([Rule("E", ["x"], weights[0]), Rule("E", ["y"], weights[1])])
        assert g.is_pcfg() is expected

    def test_empty_grammar_and_unknown_nonterminal(self):
        """Empty grammar has nothing; unknown lhs gives []. (boundary)"""
        g = Grammar()
        assert (g.nonterminals, g.start, g.is_pcfg(), g.rules_for("E")) == (set(), None, False, [])
        assert _g_ef().rules_for("x") == []
        assert _g_ef().rules_for("Z") == []

    def test_grammar_does_not_alias_lists(self):
        """Mutating the input or returned list leaves the grammar intact. (implied)"""
        rules = [_R_FX]
        g = Grammar(rules)
        rules.append(_R_FY)
        g.rules_for("F").append(_R_FY)
        assert g.rules_for("F") == [_R_FX]

    def test_add_rule_duplicate_is_kept(self):
        """A duplicate rule is kept twice (decided). (detail)"""
        g = Grammar([_R_FX, _R_FY])
        g.add_rule(_R_FX)
        assert g.rules_for("F") == [_R_FX, _R_FY, _R_FX]


class TestUnknownTokensSpec:
    def test_unknown_tokens_classifies_terminals(self):
        """Library symbols, C_k, brackets and numbers are known. (clause)"""
        lib = SymbolLibrary.from_symbol_list(["+", "*", "sin"], num_variables=1)
        g = Grammar(
            Rule.from_line("E -> E '+' F | F")
            + Rule.from_line(
                "F -> 'sin' '(' E ')' | 'X_0' | 'C' | 'C_0' | '2' | '-1.5' | '1e-3' | 'inf' "
                "| 'pi' | 'foo' | 'nan' | 'X_5'"
            )
            + Rule.from_line("G -> 'X_0' 'bar' '3' 'baz'")
        )
        assert g.unknown_tokens(lib) == {"pi", "foo", "nan", "X_5", "bar", "baz"}


class TestValidateSpec:
    def test_validate_accepts_valid_tree(self):
        """A complete derivation from the start symbol is valid. (clause)"""
        g = _g_ef()
        assert g.validate(_ab_tree()) is True
        assert g.validate(_ab_tree(), require_start=True) is True

    def test_validate_accepts_rebuilt_equal_rule(self):
        """Rules equal in lhs, rhs, weight and name are accepted. (clause)"""
        rebuilt = [Rule.from_dict(r.to_dict()) for r in (_R_EADD, _R_EF, _R_FX, _R_FY)]
        left = ParseTreeNode("E", rebuilt[1], [ParseTreeNode("F", rebuilt[2], [_leaf("x")])])
        right = ParseTreeNode("F", rebuilt[3], [_leaf("y")])
        tree = ParseTree(ParseTreeNode("E", rebuilt[0], [left, _leaf("+"), right]))
        assert _g_ef().validate(tree) is True

    @pytest.mark.parametrize(
        "build",
        [
            lambda: ParseTreeNode(
                "E", _R_EADD, [ParseTreeNode("E", _R_EF, [ParseTreeNode("F", _R_FX, [_leaf("x")])]), _leaf("+")]
            ),
            lambda: ParseTreeNode(
                "E",
                _R_EADD,
                [
                    ParseTreeNode("E", _R_EF, [ParseTreeNode("F", _R_FX, [_leaf("x")])]),
                    _leaf("-"),
                    ParseTreeNode("F", _R_FY, [_leaf("y")]),
                ],
            ),
            lambda: ParseTreeNode(
                "E",
                _R_EADD,
                [ParseTreeNode("E", _R_EF, [_leaf("F")]), _leaf("+"), ParseTreeNode("F", _R_FY, [_leaf("y")])],
            ),
            lambda: ParseTreeNode("F", Rule("F", ["z"]), [_leaf("z")]),
            lambda: ParseTreeNode("F", Rule("F", ["x"], 0.5), [_leaf("x")]),
            lambda: ParseTreeNode("F", Rule("F", ["x"], name="F_x"), [_leaf("x")]),
            lambda: ParseTreeNode("E", _R_FX, [_leaf("x")]),
            # a root symbol the grammar lacks gives False, not an error (decided)
            lambda: ParseTreeNode("Z", Rule("Z", ["x"]), [_leaf("x")]),
            # the foreign rule sits below the root: the whole tree must be checked
            lambda: ParseTreeNode(
                "E",
                _R_EADD,
                [
                    ParseTreeNode("E", _R_EF, [ParseTreeNode("F", _R_FX, [_leaf("x")])]),
                    _leaf("+"),
                    ParseTreeNode("F", Rule("F", ["z"]), [_leaf("z")]),
                ],
            ),
        ],
        ids=[
            "wrong-child-count",
            "wrong-child-symbol",
            "unexpanded-nonterminal-leaf",
            "foreign-rhs",
            "foreign-weight",
            "foreign-name",
            "rule-lhs-not-node-symbol",
            "unknown-root",
            "nested-foreign-rule",
        ],
    )
    def test_validate_rejects_malformed_tree(self, build):
        """Mismatched children, open leaves or foreign rules give False. (clause)"""
        assert _g_ef().validate(ParseTree(build())) is False

    def test_validate_applies_constraints(self):
        """A tree the constraints forbid is invalid. (clause)"""
        r_add, r_x = Rule("E", ["E", "+", "E"]), Rule("E", ["x"])
        g = Grammar([r_add, r_x], start="E")
        tree = ParseTree(
            ParseTreeNode(
                "E", r_add, [ParseTreeNode("E", r_x, [_leaf("x")]), _leaf("+"), ParseTreeNode("E", r_x, [_leaf("x")])]
            )
        )
        assert g.validate(tree) is True
        g.add_constraint(MaxDepth(0))
        assert g.validate(tree) is False

    def test_validate_subtree_root(self):
        """Any non-terminal may be the root unless require_start. (clause)"""
        tree = ParseTree(ParseTreeNode("F", _R_FX, [_leaf("x")]))
        assert _g_ef().validate(tree) is True
        assert _g_ef().validate(tree, require_start=True) is False

    @pytest.mark.parametrize(
        "symbol",
        ["E", "x", "y"],
        ids=["nonterminal-leaf", "known-terminal", "unknown-terminal"],
    )
    def test_validate_rejects_rule_less_root(self, symbol):
        """A root without a rule applied is not a derivation. (clause)"""
        assert _g_ef().validate(ParseTree(_leaf(symbol))) is False

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_validate_accepts_sampled_derivations(self, seed):
        """Constrained sampled derivations validate. (implied)"""
        g = _g_ef()
        g.add_constraint(MaxDepth(3))
        np.random.seed(seed)
        d = g.start_derivation()
        d.generate()
        assert g.validate(d.to_parse_tree(), require_start=True) is True

    def test_validate_require_start_without_start_raises(self):
        """require_start with no start set raises ValueError. (clause)"""
        r = Rule("E", ["x"])
        with pytest.raises(ValueError, match="(?i)start"):
            Grammar([r]).validate(ParseTree(ParseTreeNode("E", r, [_leaf("x")])), require_start=True)


class TestGenerateSpec:
    def test_start_derivation_start_symbol(self):
        """None uses self.start; an explicit start overrides it. (clause)"""
        g = _g_ef()
        d = g.start_derivation()
        assert {r.lhs for r in d.options()} == {"E"}
        assert d.complete is False
        assert {r.lhs for r in g.start_derivation("F").options()} == {"F"}

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_generate_one_in_language(self, seed):
        """Samples are words of the grammar's language. (clause)"""
        np.random.seed(seed)
        g = Grammar(Rule.from_line("E -> E '+' 'x' [0.4] | 'x' [0.6]"), start="E")
        assert re.fullmatch(r"x( \+ x)*", " ".join(g.generate_one()))

    def test_generate_one_start_argument(self):
        """generate_one starts from self.start or the given symbol. (clause)"""
        g = Grammar(Rule.from_line("E -> F '+' F") + Rule.from_line("F -> 'y'"), start="E")
        assert g.generate_one() == ["y", "+", "y"]
        assert g.generate_one("F") == ["y"]

    @pytest.mark.parametrize(
        "w_a, w_b, expected",
        [(1.0, 1.0, 0.5), (0.2, 0.8, 0.2), (1.0, 3.0, 0.25)],
        ids=["cfg", "pcfg", "unnormalised"],
    )
    def test_generate_one_follows_weights(self, w_a, w_b, expected):
        """Rules are drawn by weight normalised per lhs. (clause)"""
        np.random.seed(0)
        g = Grammar([Rule("E", ["a"], w_a), Rule("E", ["b"], w_b)], start="E")
        samples = [g.generate_one() for _ in range(2000)]
        # tolerance 0.04 is about 4 binomial standard deviations at n = 2000
        assert samples.count(["a"]) / 2000 == pytest.approx(expected, abs=0.04)

    @pytest.mark.parametrize(
        "max_steps, expected",
        [(3, ["x"]), (2, None), (0, None), (-1, ["x"])],
        ids=["exactly-max", "one-short", "zero", "unlimited"],
    )
    def test_generate_one_max_steps(self, max_steps, expected):
        """An attempt may use at most max_steps rules; negative is unlimited. (clause)"""
        g = Grammar(Rule.from_line("E -> F") + Rule.from_line("F -> G") + Rule.from_line("G -> 'x'"), start="E")
        assert g.generate_one(max_steps=max_steps, max_retries=1) == expected

    def test_generate_one_dead_end_returns_none(self):
        """None when the constraints allow no rule. (clause)"""
        g = Grammar([Rule("E", ["E", "+", "E"])], start="E")
        g.add_constraint(MaxDepth(0))
        assert g.generate_one() is None

    def test_generate_one_retries(self):
        """Failed attempts are restarted until one succeeds. (clause)"""
        np.random.seed(0)
        g = Grammar(Rule.from_line("E -> E '+' 'x' [0.5] | 'x' [0.5]"), start="E")
        # each attempt fails with probability 1/2, so 40 attempts all fail with probability 2^-40
        assert [g.generate_one(max_steps=1, max_retries=40) for _ in range(20)] == [["x"]] * 20

    def test_generate_one_reproducible_with_np_seed(self):
        """Same NumPy seed, same samples; other seed, other samples. (implied)"""
        g = Grammar(Rule.from_line("E -> E '+' 'x' [0.5] | 'x' [0.5]"), start="E")
        np.random.seed(7)
        first = [g.generate_one() for _ in range(5)]
        np.random.seed(7)
        again = [g.generate_one() for _ in range(5)]
        np.random.seed(1)
        seed1 = [g.generate_one() for _ in range(5)]
        np.random.seed(2)
        seed2 = [g.generate_one() for _ in range(5)]
        assert first == again
        assert seed1 != seed2

    def test_generate_one_draws_from_rng(self):
        """With ``rng``, the samples depend only on it, and NumPy's global state is not used. (clause)"""
        g = Grammar([Rule("E", ["E", "+", "x"], weight=0.4), Rule("E", ["x"], weight=0.6)], start="E")

        def samples(seed):
            rng = np.random.default_rng(seed)
            return [g.generate_one(rng=rng) for _ in range(20)]

        np.random.seed(1)
        before = np.random.get_state()[1:3]
        first = samples(7)
        after = np.random.get_state()[1:3]
        assert np.array_equal(before[0], after[0]) and before[1] == after[1]
        np.random.seed(2)
        assert samples(7) == first
        assert samples(8) != first

    @pytest.mark.parametrize("method", ["start_derivation", "generate_one"], ids=["start_derivation", "generate_one"])
    @pytest.mark.parametrize(
        "grammar_start, start, match",
        [(None, None, "(?i)start"), ("E", "Z", "'Z'"), ("E", "x", "'x'"), ("S", None, "'S'")],
        ids=["no-start", "unknown-Z", "terminal-x", "init-start-unchecked"],
    )
    def test_start_symbol_errors(self, method, grammar_start, start, match):
        """A missing or non-non-terminal start raises ValueError. (clause)"""
        g = Grammar([_R_EADD, _R_EF, _R_FX], start=grammar_start)
        with pytest.raises(ValueError, match=match):
            getattr(g, method)(start)

    @pytest.mark.parametrize(
        "kwargs, attempts",
        [({}, 10), ({"max_retries": 3}, 3), ({"max_retries": 0}, 1), ({"max_retries": -3}, 1)],
        ids=["default", "three", "zero-acts-as-one", "negative-acts-as-one"],
    )
    def test_generate_one_attempt_count(self, kwargs, attempts):
        """max_retries failed attempts (default 10, below 1 acts as 1). (clause, detail)"""
        g = Grammar([Rule("E", ["x"])], start="E")
        counter = _CountAttempts()
        g.add_constraint(counter)
        assert g.generate_one(**kwargs) is None
        assert counter.calls == attempts

    def test_generate_one_retries_only_derivation_errors(self):
        """A constraint's DerivationError is retried; a RuntimeError propagates. (regression)"""
        # decided: only dead ends and the step limit (DerivationError) are failed attempts
        retried = _RaiseInAllows(DerivationError("dead end"))
        g = Grammar([Rule("E", ["x"])], start="E")
        g.add_constraint(retried)
        assert g.generate_one(max_retries=3) is None
        assert retried.calls == 3
        g = Grammar([Rule("E", ["x"])], start="E")
        g.add_constraint(_RaiseInAllows(RuntimeError("constraint bug")))
        with pytest.raises(RuntimeError, match="constraint bug"):
            g.generate_one()

    @pytest.mark.parametrize(
        "n_symbols, expected", [(999, ["x"] * 999), (1000, None)], ids=["1000-steps", "1001-steps"]
    )
    def test_generate_one_default_max_steps(self, n_symbols, expected):
        """By default an attempt may use 1000 rule applications. (boundary)"""
        # E -> N ... N (n_symbols times), N -> 'x': 1 + n_symbols rule applications, depth 2
        g = Grammar([Rule("E", ["N"] * n_symbols), Rule("N", ["x"])], start="E")
        assert g.generate_one(max_retries=1) == expected


class TestGrammarDictSpec:
    def test_grammar_dict_round_trip(self):
        """Rules, start and constraints survive a JSON round trip. (clause)"""
        g = Grammar(
            [Rule("E", ["E", "+", "x"], 0.4, "E_add"), Rule("E", ["x"], 0.6, "E_x")],
            start="E",
        )
        g.add_constraint(MaxDepth(0))
        g.add_constraint(MaxNodes(5))
        d = g.to_dict()
        assert set(d) == {"start", "rules", "constraints"}
        g2 = Grammar.from_dict(json.loads(json.dumps(d)))
        assert g2.to_dict() == d
        assert g2.rules_for("E") == g.rules_for("E")
        assert [r.rhs for r in g2.start_derivation().options()] == [["x"]]

    def test_grammar_dict_round_trip_custom_constraint(self):
        """A user constraint with from_dict survives the round trip. (clause)"""
        g = Grammar(Rule.from_line("E -> 'x' | 'y'"), start="E")
        g.add_constraint(RejectY())
        g2 = Grammar.from_dict(json.loads(json.dumps(g.to_dict())))
        assert [r.rhs for r in g2.start_derivation().options()] == [["x"]]

    def test_grammar_dict_round_trip_empty(self):
        """An empty grammar round-trips to an empty grammar. (boundary)"""
        d = Grammar().to_dict()
        g2 = Grammar.from_dict(d)
        assert (g2.nonterminals, g2.start, g2.to_dict()) == (set(), None, d)


def _library_prefix(node: ParseTreeNode, lib: SymbolLibrary) -> list[str]:
    """Prefix token list read off a parse tree: op/fn terminals first, then operands."""
    if node.rule_applied is None:
        return [node.symbol]
    ops = [
        c.symbol
        for c in node.children
        if c.rule_applied is None and c.symbol in lib.symbols and lib.symbols[c.symbol].type in ("op", "fn")
    ]
    operands = [c for c in node.children if c.symbol not in ("(", ")") and c.symbol not in ops]
    return ops + [t for c in operands for t in _library_prefix(c, lib)]


def _recursive_share(g: Grammar, lhs: str) -> float:
    """Share of lhs's weight on left-recursive rules (rhs starts with lhs)."""
    rules = g.rules_for(lhs)
    return sum(r.weight for r in rules if len(r.rhs) > 1 and r.rhs[0] == lhs) / sum(r.weight for r in rules)


def _lib_with_custom_op(const_symbol: str | None = "C") -> SymbolLibrary:
    """``+``, one variable and an operator ``%`` at the custom precedence 150."""
    lib = SymbolLibrary.from_symbol_list(["+"], num_variables=1, const_symbol=const_symbol)
    lib.add_symbol("%", "op", 150, "np.mod({}, {})")
    return lib


def _lib_with_token_T() -> SymbolLibrary:
    """Library with a variable named ``T``, the name of the term level."""
    lib = SymbolLibrary.from_symbol_list(["+"], num_variables=1)
    lib.add_symbol("T", "var", 1000, None)
    return lib


class TestFromSymbolLibrarySpec:
    @pytest.mark.parametrize("seed", [1, 5, 6, 9, 25, 83, 86, 127])
    def test_library_grammar_is_unambiguous(self, seed):
        """Emitted tokens parse back to the derived tree. (clause, regression)"""
        # regression: postfix operators needed brackets and ^ must not be right-recursive;
        # these seeds emit ^, ^2 and ^-1
        lib = SymbolLibrary.from_symbol_list(
            ["+", "-", "*", "/", "^", "sin", "sqrt", "^2", "^-1", "C", "pi"], num_variables=2
        )
        g = Grammar.from_symbol_library(lib)
        np.random.seed(seed)
        d = g.start_derivation()
        tokens = d.generate()
        expected = tokens_to_tree(tokens, lib).to_list(lib, notation="prefix")
        assert _library_prefix(d.to_parse_tree().root, lib) == expected

    @pytest.mark.parametrize(
        "make_lib, nonterminals, start",
        [
            (
                lambda: SymbolLibrary.from_symbol_list(["+", "*", "^", "sin"], 1),
                {"E", "F", "B", "T", "V", "K", "R"},
                "E",
            ),
            (lambda: SymbolLibrary.from_symbol_list(["*"], 1), {"F", "T", "V", "K", "R"}, "F"),
            (_lib_with_custom_op, {"E", "L_150", "T", "V", "K", "R"}, "E"),
            (lambda: SymbolLibrary.from_symbol_list(["+"], 0), {"E", "T", "K", "R"}, "E"),
            (lambda: SymbolLibrary.from_symbol_list(["+"], 1, const_symbol=None), {"E", "T", "V", "R"}, "E"),
            (lambda: SymbolLibrary.from_symbol_list(["sin"], 1), {"T", "V", "K", "R"}, "T"),
        ],
        ids=["full", "mul-only", "custom-150", "no-vars", "no-const", "functions-only"],
    )
    def test_library_grammar_levels(self, make_lib, nonterminals, start):
        """One level per used precedence, then T/V/K/R; lowest is start. (clause)"""
        g = Grammar.from_symbol_library(make_lib())
        assert (g.nonterminals, g.start) == (nonterminals, start)

    @pytest.mark.parametrize(
        "make_lib",
        [
            lambda: SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^", "sin", "^2"], num_variables=2),
            lambda: SymbolLibrary.from_symbol_list(["+", "sin", "pi"], 1),
            lambda: SymbolLibrary.from_symbol_list(["+", "sin", "pi"], 1, const_symbol=None),
            lambda: SymbolLibrary.from_symbol_list(["+", "^2"], 1),
            _lib_with_token_T,
        ],
        ids=["ops-fns", "pi-and-const", "pi-no-const", "postfix-only", "token-named-T"],
    )
    def test_library_grammar_uses_all_symbols(self, make_lib):
        """Every token is a terminal; no non-terminal is named like one. (clause)"""
        # a non-terminal name that clashes with a token is made unique (decided)
        lib = make_lib()
        g = Grammar.from_symbol_library(lib)
        terminals = {s for nt in g.nonterminals for r in g.rules_for(nt) for s in r.rhs} - g.nonterminals
        assert terminals - {"(", ")"} == set(lib.symbols)
        assert g.nonterminals.isdisjoint(lib.symbols)

    @pytest.mark.parametrize(
        "make_lib, expected",
        [
            (
                lambda: SymbolLibrary.from_symbol_list(["+", "-", "*", "^", "sin", "^2", "pi"], 1),
                {
                    "E_add_+": "E -> E + F",
                    "E_add_-": "E -> E - F",
                    "E_to_F": "E -> F",
                    "F_mul_*": "F -> F * B",
                    "F_to_B": "F -> B",
                    "B_pow_^": "B -> B ^ T",
                    "B_to_T": "B -> T",
                    "T_to_R": "T -> R",
                    "T_to_K": "T -> K",
                    "T_to_V": "T -> V",
                    "K_C": "K -> C",
                    "K_pi": "K -> pi",
                    "V_X_0": "V -> X_0",
                    "R_fn_sin": "R -> sin ( E )",
                    "R_postfix_^2": "R -> ( E ) ^2",
                    "R_paren": "R -> ( E )",
                },
            ),
            (
                lambda: SymbolLibrary.from_symbol_list(["+", "^2"], 0),
                {
                    "E_add_+": "E -> E + T",
                    "E_to_T": "E -> T",
                    "T_to_R": "T -> R",
                    "T_to_K": "T -> K",
                    "K_C": "K -> C",
                    "R_postfix_^2": "R -> ( E ) ^2",
                    "R_paren": "R -> ( E )",
                },
            ),
            (
                lambda: SymbolLibrary.from_symbol_list(["*", "sin", "pi"], 1, const_symbol=None),
                {
                    "F_mul_*": "F -> F * T",
                    "F_to_T": "F -> T",
                    "T_to_R": "T -> R",
                    "T_to_K": "T -> K",
                    "T_to_V": "T -> V",
                    "K_pi": "K -> pi",
                    "V_X_0": "V -> X_0",
                    "R_fn_sin": "R -> sin ( F )",
                    "R_paren": "R -> ( F )",
                },
            ),
            (
                lambda: _lib_with_custom_op(const_symbol=None),
                {
                    "E_add_+": "E -> E + L_150",
                    "E_to_L_150": "E -> L_150",
                    "L_150_op_%": "L_150 -> L_150 % T",
                    "L_150_to_T": "L_150 -> T",
                    "T_to_R": "T -> R",
                    "T_to_V": "T -> V",
                    "V_X_0": "V -> X_0",
                    "R_paren": "R -> ( E )",
                },
            ),
        ],
        ids=["full", "postfix-only-no-vars", "prefix-only-named-const", "custom-level-vars-only"],
    )
    def test_library_grammar_rule_names(self, make_lib, expected):
        """Rules are named by the documented scheme, one name per rule. (clause)"""
        g = Grammar.from_symbol_library(make_lib())
        rules = [r for nt in g.nonterminals for r in g.rules_for(nt)]
        assert {r.name: f"{r.lhs} -> {' '.join(r.rhs)}" for r in rules} == expected
        assert len(rules) == len(expected)
        assert all(r.weight > 0 for r in rules)

    def test_library_grammar_samples_finish(self):
        """Heuristic weights keep sampling finite, with or without variables. (implied)"""
        for n_vars, const in ((1, None), (0, "C")):
            np.random.seed(0)
            lib = SymbolLibrary.from_symbol_list(["+", "*", "sin"], num_variables=n_vars, const_symbol=const)
            g = Grammar.from_symbol_library(lib)
            assert all(g.generate_one(max_retries=1) is not None for _ in range(20))

    def test_library_grammar_recursion_weights(self):
        """Recursion shares: 30 % at E, 40 % at F and custom, 5 % at B. (clause)"""
        g = Grammar.from_symbol_library(SymbolLibrary.from_symbol_list(["+", "-", "*", "^"], 1))
        assert g.is_pcfg() is True
        assert _recursive_share(g, "E") == pytest.approx(0.30, abs=0.01)
        assert _recursive_share(g, "F") == pytest.approx(0.40, abs=0.01)
        assert _recursive_share(g, "B") == pytest.approx(0.05, abs=0.01)
        custom = Grammar.from_symbol_library(_lib_with_custom_op())
        assert _recursive_share(custom, "L_150") == pytest.approx(0.40, abs=0.01)

    @pytest.mark.parametrize("n_named", [1, 6])
    def test_library_grammar_named_constant_weights(self, n_named):
        """C is four times as likely as each named constant, however many there are. (clause)"""
        lib = SymbolLibrary.from_symbol_list(["+", "pi"], 1)
        for i in range(n_named - 1):
            lib.add_symbol(f"k_{i}", "lit", LEAF, "2.0")
        weights = {rule.rhs[0]: rule.weight for rule in Grammar.from_symbol_library(lib).rules_for("K")}
        assert len(weights) == n_named + 1
        c = weights.pop("C")
        assert all(weight == pytest.approx(c / 4) for weight in weights.values())

    def test_library_grammar_uses_active_library(self):
        """symbol_library=None uses the active library. (clause)"""
        lib = SymbolLibrary.from_symbol_list(["+", "sin"], num_variables=1)
        with lib:
            active = Grammar.from_symbol_library()
        assert active.to_dict() == Grammar.from_symbol_library(lib).to_dict()

    @pytest.mark.parametrize(
        "make_lib, error, match",
        [
            (lambda: SymbolLibrary.from_symbol_list(["+"], 0, const_symbol=None), ValueError, "(?i)variable|constant"),
            (lambda: None, RuntimeError, "(?i)active|default"),
        ],
        ids=["no-terminals", "no-active-library"],
    )
    def test_library_grammar_errors(self, make_lib, error, match):
        """No leaf symbols raises ValueError; no library RuntimeError. (clause)"""
        with pytest.raises(error, match=match):
            Grammar.from_symbol_library(make_lib())


class TestGrammarStringSpec:
    def test_from_grammar_string_parses_rules(self):
        """Comments, blank lines and quotes go; rules and weights stay. (clause)"""
        text = "# start: E\n# a note\n\nE -> E '+' F [0.4] | F [0.6]\nF -> 'x'\n"
        g = Grammar.from_grammar_string(text)
        assert g.rules_for("E") + g.rules_for("F") == [
            Rule("E", ["E", "+", "F"], 0.4),
            Rule("E", ["F"], 0.6),
            Rule("F", ["x"], 1.0),
        ]
        assert (g.start, g.is_pcfg()) == ("E", True)

    def test_from_grammar_string_nonterminals_from_lines(self):
        """A symbol is a non-terminal iff it has its own line. (clause)"""
        g = Grammar.from_grammar_string("E -> F | 'G'\nG -> x", start="E")
        assert g.nonterminals == {"E", "G"}

    @pytest.mark.parametrize(
        "text, start, expected",
        [
            ("# start: E\nE -> F\nF -> 'x'", None, "E"),
            ("# start: E\nE -> F\nF -> 'x'", "F", "F"),
            ("E -> F\nF -> 'x'", "F", "F"),
            ("# start: E\n# start: F\nE -> F\nF -> 'x'", None, "E"),
        ],
        ids=["header", "argument-overrides-header", "argument-only", "first-header-wins"],
    )
    def test_from_grammar_string_start(self, text, start, expected):
        """Start comes from start=, else the first # start: line. (clause)"""
        assert Grammar.from_grammar_string(text, start=start).start == expected

    @pytest.mark.parametrize(
        "text, match",
        [
            ("E 'x'", "->"),
            ("E -> 'x' [a]", "'a'"),
            ("", "(?i)rule"),
            ("# start: E\n# a note", "(?i)rule"),
            ("E -> 'x'", "(?i)start"),
        ],
        ids=["no-arrow", "bad-weight", "empty-text", "comments-only", "no-start"],
    )
    def test_from_grammar_string_invalid_raises(self, text, match):
        """Bad lines, no rules or no start raise ValueError. (clause)"""
        with pytest.raises(ValueError, match=match):
            Grammar.from_grammar_string(text)

    def test_from_grammar_string_start_header_spacing(self):
        """'#start: E' is a start line too (decided). (detail)"""
        assert Grammar.from_grammar_string("#start: E\nE -> 'x'").start == "E"

    def test_from_grammar_string_merges_repeated_lhs(self):
        """Lines with the same lhs are merged in order (decided). (detail)"""
        g = Grammar.from_grammar_string("E -> 'x'\nF -> 'z'\nE -> 'y'", start="E")
        assert [r.rhs for r in g.rules_for("E")] == [["x"], ["y"]]

    @pytest.mark.parametrize(
        "make_grammar, expected",
        [
            (lambda: Grammar(), ""),
            (lambda: Grammar(start="E"), "# start: E"),
            (lambda: Grammar([_R_EADD, _R_EF, _R_FX]), "E -> E '+' F | F\nF -> 'x'"),
            (
                lambda: Grammar(
                    [
                        Rule("E", ["E", "+", "F"], 1.0, "a"),
                        Rule("E", ["E", "-", "F"], 1.0, "b"),
                        Rule("E", ["F"], 2.0, "c"),
                        Rule("F", ["x"]),
                    ],
                    start="E",
                ),
                # probabilities 1/4, 1/4, 2/4 for E; 1/1 for F
                "# start: E\nE -> E '+' F [0.25] | E '-' F [0.25] | F [0.5]\nF -> 'x' [1.0]",
            ),
        ],
        ids=["empty", "empty-with-start", "cfg-no-start", "pcfg-named"],
    )
    def test_to_grammar_string_text(self, make_grammar, expected):
        """Quoted terminals, start line, probabilities only for a PCFG. (clause)"""
        assert make_grammar().to_grammar_string() == expected

    @pytest.mark.parametrize(
        "weights, normalised",
        [((1.0, 1.0), [1.0, 1.0]), ((1.0, 3.0), [0.25, 0.75])],
        ids=["cfg", "pcfg"],
    )
    def test_grammar_string_round_trip(self, weights, normalised):
        """Text round trip keeps rules up to normalisation, drops constraints. (implied)"""
        g = Grammar([Rule("E", ["E", "+", "F"], weights[0]), Rule("E", ["F"], weights[1]), _R_FX], start="E")
        text = g.to_grammar_string()
        h = Grammar.from_grammar_string(text)
        assert h.start == "E"
        assert [r.rhs for r in h.rules_for("E")] == [["E", "+", "F"], ["F"]]
        assert [r.weight for r in h.rules_for("E")] == pytest.approx(normalised)
        assert h.to_grammar_string() == text
        g.add_constraint(MaxDepth(1))
        assert g.to_grammar_string() == text

    def test_to_grammar_string_all_zero_weights_raises(self):
        """All-zero weights of one lhs raise ValueError naming it (decided). (detail)"""
        g = Grammar([Rule("E", ["F"]), Rule("F", ["x"], 0.0), Rule("F", ["y"], 0.0)], start="E")
        with pytest.raises(ValueError, match="'?F'?"):
            g.to_grammar_string()

    def test_to_grammar_string_quote_in_terminal_raises(self):
        """A terminal containing a single quote raises ValueError (decided). (detail)"""
        with pytest.raises(ValueError, match="it's a"):
            Grammar([Rule("E", ["it's a"])], start="E").to_grammar_string()


# ---------------------------------------------------------------------------
# Expression constraints
# ---------------------------------------------------------------------------

_LIB = SymbolLibrary.from_symbol_list(["+", "*", "/", "sin", "^2", "C"], num_variables=2)

_BRACKETS = """
E -> '(' E '+' E ')' | '(' E '+' 'sin' '(' E ')' ')' | 'sin' '(' E ')' | '(' E ')' '^2' | '(' E '/' 'X_1' ')' | '(' '(' F '+' F ')' '/' 'X_1' ')' | F
F -> 'X_0' | 'X_1' | 'C' '*' 'X_0'
"""


class _NoDoubleX(ExpressionConstraint):
    """A custom constraint without partial_check: no X_0 + X_0."""

    def pre_check(self, expr):
        assert len(expr.symbol_library) == len(_LIB)
        return CheckResult(passed="X_0+X_0" not in str(expr))

    @classmethod
    def from_dict(cls, d):
        return cls()


class _OnlyPartialCheck(ExpressionConstraint):
    def partial_check(self, partial):
        return CheckResult(passed=partial.count("X_1") == 0)


def _units(target):
    return ConsistentUnits({"X_0": u.m, "X_1": u.s}, target)


def _set_up(constraint, library=_LIB):
    constraint.setup(library)
    return constraint


def _grammar(rules, *constraints):
    g = Grammar.from_grammar_string(rules, start="E") if isinstance(rules, str) else rules
    for c in constraints:
        g.add_constraint(c)
    return g


def _language(g, start="E"):
    """The tokens of every complete derivation, sorted, and the number of dead ends."""
    d, found, dead_ends = g.start_derivation(start), [], 0

    def walk():
        nonlocal dead_ends
        if d.complete:
            found.append(" ".join(d.to_token_list()))
            return
        options = d.options()
        dead_ends += not options
        for rule in options:
            d.apply(rule)
            walk()
            d.undo()

    walk()
    return sorted(found), dead_ends


class TestExpressionConstraintLanguage:
    @pytest.mark.parametrize(
        "constraint",
        [
            NoNesting("sin"),
            NoNesting(["sin", "^2"]),
            MaxSymbolCount("X_0", 1),
            MaxTreeDepth(2),
            RequiredVariables(),
            _units(u.m),
            _units(u.m / u.s),
            _units(u.Unit()),
            _NoDoubleX(),
        ],
        ids=[
            "nesting",
            "nesting-group",
            "count",
            "depth",
            "required",
            "units-m",
            "units-m/s",
            "units-none",
            "only-pre-check",
        ],
    )
    @pytest.mark.parametrize("layered", [False, True], ids=["brackets", "from-library"])
    def test_generates_exactly_the_valid_expressions(self, layered, constraint):
        """The same expressions remain as when the finished ones are filtered. (clause)"""
        _set_up(constraint)

        def make():
            library = SymbolLibrary.from_symbol_list(["+", "/", "sin", "^2"], num_variables=2)
            g = Grammar.from_symbol_library(library) if layered else _BRACKETS
            return _grammar(g, MaxNodes(12 if layered else 7))

        everything, _ = _language(make())
        valid = [text for text in everything if constraint.pre_check(Expression(text.split(), _LIB)).passed]
        assert 0 < len(valid) < len(everything)
        assert _language(_grammar(make(), constraint))[0] == valid

    def test_grammar_without_brackets_generates_nothing_invalid(self):
        """X_1 * X_0 + X_0 can be derived as s * (m + m) but means (s * m) + m. (boundary)"""
        rules = "E -> E '+' E | E '*' E | 'X_0' | 'X_1'"
        constraint = _set_up(_units(u.m * u.s))
        found, _ = _language(_grammar(rules, MaxNodes(5), constraint))
        assert "X_0 * X_1" in found
        assert "X_1 * X_0 + X_0" not in found
        assert all(constraint.pre_check(text.split()).passed for text in found)


class TestExpressionConstraintOptions:
    @pytest.mark.parametrize(
        "constraint, steps, expected",
        [
            (NoNesting("sin"), ["sin ( E ) + F"], ["X_0", "( E )"]),
            (NoNesting("sin"), ["sin ( E ) + F", "X_0"], ["sin ( X_0 )", "X_1"]),
            (NoNesting("sin"), ["sin ( E ) + F", "( E )"], ["X_0", "( E )"]),
            (MaxTreeDepth(3), [], ["sin ( E ) + F", "X_0", "( E )"]),
            (MaxTreeDepth(2), [], ["X_0", "( E )"]),
        ],
        ids=["inside", "beside", "brackets-change-nothing", "depth-fits", "depth-too-small"],
    )
    def test_rules_with_several_symbols(self, constraint, steps, expected):
        """A rule counts as the piece of the expression tree it stands for. (clause)"""
        g = Grammar(
            [
                Rule("E", ["sin", "(", "E", ")", "+", "F"]),
                Rule("E", ["X_0"]),
                Rule("E", ["(", "E", ")"]),
                Rule("F", ["sin", "(", "X_0", ")"]),
                Rule("F", ["X_1"]),
            ]
        )
        d = _grammar(g, _set_up(constraint)).start_derivation("E")
        for step in steps:
            d.apply(next(rule for rule in d.options() if rule.rhs == step.split()))
        assert [" ".join(rule.rhs) for rule in d.options()] == expected

    def test_labelled_constants_and_numbers_as_terminals(self):
        """Both are symbols of an expression, and one label is one constant. (clause)"""
        g = _grammar("E -> E '+' E | 'C_0' | 'C_1' | '2'", _set_up(MaxConstants(1)))
        d = g.start_derivation()
        d.apply(g.rules_for("E")[0])
        d.apply(g.rules_for("E")[1])
        assert [" ".join(rule.rhs) for rule in d.options()] == ["E + E", "C_0", "2"]

    def test_setting_up_a_constraint_again_does_not_change_the_grammar(self):
        """The same constraint can serve grammars with different symbol libraries. (regression)"""
        constraint = _set_up(NoNesting("sin"))
        g = _grammar("E -> 'X_0' | 'X_1'", constraint)
        constraint.setup(SymbolLibrary.default_symbols(1))
        assert _language(g) == (["X_0", "X_1"], 0)

    def test_too_deep_expression_is_a_dead_end(self):
        """An expression nested too deeply to check is rejected, not a RecursionError. (regression)"""

        class TooDeep(ExpressionConstraint):
            def pre_check(self, expr):
                return self.pre_check(expr)

        assert _grammar("E -> 'X_0'", _set_up(TooDeep())).generate_one(max_retries=1) is None

    def test_validate_checks_expression_constraints(self):
        """A tree whose expression breaks one is invalid. (clause)"""
        g = _grammar(_BRACKETS)
        d = g.start_derivation()
        for rhs in ("sin ( E )", "sin ( E )", "F", "X_0"):
            d.apply(next(rule for rule in d.options() if rule.rhs == rhs.split()))
        tree = d.to_parse_tree()
        assert g.validate(tree)
        g.add_constraint(_set_up(NoNesting("sin")))
        assert not g.validate(tree)

    def test_units_guide_a_grammar_from_a_library(self):
        """Compound units are found, and an unreachable unit gives None. (clause)"""
        np.random.seed(0)
        for target, found in ((u.m / u.s, True), (u.kg, False)):
            g = _grammar(Grammar.from_symbol_library(_LIB), _set_up(_units(target)))
            tokens = g.generate_one(max_steps=100, max_retries=300 if found else 5)
            assert (tokens is not None) == found


class TestExpressionConstraintErrors:
    @pytest.mark.parametrize(
        "constraint, match",
        [
            (NoNesting("sin"), "NoNesting.*setup"),
            (_set_up(OutputBounds(np.zeros((1, 2)), upper=1.0)), "OutputBounds.*pre_check"),
            (_set_up(_OnlyPartialCheck()), "_OnlyPartialCheck.*pre_check"),
            (_set_up(NoNesting("sin"), SymbolLibrary.default_symbols(3)), "NoNesting.*library"),
        ],
        ids=["not-set-up", "only-post-check", "only-partial-check", "other-library"],
    )
    def test_add_constraint_invalid_raises(self, constraint, match):
        """An expression constraint the grammar cannot use raises ValueError. (clause)"""
        g = _grammar(_BRACKETS, _set_up(MaxTreeDepth(3)))
        with pytest.raises(ValueError, match=match):
            g.add_constraint(constraint)

    @pytest.mark.parametrize(
        "rhs",
        ["+ E", "E E", "E +", "sin", "E + ( E", "unknown", "?"],
        ids=["tail", "two-operands", "open-operand", "function-alone", "open-bracket", "unknown-token", "hole"],
    )
    def test_rule_that_is_no_piece_of_an_expression_raises(self, rhs):
        """A derivation or validate names the rule; without expression constraints they work. (clause)"""
        g = Grammar([Rule("E", ["X_0"]), Rule("Tail", rhs.split())], start="E")
        g.start_derivation()
        g.add_constraint(_set_up(MaxTreeDepth(3)))
        with pytest.raises(
            ValueError, match="Tail -> " + rhs.replace("+", r"\+").replace("(", r"\(").replace("?", r"\?")
        ):
            g.start_derivation()
        with pytest.raises(ValueError, match="Tail"):
            g.validate(ParseTree(ParseTreeNode("E", Rule("E", ["X_0"]), [_leaf("X_0")])))

    def test_rules_can_be_added_after_a_derivation(self):
        """A symbol that becomes a non-terminal is one from then on. (boundary)"""
        g = _grammar(Grammar([Rule("E", ["C", "+", "X_0"])]), _set_up(MaxTreeDepth(2)))
        assert g.generate_one("E") == ["C", "+", "X_0"]
        g.add_rule(Rule("C", ["sin", "(", "X_1", ")"]))
        d = g.start_derivation("E")
        d.apply(d.options()[0])
        assert d.options() == []


class TestExpressionConstraintSerialization:
    def test_expression_constraints_round_trip(self):
        """Both kinds of constraints come back, expression constraints set up. (clause)"""
        g = _grammar(_BRACKETS, MaxNodes(5), *map(_set_up, (NoNesting("sin"), _units(u.m), _NoDoubleX())))
        d = json.loads(json.dumps(g.to_dict()))
        rebuilt = Grammar.from_dict(d)
        assert rebuilt.to_dict() == d
        assert _language(rebuilt) == _language(g)
        assert "( X_0 + X_0 )" not in _language(rebuilt)[0]

    @pytest.mark.parametrize(
        "name, error, match",
        [
            ("NoNested", ValueError, "NoNested.*NoNesting"),
            ("MaxOccurrences", ValueError, "MaxOccurrences.*MaxSymbolCount"),
            ("DimensionalConsistency", ValueError, "DimensionalConsistency.*ConsistentUnits"),
            ("NoSuch", ImportError, "NoSuch"),
        ],
    )
    def test_constraint_that_cannot_be_loaded_raises(self, name, error, match):
        """An unknown constraint raises; a removed one of version 2.0 says what to use instead. (clause)"""
        saved = {**Grammar([Rule("E", ["x"])]).to_dict()}
        saved["constraints"] = [{"constraint_class": f"{GrammarConstraint.__module__}.{name}"}]
        with pytest.raises(error, match=match):
            Grammar.from_dict(saved)
