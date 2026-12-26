"""
Tests for SRToolkit/utils/grammar/constraints.py.

Covers: ExpansionContext / AncestorInfo (what a constraint sees), the GrammarConstraint base class
(defaults, scope, serialization), and the exact languages of MaxDepth and MaxNodes. Expression
constraints in grammars are tested in test_grammar.py.
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter

import numpy as np
import pytest

from SRToolkit.utils.grammar import (
    AncestorInfo,
    ExpansionContext,
    Grammar,
    GrammarConstraint,
    MaxDepth,
    MaxNodes,
    ParseTree,
    ParseTreeNode,
    Rule,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generated(grammar: Grammar, seed: int, attempts: int, **generate_kwargs) -> list[list[str]]:
    np.random.seed(seed)
    results = [grammar.generate_one(**generate_kwargs) for _ in range(attempts)]
    return [r for r in results if r is not None]


# Grammar A: E -> E + E | x
_A_PLUS = Rule("E", ["E", "+", "E"])
_A_X = Rule("E", ["x"])


def _grammar_a(*constraints: GrammarConstraint) -> Grammar:
    g = Grammar([_A_PLUS, _A_X])
    for c in constraints:
        g.add_constraint(c)
    return g


def _language(grammar: Grammar, start: str = "E") -> list[str]:
    """Every complete derivation's tokens (space-joined), sorted; dead ends dropped."""
    out: list[str] = []

    def walk(prefix: list[Rule]) -> None:
        d = grammar.start_derivation(start)
        for r in prefix:
            d.apply(r)
        if d.complete:
            out.append(" ".join(d.to_token_list()))
            return
        for r in d.options():
            walk(prefix + [r])

    walk([])
    return sorted(out)


def _options_after(grammar: Grammar, steps: list[Rule], start: str = "E") -> list[list[str]]:
    """rhs of the options at the next open slot after applying ``steps``."""
    d = grammar.start_derivation(start)
    for r in steps:
        d.apply(r)
    return [r.rhs for r in d.options()]


class _Recorder(GrammarConstraint):
    """Allows everything; records each slot (and global state) passed to ``allows``."""

    def __init__(self) -> None:
        self.seen: list[tuple[ExpansionContext, object]] = []

    def allows(self, slot, rule, global_):
        self.seen.append((slot, global_))
        return True


class _ProbeState(_Recorder):
    """Recorder with non-default initial states; inherits the default ``update``."""

    def initial_local(self, start):
        return "L"

    def initial_global(self):
        return "G"


class _ForbidY(GrammarConstraint):
    """Rejects every rule whose rhs contains ``y``; saved by the base ``to_dict``."""

    def allows(self, slot, rule, global_):
        return "y" not in rule.rhs

    @classmethod
    def from_dict(cls, d):
        return cls()


class _NoFromDict(GrammarConstraint):
    """A subclass that does not override ``from_dict``."""


# Scope grammar: E -> F | y; F -> y (named f_y) | z
_S_E_F = Rule("E", ["F"])
_S_E_Y = Rule("E", ["y"])
_S_F_Y = Rule("F", ["y"], name="f_y")
_S_F_Z = Rule("F", ["z"])


def _scope_grammar(c: GrammarConstraint) -> Grammar:
    g = Grammar([_S_E_F, _S_E_Y, _S_F_Y, _S_F_Z])
    g.add_constraint(c)
    return g


def _with_scope(c: GrammarConstraint, attr: str, value: frozenset[str]) -> GrammarConstraint:
    setattr(c, attr, value)
    return c


class TestExpansionContext:
    _E_EF = Rule("E", ["E", "+", "F"])
    _E_X = Rule("E", ["x"])
    _F_Y = Rule("F", ["y"])

    @pytest.mark.parametrize(
        "steps, expected",
        [
            (
                [_E_EF, _E_X],
                {
                    "nonterminal": "F",
                    "steps": 2,
                    "parent_rule": _E_EF,
                    "child_index": 1,
                    "ancestors": (AncestorInfo("E", _E_EF, 1),),
                    "siblings": [["x"]],
                    "frontier_size": 1,
                    "local": None,
                    "global": None,
                },
            ),
            (
                [_E_EF, _E_EF],
                {
                    "nonterminal": "E",
                    "steps": 2,
                    "parent_rule": _E_EF,
                    "child_index": 0,
                    "ancestors": (AncestorInfo("E", _E_EF, 0), AncestorInfo("E", _E_EF, 0)),
                    "siblings": [],
                    "frontier_size": 3,
                    "local": None,
                    "global": None,
                },
            ),
        ],
        ids=["second-child", "nested-first-child"],
    )
    def test_context_describes_the_slot(self, steps, expected):
        """allows sees the slot's fields as documented. (clause)"""
        rec = _Recorder()
        g = Grammar([self._E_EF, self._E_X, self._F_Y])
        g.add_constraint(rec)
        _options_after(g, steps)
        slot, global_ = rec.seen[-1]
        observed = {
            "nonterminal": slot.nonterminal,
            "steps": slot.steps,
            "parent_rule": slot.parent_rule,
            "child_index": slot.child_index,
            "ancestors": slot.ancestors,
            "siblings": [ParseTree(s).to_token_list() for s in slot.siblings],
            "frontier_size": slot.frontier_size,
            "local": slot.local,
            "global": global_,
        }
        assert observed == expected
        assert slot.nonterminals == frozenset({"E", "F"})
        assert (slot.partial_tree.symbol, slot.partial_tree.rule_applied) == ("E", self._E_EF)

    @pytest.mark.parametrize(
        "obj, field",
        [
            (AncestorInfo("E", _A_PLUS, 0), "child_index"),
            (ExpansionContext("E", None, 0, None, None, (), ParseTreeNode("E", None), frozenset({"E"})), "steps"),
        ],
        ids=["ancestor-info", "expansion-context"],
    )
    def test_context_is_read_only(self, obj, field):
        """Setting a field of a context raises FrozenInstanceError. (clause)"""
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(obj, field, 5)


# E -> E + F | F;  F -> sin ( E ) * F | x | y
_F_SIN = Rule("F", ["sin", "(", "E", ")", "*", "F"])
_FX, _FY = Rule("F", ["x"]), Rule("F", ["y"])
_GRAMMAR_F = [Rule("E", ["E", "+", "F"]), Rule("E", ["F"]), _F_SIN, _FX, _FY]


def _text(rule, values):
    """The expression below a node, with ``?`` for open slots."""
    assert len(values) == sum(s in ("E", "F") for s in rule.rhs)
    values = iter(values)
    return " ".join(next(values) if s in ("E", "F") else s for s in rule.rhs)


def _applications(rule, values):
    return 1 + sum(values)


class _CompareWithTree(GrammarConstraint):
    """Compares what the slot reports with a plain walk over the tree."""

    def allows(self, slot, rule, global_):
        applied: list[Rule] = []

        def walk(node, opened):
            """Return the text below a node; the first open node gets the candidate rule."""
            if node.symbol not in slot.nonterminals:
                return node.symbol
            if node.rule_applied is not None:
                applied.append(node.rule_applied)
                return " ".join(walk(child, opened) for child in node.children)
            opened.append(node)
            return _text(rule, "?" * holes) if len(opened) == 1 else "?"

        holes = sum(s in slot.nonterminals for s in rule.rhs)
        opened: list[ParseTreeNode] = []
        text = walk(slot.partial_tree, opened)
        assert slot.aggregate(rule, _text, "?") == text
        assert slot.aggregate(rule, _applications, 0) == slot.steps + 1 == len(applied) + 1
        assert slot.frontier_size == len(opened)
        before = Counter(text.split()) - Counter(rule.rhs)
        assert slot.count("sin") == before["sin"]
        assert slot.count(["+", "sin", "sin", "E"]) == before["+"] + before["sin"]
        assert slot.rule_count(rule) == applied.count(rule)
        above = [a.rule for a in slot.ancestors]
        assert slot.depth == len(above)
        assert slot.inside("sin") == slot.inside(["sin", "cos"]) == (_F_SIN in above)
        return True


class TestAggregateAndCounts:
    def test_reports_what_the_tree_holds(self):
        """Counts, sizes and aggregate agree with a walk over the tree, at every step. (clause)"""
        g = Grammar(_GRAMMAR_F, start="E")
        g.add_constraint(_CompareWithTree())
        g.add_constraint(MaxNodes(25))
        assert len(_generated(g, 0, 60)) == 60

    def test_finished_parts_are_not_computed_again(self):
        """A finished operand is combined once, however many rules are tried after it. (clause)"""
        calls: list[Rule] = []

        def combine(rule, values):
            calls.append(rule)
            return 0

        class Aggregates(GrammarConstraint):
            def allows(self, slot, rule, global_):
                slot.aggregate(rule, combine, 0)
                return True

        g = _grammar_a(Aggregates())
        d = g.start_derivation("E")
        for rule in (_A_PLUS, _A_PLUS, _A_X, _A_X):
            d.apply(rule)
        d.options()  # computes the finished x + x: 3 calls, and per rule the rule itself and the root: 4
        assert len(calls) == 7
        d.options()
        assert len(calls) == 11

    def test_rule_count_compares_whole_rules(self):
        """Equal rules count together; another lhs, weight or name is another rule. (boundary)"""
        rules = [
            Rule("E", ["F"]),
            Rule("F", ["x"]),
            Rule("E", ["x"]),
            Rule("F", ["x"], 2.0),
            Rule("F", ["x"], name="n"),
        ]
        recorder = _Recorder()
        g = Grammar([*rules, Rule("F", ["F", "F"])], start="E")
        g.add_constraint(recorder)
        d = g.start_derivation()
        for rule in (rules[0], g.rules_for("F")[-1], rules[1]):
            d.apply(rule)
        d.options()
        slot = recorder.seen[-1][0]
        assert [slot.rule_count(rule) for rule in [*rules, Rule("F", ["x"])]] == [1, 1, 0, 0, 0, 1]


class TestGrammarConstraint:
    def test_default_constraint_filters_nothing(self):
        """The base constraint allows every rule. (clause)"""
        assert _options_after(_grammar_a(GrammarConstraint()), []) == [["E", "+", "E"], ["x"]]

    def test_default_update_passes_local_and_keeps_global(self):
        """Default update gives each child the slot's local, keeps global. (clause)"""
        probe = _ProbeState()
        g = _grammar_a(probe)
        _options_after(g, [_A_PLUS])
        first, first_global = probe.seen[-1]
        _options_after(g, [_A_PLUS, _A_X])
        second, second_global = probe.seen[-1]
        assert [(first.child_index, first.local, first_global), (second.child_index, second.local, second_global)] == [
            (0, "L", "G"),
            (1, "L", "G"),
        ]

    @pytest.mark.parametrize(
        "attr, value",
        [("nonterminals", frozenset({"F"})), ("rule_names", frozenset({"f_y"}))],
        ids=["nonterminals", "rule_names"],
    )
    def test_scope_limits_where_allows_is_consulted(self, attr, value):
        """allows is consulted only within nonterminals / rule_names. (clause)"""
        g = _scope_grammar(_with_scope(_ForbidY(), attr, value))
        assert (_options_after(g, []), _options_after(g, [_S_E_F])) == ([["F"], ["y"]], [["z"]])

    @pytest.mark.parametrize(
        "constraint",
        [
            MaxDepth(3),
            MaxNodes(7),
        ],
        ids=["max-depth", "max-nodes"],
    )
    def test_builtin_round_trips(self, constraint):
        """Base from_dict rebuilds each built-in from JSON. (clause)"""
        rebuilt = GrammarConstraint.from_dict(json.loads(json.dumps(constraint.to_dict())))
        assert type(rebuilt) is type(constraint)
        assert rebuilt.to_dict() == constraint.to_dict()

    def test_user_defined_constraint_round_trips(self):
        """A user class loads via base from_dict without registration. (clause)"""
        d = _ForbidY().to_dict()
        rebuilt = GrammarConstraint.from_dict(json.loads(json.dumps(d)))
        g = _scope_grammar(rebuilt)
        assert set(d) == {"constraint_class"}
        assert type(rebuilt) is _ForbidY
        assert (_options_after(g, []), _options_after(g, [_S_E_F])) == ([["F"]], [["z"]])

    @pytest.mark.parametrize(
        "load, d, error, match",
        [
            (GrammarConstraint.from_dict, {}, KeyError, "constraint_class"),
            (GrammarConstraint.from_dict, {"constraint_class": "no_such_module.X"}, ImportError, "no_such_module"),
            (
                GrammarConstraint.from_dict,
                {"constraint_class": "SRToolkit.evaluation.ranking.RMSERanking"},
                TypeError,
                "RMSERanking",
            ),
            (
                GrammarConstraint.from_dict,
                {"constraint_class": "SRToolkit.utils.grammar.constraints.GrammarConstraint"},
                TypeError,
                "GrammarConstraint",
            ),
            (_NoFromDict.from_dict, {"constraint_class": "x"}, NotImplementedError, "_NoFromDict"),
        ],
        ids=["no-class-key", "unimportable", "wrong-kind", "base-class", "no-override"],
    )
    def test_from_dict_invalid_raises(self, load, d, error, match):
        """from_dict raises its documented errors. (clause)"""
        with pytest.raises(error, match=match):
            load(d)

    def test_update_runs_outside_scope(self):
        """update counts rules applied outside the scope. (detail)"""
        c = _with_scope(MaxNodes(2), "nonterminals", frozenset({"F"}))
        g = Grammar([Rule("E", ["F", "F"]), Rule("F", ["x"])])
        g.add_constraint(c)
        # E -> F F is out of scope but counted: at the first F, 1 + 1 + 1 open slot = 3 > 2.
        assert _options_after(g, [Rule("E", ["F", "F"])]) == []

    @pytest.mark.parametrize(
        "attr, value",
        [("nonterminals", frozenset({"E"})), ("rule_names", frozenset({"r"}))],
        ids=["nonterminals", "rule_names"],
    )
    def test_scope_survives_round_trip(self, attr, value):
        """An instance's scope is saved by to_dict and restored. (implied)"""
        c = _with_scope(MaxDepth(3), attr, value)
        rebuilt = GrammarConstraint.from_dict(json.loads(json.dumps(c.to_dict())))
        assert getattr(rebuilt, attr) == value


class TestDeadEnds:
    @pytest.mark.parametrize(
        "constraint, expected",
        [(MaxDepth(1), None), (MaxDepth(2), ["x"]), (MaxNodes(2), None), (MaxNodes(3), ["x"])],
        ids=["depth-1", "depth-2", "nodes-2", "nodes-3"],
    )
    def test_layered_grammar_dead_end(self, constraint, expected):
        """A chain E -> F -> G -> x needs 3 applications; less dead-ends. (clause)"""
        g = Grammar([Rule("E", ["F"]), Rule("F", ["G"]), Rule("G", ["x"])])
        g.add_constraint(constraint)
        assert g.generate_one(start="E", max_retries=3) == expected


class TestBuiltinLanguages:
    @pytest.mark.parametrize(
        "limit, expected",
        [
            (0, ["x"]),
            (1, ["x", "x + x"]),
            (2, ["x", "x + x", "x + x + x", "x + x + x", "x + x + x + x"]),
        ],
        ids=["0", "1", "2"],
    )
    def test_max_depth_language(self, limit, expected):
        """MaxDepth(k) gives the trees of height <= k: a_k = 1 + a_(k-1)^2. (clause)"""
        assert _language(_grammar_a(MaxDepth(limit))) == expected

    @pytest.mark.parametrize(
        "limit, expected",
        [
            (0, []),
            (1, ["x"]),
            (4, ["x", "x + x"]),
            (5, ["x", "x + x", "x + x + x", "x + x + x"]),
        ],
        ids=["0", "1", "4", "5"],
    )
    def test_max_nodes_language(self, limit, expected):
        """MaxNodes(n): trees with m '+' use 2m + 1 applications, <= n. (clause)"""
        assert _language(_grammar_a(MaxNodes(limit))) == expected

    def test_max_nodes_counts_open_slots(self):
        """MaxNodes(4) after E -> E + E: E + E would need 5, x needs 3. (clause)"""
        assert _options_after(_grammar_a(MaxNodes(4)), [_A_PLUS]) == [["x"]]

    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: MaxDepth(-1), "limit"),
            (lambda: MaxDepth(1.5), "limit"),
            (lambda: MaxDepth("3"), "limit"),
            (lambda: MaxNodes(-1), "limit"),
        ],
        ids=[
            "depth-negative",
            "depth-float",
            "depth-str",
            "nodes-negative",
        ],
    )
    def test_invalid_argument_raises(self, make, match):
        """An invalid limit raises ValueError. (implied)"""
        with pytest.raises(ValueError, match=match):
            make()
