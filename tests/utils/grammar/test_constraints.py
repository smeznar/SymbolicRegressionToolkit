"""
Tests for SRToolkit/utils/grammar/constraints.py.

Covers: ExpansionContext / AncestorInfo (what a constraint sees), the GrammarConstraint base class
(defaults, scope, serialization), the exact languages of MaxDepth, MaxNodes, MaxOccurrences and
NoNested, and DimensionalConsistency (allowed rules per slot, generated expressions checked with
ConsistentUnits, errors, serialization).
"""

from __future__ import annotations

import dataclasses
import json
from types import MappingProxyType

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from SRToolkit.utils import units as u
from SRToolkit.utils.expression_constraints import ConsistentUnits
from SRToolkit.utils.grammar import (
    AncestorInfo,
    DimensionalConsistency,
    ExpansionContext,
    Grammar,
    GrammarConstraint,
    MaxDepth,
    MaxNodes,
    MaxOccurrences,
    NoNested,
    ParseTree,
    ParseTreeNode,
    Rule,
)
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.units import Unit, UnitRule

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_UNITS = {"X_0": u.m, "X_1": u.s}


def _generated(grammar: Grammar, seed: int, attempts: int, **generate_kwargs) -> list[list[str]]:
    np.random.seed(seed)
    results = [grammar.generate_one(**generate_kwargs) for _ in range(attempts)]
    return [r for r in results if r is not None]


def _passes_consistent_units(tokens: list[str], units: dict, target: Unit, sl: SymbolLibrary) -> bool:
    check = ConsistentUnits(units, target)
    check.setup(sl)
    return check.pre_check(tokens).passed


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


def _dc_lib() -> SymbolLibrary:
    sl = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^", "sin", "^2", "u-", "C", "pi"], 2)
    sl.add_symbol("c", "lit", 1000, "299792458.0")
    sl.add_symbol("sign", "fn", 5, "np.sign({})", unit_rule=UnitRule.power(0))  # any unit -> dimensionless
    return sl


def _dc(target: Unit = u.m, sl: SymbolLibrary | None = None) -> DimensionalConsistency:
    return DimensionalConsistency(_UNITS, target, sl or _dc_lib(), {"c": u.m / u.s})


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
            MaxOccurrences("x", 2),
            NoNested("sin"),
            NoNested(["sin", "cos"]),
            _dc(u.m / u.s),
        ],
        ids=["max-depth", "max-nodes", "max-occurrences", "no-nested-str", "no-nested-list", "dim-consistency"],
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
        "rules, constraints, expected",
        [
            (
                [Rule("E", ["x", "+", "E"]), Rule("E", ["y"])],
                [MaxOccurrences("x", 2)],
                ["x + x + y", "x + y", "y"],
            ),
            ([Rule("E", ["x", "+", "E"]), Rule("E", ["y"])], [MaxOccurrences("x", 0)], ["y"]),
            ([_A_PLUS, _A_X], [MaxOccurrences("x", 2), MaxDepth(2)], ["x", "x + x"]),
            (
                [Rule("E", ["x", "*", "x", "+", "E"]), Rule("E", ["y"])],
                [MaxOccurrences("x", 3)],
                ["x * x + y", "y"],
            ),
        ],
        ids=["chain-2", "chain-0", "across-branches", "two-per-rule"],
    )
    def test_max_occurrences_language(self, rules, constraints, expected):
        """Occurrences in the whole expression plus the rhs stay <= limit. (clause)"""
        g = Grammar(rules)
        for c in constraints:
            g.add_constraint(c)
        assert _language(g) == expected

    _N_SIN = Rule("E", ["sin", "(", "E", ")"])
    _N_COS = Rule("E", ["cos", "(", "E", ")"])
    _N_ALL = [["sin", "(", "E", ")"], ["cos", "(", "E", ")"], ["E", "+", "E"], ["x"]]

    @pytest.mark.parametrize(
        "symbols, steps, expected",
        [
            ("sin", [_N_SIN], _N_ALL[1:]),
            ("sin", [_N_COS], _N_ALL),
            ("sin", [_N_SIN, _N_COS], _N_ALL[1:]),
            (["sin", "cos"], [_N_SIN], _N_ALL[2:]),
            ("sin", [_A_PLUS, _N_SIN, _A_X], _N_ALL),
        ],
        ids=["same-symbol", "other-symbol-inside", "below-non-group", "group-member", "sibling-not-nested"],
    )
    def test_no_nested_options(self, symbols, steps, expected):
        """A group symbol is forbidden anywhere below a group symbol. (clause)"""
        g = Grammar([self._N_SIN, self._N_COS, _A_PLUS, _A_X])
        g.add_constraint(NoNested(symbols))
        assert _options_after(g, steps) == expected

    def test_no_nested_marks_every_child_of_a_group_rule(self):
        """F in E -> sin ( E ) + F counts as inside sin. (detail)"""
        e_sin_f = Rule("E", ["sin", "(", "E", ")", "+", "F"])
        g = Grammar([e_sin_f, Rule("E", ["x"]), Rule("F", ["sin", "(", "x", ")"]), Rule("F", ["y"])])
        g.add_constraint(NoNested("sin"))
        assert _options_after(g, [e_sin_f, Rule("E", ["x"])]) == [["y"]]

    @pytest.mark.parametrize(
        "make, match",
        [
            (lambda: MaxDepth(-1), "limit"),
            (lambda: MaxDepth(1.5), "limit"),
            (lambda: MaxDepth("3"), "limit"),
            (lambda: MaxNodes(-1), "limit"),
            (lambda: MaxOccurrences("x", -1), "limit"),
            (lambda: MaxOccurrences("x", 1.5), "limit"),
            (lambda: NoNested([]), "symbols"),
        ],
        ids=[
            "depth-negative",
            "depth-float",
            "depth-str",
            "nodes-negative",
            "occurrences-negative",
            "occurrences-float",
            "nested-empty",
        ],
    )
    def test_invalid_argument_raises(self, make, match):
        """An invalid limit or an empty group raises ValueError. (implied)"""
        with pytest.raises(ValueError, match=match):
            make()


# Grammar D (bracket-free infix; slot checks only reparse finished leaves).
_D = {
    "+": Rule("E", ["E", "+", "E"]),
    "-": Rule("E", ["E", "-", "E"]),
    "*": Rule("E", ["E", "*", "E"]),
    "/": Rule("E", ["E", "/", "E"]),
    "^": Rule("E", ["E", "^", "E"]),
    "sin": Rule("E", ["sin", "(", "E", ")"]),
    "^2": Rule("E", ["(", "E", ")", "^2"]),
    "u-": Rule("E", ["u-", "(", "E", ")"]),
    "sign": Rule("E", ["sign", "(", "E", ")"]),
    "X_0": Rule("E", ["X_0"]),
    "X_1": Rule("E", ["X_1"]),
    "C": Rule("E", ["C"]),
    "pi": Rule("E", ["pi"]),
    "c": Rule("E", ["c"]),
    "2": Rule("E", ["2"]),
    "()": Rule("E", ["(", "E", ")"]),
}
_D_ANY = set(_D)
_D_DIMENSIONAL_OPS = {"+", "-", "*", "/", "^2", "u-", "()"}  # result unit can be dimensional
_D_DIMENSIONLESS = {"C", "pi", "2", "^", "sin", "sign"} | _D_DIMENSIONAL_OPS


def _dc_allowed(target: Unit, steps: list[str]) -> set[str]:
    g = Grammar(list(_D.values()))
    g.add_constraint(_dc(target))
    allowed = _options_after(g, [_D[k] for k in steps])
    return {k for k, r in _D.items() if r.rhs in allowed}


class TestDimensionalConsistency:
    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"variable_units": {"X_0": {"m": 1}, "X_1": u.s}}, "variable_units"),
            ({"target_unit": {"m": 1}}, "target_unit"),
            ({"named_constant_units": {"c": "m"}}, "named_constant_units"),
        ],
        ids=["variable-unit", "target", "named-constant"],
    )
    def test_dc_init_rejects_non_units(self, kwargs, match):
        """A unit that is not a Unit raises TypeError naming the argument. (clause)"""
        args = {"variable_units": _UNITS, "target_unit": u.m, "symbol_library": _dc_lib(), **kwargs}
        with pytest.raises(TypeError, match=match):
            DimensionalConsistency(**args)

    @pytest.mark.parametrize(
        "variable_units, named_constant_units, match",
        [
            ({"X_0": u.m}, None, "X_1"),
            ({"X_0": u.m, "X_1": u.s, "bogus": u.m}, None, "bogus"),
            ({"X_0": u.m, "X_1": u.s}, {"nope": u.m}, "nope"),
            ({"X_0": u.m, "bogus": u.s}, None, r"(?s)(X_1.*bogus|bogus.*X_1)"),
        ],
        ids=["missing-var", "unknown-var-key", "unknown-constant-key", "two-problems"],
    )
    def test_dc_init_value_errors_list_every_problem(self, variable_units, named_constant_units, match):
        """Missing / unknown unit keys raise ValueError listing all. (clause)"""
        with pytest.raises(ValueError, match=match):
            DimensionalConsistency(variable_units, u.m, _dc_lib(), named_constant_units)

    def test_dc_attributes_are_copies(self):
        """Unit mappings are stored as dict copies; no constants -> {}. (clause)"""
        units = {"X_0": u.m, "X_1": u.s}
        c = DimensionalConsistency(MappingProxyType(units), u.m, _dc_lib())
        units["X_0"] = u.s
        assert type(c.variable_units) is dict
        assert c.variable_units == {"X_0": u.m, "X_1": u.s}
        assert c.named_constant_units == {}

    @pytest.mark.parametrize(
        "target, steps, expected",
        [
            (u.m, [], {"X_0"} | _D_DIMENSIONAL_OPS),
            (Unit(), [], _D_DIMENSIONLESS),
            (u.m, ["+", "X_0"], {"X_0"} | _D_DIMENSIONAL_OPS),
            (u.m, ["*"], _D_ANY),
            (u.m, ["*", "X_1"], {"c"} | _D_DIMENSIONAL_OPS),
            (u.m / u.s, ["/", "X_0"], {"X_1"} | _D_DIMENSIONAL_OPS),
            (u.m, ["*", "*", "X_1"], _D_ANY),
            (u.m * u.m, ["^2"], {"X_0"} | _D_DIMENSIONAL_OPS),
            (u.m, ["*", "^2"], _D_ANY),
            (Unit(), ["sign"], _D_ANY),
            (u.m, ["u-"], {"X_0"} | _D_DIMENSIONAL_OPS),
            (Unit(), ["^"], _D_DIMENSIONLESS),
            (Unit(), ["^", "C"], _D_DIMENSIONLESS),
            (Unit(), ["sin"], _D_DIMENSIONLESS),
            (u.m, ["()"], {"X_0"} | _D_DIMENSIONAL_OPS),
        ],
        ids=[
            "start-m",
            "start-dimensionless",
            "same-second",
            "multiply-first-any",
            "multiply-second",
            "divide-second",
            "any-propagates",
            "power",
            "power-under-any",
            "power-zero-any",
            "same-unary",
            "exponent-base",
            "exponent-power",
            "dimensionless-fn",
            "pass-through",
        ],
    )
    def test_dc_allowed_rules(self, target, steps, expected):
        """The slot's allowed rules follow the required-units table. (clause)"""
        assert _dc_allowed(target, steps) == expected

    @pytest.mark.parametrize("target", [u.m, u.s, u.m / u.s, Unit()], ids=["m", "s", "m/s", "dimensionless"])
    def test_dc_generated_expressions_pass_consistent_units(self, target):
        """Every generated expression passes ConsistentUnits. (clause)"""
        sl = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "sin", "C"], 2)
        g = Grammar.from_symbol_library(sl)
        g.add_constraint(DimensionalConsistency(_UNITS, target, sl))
        g.add_constraint(MaxDepth(8))
        exprs = _generated(g, seed=0, attempts=6, max_retries=50)
        assert exprs
        assert [e for e in exprs if not _passes_consistent_units(e, _UNITS, target, sl)] == []

    @settings(max_examples=25, deadline=None)
    @given(
        unit_0=st.sampled_from([u.m, u.s, u.m / u.s, Unit(), u.kg]),
        unit_1=st.sampled_from([u.m, u.s, u.m / u.s, Unit(), u.kg]),
        a=st.sampled_from([-1, 0, 1, 2]),
        b=st.sampled_from([-1, 0, 1, 2]),
        seed=st.integers(0, 2**31 - 1),
    )
    def test_generated_expressions_pass_consistent_units_property(self, unit_0, unit_1, a, b, seed):
        """Generated expressions pass ConsistentUnits for random units. (implied)"""
        # Oracle: everything the from_symbol_library grammar generates passes ConsistentUnits.
        sl = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^", "sin", "sqrt", "^2", "^-1", "C", "pi"], 2)
        units = {"X_0": unit_0, "X_1": unit_1}
        target = unit_0**a * unit_1**b  # reachable from the variables
        g = Grammar.from_symbol_library(sl)
        g.add_constraint(DimensionalConsistency(units, target, sl))
        g.add_constraint(MaxDepth(15))
        generated = _generated(g, seed=seed, attempts=5, max_steps=300, max_retries=50)
        assert all(_passes_consistent_units(t, units, target, sl) for t in generated)
        # Compound targets rarely succeed (see the class's Warning), so the guard against a vacuous
        # pass covers only targets that are a variable's unit or dimensionless.
        if target in (unit_0, unit_1, Unit()):
            assert generated

    def test_dc_impossible_target_generates_nothing(self):
        """No product of m, s and dimensionless gives kg: None. (clause)"""
        sl = SymbolLibrary.from_symbol_list(["+", "*", "/", "sin", "C"], 2)
        g = Grammar.from_symbol_library(sl)
        g.add_constraint(DimensionalConsistency(_UNITS, u.kg, sl))
        g.add_constraint(MaxDepth(8))
        np.random.seed(0)
        assert g.generate_one(max_retries=5) is None

    @pytest.mark.parametrize(
        "rhs, match",
        [
            (["E", "+", "C"], r"E -> E \+ C"),
            (["foo"], "E -> foo"),
            (["E", "+", "E", "*", "E"], r"E -> E \+ E \* E"),
            (["*", "E"], r"E -> \* E"),
        ],
        ids=["leaf-plus-nt", "unknown-terminal", "two-op-terminals", "wrong-arity"],
    )
    def test_dc_unsupported_rule_raises_when_candidate(self, rhs, match):
        """An unsupported rule shape raises ValueError naming the rule. (clause)"""
        g = Grammar([Rule("E", rhs), Rule("E", ["X_0"])])
        g.add_constraint(_dc())
        with pytest.raises(ValueError, match=match):
            g.start_derivation("E").options()

    def test_dc_unreached_unsupported_rule_is_ignored(self):
        """An unsupported rule that is never a candidate raises nothing. (clause)"""
        g = Grammar([Rule("E", ["X_0"]), Rule("Z", ["Z", "+", "C"])])
        g.add_constraint(_dc())
        assert _options_after(g, []) == [["X_0"]]

    def test_dc_ambiguous_grammar_raises(self):
        """X_1 * X_0 + X_0 reparses as s*m + m: ValueError. (clause)"""
        g = Grammar([_D["+"], _D["*"], _D["X_0"], _D["X_1"]])
        g.add_constraint(_dc(u.m * u.s))
        d = g.start_derivation("E")
        for key in ["+", "*", "X_1", "+", "X_0", "X_0"]:
            d.apply(_D[key])
        with pytest.raises(ValueError, match="ambiguous"):
            d.options()

    @pytest.mark.parametrize(
        "change, error, match",
        [
            ({"symbol_library": None}, ValueError, "symbol_library.*earlier version"),
            ({"target_unit": {"m": "abc"}}, ValueError, "abc"),
            ({"symbol_library": {**_dc().to_dict()["symbol_library"], "format_version": 99}}, ValueError, "99"),
            ({"target_unit": None}, KeyError, "target_unit"),
        ],
        ids=["no-library", "bad-unit", "bad-library", "no-target"],
    )
    def test_dc_from_dict_errors(self, change, error, match):
        """from_dict raises its documented errors (None = key removed). (clause)"""
        d = {**_dc().to_dict(), **change}
        d = {k: v for k, v in d.items() if v is not None}
        with pytest.raises(error, match=match):
            DimensionalConsistency.from_dict(d)

    def test_dc_from_dict_ignores_extra_keys(self):
        """from_dict ignores keys it does not know. (detail)"""
        c = _dc(u.m / u.s)
        assert DimensionalConsistency.from_dict({**c.to_dict(), "extra": 1}).to_dict() == c.to_dict()
