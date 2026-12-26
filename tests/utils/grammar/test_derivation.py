"""
Tests for SRToolkit/utils/grammar/derivation.py.

Covers: Derivation (complete, options, apply, sample, generate,
to_token_list, to_parse_tree) and the errors it raises.

The ExpansionContext fields and the constraint scope are checked in
test_constraints.py; seeding of whole-grammar generation in test_grammar.py.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from SRToolkit.utils.expression_constraints import MaxSymbolCount, NoNesting
from SRToolkit.utils.grammar import (
    DerivationError,
    Grammar,
    GrammarConstraint,
    MaxDepth,
    MaxNodes,
    Rule,
)
from SRToolkit.utils.grammar.derivation import Derivation
from SRToolkit.utils.symbol_library import SymbolLibrary


class _RejectAll(GrammarConstraint):
    def allows(self, slot, rule, global_):
        return False


_E_ADD = Rule("E", ["E", "+", "E"], name="E_add")
_E_X = Rule("E", ["x"], name="E_x")
_E_Y = Rule("E", ["y"], name="E_y")


def _sum_grammar() -> Grammar:
    """E -> E + E | x | y"""
    return Grammar([_E_ADD, _E_X, _E_Y], start="E")


def _chain_grammar() -> Grammar:
    """E -> A, A -> B, B -> b: always exactly 3 steps."""
    return Grammar([Rule("E", ["A"]), Rule("A", ["B"]), Rule("B", ["b"])], start="E")


_EF_ADD = Rule("E", ["E", "+", "F"], name="E_add")
_EF_TO_F = Rule("E", ["F"], name="E_to_F")
_F_X = Rule("F", ["x"], name="F_x")
_F_Y = Rule("F", ["y"], name="F_y")


def _ef_grammar() -> Grammar:
    """E -> E + F | F; F -> y | x (F_y added first)."""
    return Grammar([_F_Y, _EF_ADD, _F_X, _EF_TO_F], start="E")


def _n_children(slot, rule) -> int:
    return sum(s in slot.nonterminals for s in rule.rhs)


class _Reject(GrammarConstraint):
    """Rejects rules whose rhs contains ``token``."""

    def __init__(self, token):
        self.token = token

    def allows(self, slot, rule, global_):
        return self.token not in rule.rhs


class _StepCounter(GrammarConstraint):
    """Global state counts applied rules; allows logs the global state it sees."""

    def __init__(self):
        self.seen = []

    def initial_global(self):
        return 0

    def allows(self, slot, rule, global_):
        self.seen.append(global_)
        return True

    def update(self, slot, rule, global_):
        return [slot.local] * _n_children(slot, rule), global_ + 1


class _ChildTagger(GrammarConstraint):
    """Child i of rule R gets local state 'R.i'; allows logs the local state."""

    def __init__(self):
        self.seen = []

    def allows(self, slot, rule, global_):
        self.seen.append(slot.local)
        return True

    def update(self, slot, rule, global_):
        return [f"{rule.name}.{i}" for i in range(_n_children(slot, rule))], global_


class _RecordUpdateSlot(GrammarConstraint):
    """update logs (steps, frontier_size, root children, root rule) of its slot."""

    def __init__(self):
        self.seen = []

    def update(self, slot, rule, global_):
        tree = slot.partial_tree
        self.seen.append((slot.steps, slot.frontier_size, [c.symbol for c in tree.children], tree.rule_applied))
        return super().update(slot, rule, global_)


class _RecordAll(GrammarConstraint):
    """allows logs everything it is told."""

    def __init__(self):
        self.seen = []

    def _text(self, rule, values):
        values = iter(values)
        return " ".join(next(values) if s == "E" else s for s in rule.rhs)

    def allows(self, slot, rule, global_):
        text = slot.aggregate(rule, self._text, "?")
        self.seen.append((slot, slot.count("x"), slot.rule_count(rule), text))
        return True


class _BadUpdate(GrammarConstraint):
    """update returns no child states, whatever the rule."""

    def update(self, slot, rule, global_):
        return [], global_


class TestDerivation:
    def test_constraint_state_is_per_derivation(self):
        """A new derivation starts from fresh constraint state. (clause)"""
        g = _sum_grammar()
        counter = _StepCounter()
        g.add_constraint(counter)
        d1 = g.start_derivation()
        d1.apply(_E_ADD)
        d1.apply(_E_X)
        d2 = g.start_derivation()
        counter.seen.clear()
        d2.options()
        assert counter.seen == [0, 0, 0]
        counter.seen.clear()
        d1.options()
        assert counter.seen == [2, 2, 2]

    def test_derivation_starts_from_given_nonterminal(self):
        """Derivation(g, 'F') derives from F; initial_local gets F. (clause)"""
        seen = []

        class _StartLocal(GrammarConstraint):
            def initial_local(self, start):
                return f"start={start}"

            def allows(self, slot, rule, global_):
                seen.append(slot.local)
                return True

        g = _ef_grammar()
        g.add_constraint(_StartLocal())
        np.random.seed(0)
        d = Derivation(g, "F")
        assert [r.rhs for r in d.options()] == [["y"], ["x"]]
        assert seen == ["start=F", "start=F"]
        assert d.generate() in (["x"], ["y"])


class TestComplete:
    def test_complete_only_after_last_nonterminal_expanded(self):
        """complete turns True only when no open non-terminal is left. (clause)"""
        d = _ef_grammar().start_derivation()
        states = [d.complete]
        d.apply(_EF_ADD)
        states.append(d.complete)
        d.apply(_EF_TO_F)
        states.append(d.complete)
        d.apply(_F_X)
        states.append(d.complete)
        d.apply(_F_Y)
        states.append(d.complete)
        assert states == [False, False, False, False, True]


class TestOptions:
    def test_options_are_leftmost_rules_in_grammar_order(self):
        """Options are the leftmost slot's rules, in added order. (clause)"""
        d = _ef_grammar().start_derivation()
        assert d.options() == [_EF_ADD, _EF_TO_F]
        d.apply(_EF_ADD)  # open: E, F -> leftmost is E
        assert d.options() == [_EF_ADD, _EF_TO_F]
        d.apply(_EF_TO_F)  # open: F, F
        assert d.options() == [_F_Y, _F_X]

    @pytest.mark.parametrize(
        "constraints, expected",
        [
            ([_Reject("a"), _Reject("b")], [["c"]]),
            ([_RejectAll()], []),
        ],
        ids=["two-constraints", "reject-all"],
    )
    def test_options_filtered_by_all_constraints(self, constraints, expected):
        """Only rules every constraint allows; empty at a dead end. (clause)"""
        g = Grammar([Rule("E", ["a"]), Rule("E", ["b"]), Rule("E", ["c"])], start="E")
        for c in constraints:
            g.add_constraint(c)
        assert [r.rhs for r in g.start_derivation().options()] == expected


class TestApply:
    def test_apply_does_not_check_constraints(self):
        """apply accepts a rule the constraints reject. (clause)"""
        g = Grammar([_E_X], start="E")
        g.add_constraint(_RejectAll())
        d = g.start_derivation()
        assert d.options() == []
        d.apply(_E_X)
        assert d.complete
        assert d.to_token_list() == ["x"]

    def test_update_child_states_reach_children_in_order(self):
        """update's i-th child state is the local of the i-th child slot. (clause)"""
        g = _sum_grammar()
        tagger = _ChildTagger()
        g.add_constraint(tagger)
        d = g.start_derivation()
        d.apply(_E_ADD)
        tagger.seen.clear()
        d.options()
        assert set(tagger.seen) == {"E_add.0"}
        d.apply(_E_X)
        tagger.seen.clear()
        d.options()
        assert set(tagger.seen) == {"E_add.1"}

    def test_update_sees_slot_before_application(self):
        """update sees the slot and tree as before the rule. (clause)"""
        # constraints spec: update's slot is "as it was before the application"
        g = _sum_grammar()
        rec = _RecordUpdateSlot()
        g.add_constraint(rec)
        d = g.start_derivation()
        d.apply(_E_ADD)
        d.apply(_E_X)
        d.apply(_E_X)
        assert rec.seen == [(0, 1, [], None), (1, 2, ["E", "+", "E"], _E_ADD), (2, 1, ["E", "+", "E"], _E_ADD)]

    @pytest.mark.parametrize(
        "constraint, rule, exc, match",
        [
            (None, _F_X, ValueError, r"\bF\b"),
            (_BadUpdate(), _E_ADD, RuntimeError, "_BadUpdate"),
        ],
        ids=["wrong-lhs", "update-wrong-child-count"],
    )
    def test_apply_invalid_rule_raises(self, constraint, rule, exc, match):
        """Wrong lhs: ValueError; bad update child count: RuntimeError. (clause)"""
        g = _sum_grammar()
        if constraint is not None:
            g.add_constraint(constraint)
        with pytest.raises(exc, match=match):
            g.start_derivation().apply(rule)

    def test_failed_apply_leaves_derivation_unchanged(self):
        """A failed apply changes nothing; a later apply works. (regression)"""
        # decided: an update child-count mismatch must leave the derivation as it was
        g = _sum_grammar()
        g.add_constraint(_BadUpdate())
        d = g.start_derivation()
        with pytest.raises(RuntimeError):
            d.apply(_E_ADD)
        assert d.options() == [_E_ADD, _E_X, _E_Y]
        d.apply(_E_X)
        assert d.to_token_list() == ["x"]


class TestUndo:
    @given(choices=st.lists(st.integers(-3, 5), max_size=25))
    def test_undo_equals_never_applied(self, choices):
        """After any mix of steps and undos, all is as in a new derivation with the rules left. (clause)"""
        sin = Rule("E", ["sin", "(", "E", ")"], name="E_sin")
        g = Grammar([_E_ADD, sin, _E_X, _E_Y], start="E")
        recorder = _RecordAll()
        for c in (MaxDepth(5), MaxNodes(12), _StepCounter(), _ChildTagger(), recorder):
            g.add_constraint(c)

        library = SymbolLibrary.from_symbol_list(["+", "sin"], num_variables=0)
        library.add_symbol("x", "lit", 5, "1.0")
        library.add_symbol("y", "lit", 5, "2.0")
        for c in (NoNesting("sin"), MaxSymbolCount("x", 2)):
            c.setup(library)
            g.add_constraint(c)

        def view(d):
            recorder.seen.clear()
            options = None if d.complete else d.options()
            tokens = d.to_token_list() if d.complete else None
            return options, tokens, list(recorder.seen)

        d, applied = g.start_derivation(), []
        for choice in choices:
            options = [] if d.complete else d.options()
            if choice < 0 or not options:
                steps = min(abs(choice), len(applied))
                d.undo(steps)
                del applied[len(applied) - steps :]
            else:
                applied.append(options[choice % len(options)])
                d.apply(applied[-1])
            fresh = g.start_derivation()
            for rule in applied:
                fresh.apply(rule)
            assert view(d) == view(fresh)

    def test_undo_inside_a_finished_part(self):
        """A part that was finished, changed and finished again counts as it is now. (boundary)"""
        g, recorder = _sum_grammar(), _RecordAll()
        g.add_constraint(recorder)
        d = g.start_derivation()
        for rule in (_E_ADD, _E_ADD, _E_X, _E_X):
            d.apply(rule)
        d.options()
        d.undo()
        d.apply(_E_Y)
        d.options()
        texts = [text for *_, text in recorder.seen]
        assert (texts[2], texts[5]) == ("x + x + y", "x + y + y")

    def test_undo_does_not_change_a_returned_parse_tree(self):
        """A tree taken before undo keeps its rules. (clause)"""
        d = _sum_grammar().start_derivation()
        for rule in (_E_ADD, _E_X, _E_Y):
            d.apply(rule)
        tree = d.to_parse_tree()
        d.undo(2)
        assert (tree.to_token_list(), tree.productions_used()) == (["x", "+", "y"], [_E_ADD, _E_X, _E_Y])

    @pytest.mark.parametrize("steps, exc, match", [(3, RuntimeError, "2 rules"), (-1, ValueError, "negative")])
    def test_undo_invalid_steps_raise(self, steps, exc, match):
        """Too many or negative steps raise and take nothing back. (clause)"""
        d = _sum_grammar().start_derivation()
        d.apply(_E_ADD)
        d.apply(_E_X)
        with pytest.raises(exc, match=match):
            d.undo(steps)
        d.apply(_E_Y)
        assert d.to_token_list() == ["x", "+", "y"]


class TestSample:
    def test_sample_follows_weights_of_allowed_rules(self):
        """Allowed rules by weight; rejected and weight-0 never chosen. (clause)"""
        # b: 3 / (3 + 1) = 0.75 among allowed positive-weight rules; sigma ~ 0.01 for n = 2000
        g = Grammar(
            [Rule("E", ["a"], 6.0), Rule("E", ["b"], 3.0), Rule("E", ["c"], 1.0), Rule("E", ["d"], 0.0)],
            start="E",
        )
        g.add_constraint(_Reject("a"))
        np.random.seed(0)
        counts = Counter(g.start_derivation().generate()[0] for _ in range(2000))
        assert counts["a"] == counts["d"] == 0
        assert counts["b"] / 2000 == pytest.approx(0.75, abs=0.05)

    @pytest.mark.parametrize("seeded", [np.random.RandomState, np.random.default_rng], ids=["global", "generator"])
    def test_sample_draws_as_numpy_choice(self, seeded, monkeypatch):
        """The same seed picks the same rules as choice(p=weights). (implied)"""
        weights = np.array([0.1, 0.2, 0.3, 7.0])
        g = Grammar([Rule("E", [str(i)], w) for i, w in enumerate(weights)], start="E")
        rng, expected = seeded(0), seeded(0)
        if seeded is np.random.RandomState:
            monkeypatch.setattr(np.random, "random", rng.random)
            rng = None
        drawn = [int(g.start_derivation().generate(rng=rng)[0]) for _ in range(300)]
        assert drawn == [expected.choice(4, p=weights / weights.sum()) for _ in range(300)]


class TestGenerate:
    def test_generate_continues_from_current_state(self):
        """generate keeps rules applied earlier. (clause)"""
        # a restart would give 'q' with probability 1000/1001
        e_p = Rule("E", ["P"], 1.0)
        g = Grammar([e_p, Rule("E", ["Q"], 1000.0), Rule("P", ["p"]), Rule("Q", ["q"])], start="E")
        np.random.seed(0)
        d = g.start_derivation()
        d.apply(e_p)
        assert d.generate() == ["p"]
        assert d.to_token_list() == ["p"]

    @pytest.mark.parametrize(
        "earlier_steps, limit",
        [(0, 3), (1, 2), (0, -1), (3, 0)],
        ids=["exact-limit", "earlier-steps-not-counted", "negative-unlimited", "already-complete"],
    )
    def test_generate_completes_within_step_limit(self, earlier_steps, limit):
        """The limit counts only this call's steps; negative is unlimited. (clause)"""
        d = _chain_grammar().start_derivation()
        for _ in range(earlier_steps):
            d.apply(d.options()[0])
        assert d.generate(limit) == ["b"]


class TestToParseTree:
    def test_parse_tree_records_leftmost_derivation(self):
        """Tree rooted at start, rules in application order, same tokens. (clause)"""
        d = _sum_grammar().start_derivation()
        d.apply(_E_ADD)
        d.apply(_E_Y)
        d.apply(_E_X)
        tree = d.to_parse_tree()
        assert tree.root.symbol == "E"
        assert tree.productions_used() == [_E_ADD, _E_Y, _E_X]
        assert tree.to_token_list() == d.to_token_list() == ["y", "+", "x"]


def _dead_end_sample():
    g = Grammar([_E_X], start="E")
    g.add_constraint(_RejectAll())
    g.start_derivation().sample()


def _dead_end_generate():
    g = Grammar([_E_X], start="E")
    g.add_constraint(_RejectAll())
    g.start_derivation().generate()


def _step_limit_generate():
    _chain_grammar().start_derivation().generate(2)


def _only_zero_weight_sample():
    Grammar([Rule("E", ["a"], 0.0)], start="E").start_derivation().sample()


class TestDerivationErrors:
    @pytest.mark.parametrize(
        "fail, match",
        [
            pytest.param(_dead_end_sample, r"\bE\b", id="sample-no-options"),
            pytest.param(_dead_end_generate, r"\bE\b", id="generate-dead-end"),
            pytest.param(_step_limit_generate, "max_steps", id="generate-step-limit"),
            pytest.param(_only_zero_weight_sample, r"\bE\b", id="sample-only-zero-weight"),
        ],
    )
    def test_failures_raise_derivation_error(self, fail, match):
        """Dead ends and the step limit raise DerivationError. (clause)"""
        with pytest.raises(DerivationError, match=match):
            fail()

    @pytest.mark.parametrize(
        "method, args, complete",
        [
            ("options", (), True),
            ("apply", (_E_X,), True),
            ("sample", (), True),
            ("to_token_list", (), False),
            ("to_parse_tree", (), False),
        ],
        ids=["options-complete", "apply-complete", "sample-complete", "tokens-incomplete", "tree-incomplete"],
    )
    def test_misuse_raises_runtime_error(self, method, args, complete):
        """Misuse raises a plain RuntimeError, not DerivationError. (clause)"""
        d = Grammar([_E_X], start="E").start_derivation()
        if complete:
            d.apply(_E_X)
        with pytest.raises(RuntimeError, match="complete") as exc:
            getattr(d, method)(*args)
        assert type(exc.value) is RuntimeError
