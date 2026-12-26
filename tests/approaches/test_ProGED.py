"""Tests for SRToolkit.approaches.ProGED: constructor, adapt, start, ask, run, from_dict."""

import copy
import json
import signal
import threading
import warnings

import numpy as np
import pytest
from strategies import SignalAfter, send_signal

from SRToolkit.approaches import Approach, ProGED
from SRToolkit.approaches.approach import Candidate
from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.callbacks import Callback
from SRToolkit.evaluation.results import Results
from SRToolkit.utils import expression
from SRToolkit.utils.expression_constraints import (
    CheckResult,
    ExpressionConstraint,
    MaxTreeDepth,
    MaxTreeSize,
    OutputBounds,
)
from SRToolkit.utils.expression_tree import tokens_to_tree
from SRToolkit.utils.grammar.constraints import MaxDepth
from SRToolkit.utils.grammar.grammar import Grammar, Rule
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import Budget

_X = np.random.default_rng(0).random((10, 2)) + 0.5
_Y = _X[:, 0] + _X[:, 1]
_ONE_X0 = "E -> 'X_0' [1.0]"
_GRAMMAR_STRING = "# start: E\nE -> E '*' 'X_0' [0.5] | 'X_0' [0.5]"
_ONE_OP_LIBRARY = SymbolLibrary.from_symbol_list(["*"], num_variables=1)
_LONG_EXPR = ["X_0", "+"] * 25 + ["X_0"]  # 51 tokens
_LONG_GRAMMAR = Grammar(Rule.from_line("E -> " + " ".join(f"'{t}'" for t in _LONG_EXPR)), start="E")


def _lib():
    return SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)


def _products_of(var):
    """A grammar that only produces products of ``var``: var, var*var, var*var*var, ..."""
    return Grammar(Rule.from_line(f"E -> E '*' '{var}' [0.5] | '{var}' [0.5]"), start="E")


def _weighted_constrained_grammar():
    """Non-default weights and a registered constraint: lost by a conversion that drops either."""
    grammar = Grammar(Rule.from_line("E -> E '*' 'X_0' [0.3] | 'X_0' [0.7]"), start="E")
    grammar.add_constraint(MaxDepth(3))
    return grammar


def _branches(copies, depth):
    """A grammar whose only derivation takes exactly ``1 + copies * depth`` rule applications: S joins
    ``copies`` chains C0 -> C1 -> ... -> 'X_0' of ``depth`` rules with '+'. Several shallow chains instead of
    one deep chain, because a derivation tree a few hundred levels deep can hit Python's recursion limit."""
    rules = Rule.from_line("S -> " + " '+' ".join(["C0"] * copies))
    rules += [r for i in range(depth - 1) for r in Rule.from_line(f"C{i} -> C{i + 1}")]
    return Grammar(rules + Rule.from_line(f"C{depth - 1} -> 'X_0'"), start="S")


def _g(*lines, start="E"):
    """A grammar from rule lines."""
    return Grammar([r for line in lines for r in Rule.from_line(line)], start=start)


def _ev(budget=None, skips=None, **kwargs):
    settings = kwargs.pop("settings", {})
    if skips is not None:
        settings["max_consecutive_skips"] = skips
    return Evaluator(
        _X,
        _Y,
        symbol_library=_lib(),
        budget=budget,
        success_threshold=-1,
        settings=Settings(evaluator=settings),
        **kwargs,
    )


def _no_rule_fits():
    """Only a recursive rule, forbidden from depth 2 on: no derivation can finish."""
    grammar = _g("E -> E '+' 'X_0' [1.0]")
    grammar.add_constraint(MaxDepth(2))
    return grammar


def _adapted(approach, se):
    """``approach`` after ``adapt`` to the task of ``se``, as in a run of a dataset."""
    approach.adapt(_X, se.background_knowledge, se.required_constraints)
    return approach


def _outcomes(approach, se, seed, k):
    """``start`` then ``k`` ``ask`` calls: the distinct pairs (expression, skip)."""
    state = approach.start(se, seed=seed)
    proposals = [approach.ask(se, state)[0] for _ in range(k)]
    return {(" ".join(c.expr.tokens), c.skip) for c in proposals}


def _samples(approach, se, seed, k):
    """``start`` then ``k`` ``ask`` calls: the proposed token lists (``None`` for a failed derivation)."""
    state = approach.start(se, seed=seed)
    proposals = [approach.ask(se, state)[0] for _ in range(k)]
    return [c if c is None else list(c.expr.tokens) for c in proposals]


class _NoX1(ExpressionConstraint):
    """Forbids X_1, but judges only finished expressions."""

    def pre_check(self, expr):
        return CheckResult(passed="X_1" not in expr.tokens)


class _RaisesIn(ExpressionConstraint):
    """Passes everything, but raises ValueError in the named check."""

    def __init__(self, check):
        self.check = check

    def _result(self, check):
        if check == self.check:
            raise ValueError("boom")
        return CheckResult()

    def pre_check(self, expr):
        return self._result("pre_check")

    def partial_check(self, partial):
        return self._result("partial_check")


class _InterruptOnSecondSkipInARow(Callback):
    """Sends SIGINT once, at the second skip in a row. Rebuilt from a checkpoint, it is unarmed."""

    def __init__(self, armed=False):
        self.armed = armed

    def on_skip(self, event):
        if self.armed and event.skips_in_a_row == 2:
            self.armed = False
            send_signal(signal.SIGINT)


def _resume_session(path, among_skips, interrupt=False, resume=False):
    """A ProGED run on the generic grammar, guided by MaxTreeSize(5); ``among_skips`` instead uses a small
    library that repeats itself and a skip limit of 3, so the run ends on skips."""
    lib = SymbolLibrary.from_symbol_list(["+", "*"] if among_skips else ["+", "*", "C"], num_variables=2)
    se = Evaluator(
        _X,
        _Y,
        symbol_library=lib,
        budget=40,
        seed=0,
        success_threshold=-1,
        checkpoint=path,
        resume=resume,
        required_constraints=None if among_skips else [MaxTreeSize(5)],
        settings=Settings(evaluator={"max_consecutive_skips": 3}) if among_skips else None,
    )
    approach = _adapted(ProGED(), se)  # a resumed run adapts again
    if interrupt:
        se.register_callbacks(_InterruptOnSecondSkipInARow(armed=True) if among_skips else SignalAfter(20))
    with se.stop_on_signals():
        approach.run(se, seed=0)
    return se


class TestProGEDConstructor:
    @pytest.mark.parametrize(
        "grammar, expected",
        [
            (_weighted_constrained_grammar(), _weighted_constrained_grammar().to_dict()),
            (_GRAMMAR_STRING, Grammar.from_grammar_string(_GRAMMAR_STRING).to_dict()),
            (_ONE_OP_LIBRARY, Grammar.from_symbol_library(_ONE_OP_LIBRARY).to_dict()),
            (None, None),
        ],
        ids=["grammar", "string", "symbol-library", "none"],
    )
    def test_constructor_converts_grammar_argument(self, grammar, expected):
        """Every grammar form is stored as an equal Grammar, or None. (clause)"""
        approach = ProGED(grammar)
        assert (approach.grammar if expected is None else approach.grammar.to_dict()) == expected

    def test_constructor_stores_name(self):
        """The name is "ProGED" unless given. (clause)"""
        assert (ProGED().name, ProGED(name="x").name) == ("ProGED", "x")

    def test_name_is_keyword_only(self):
        """The skip options of 2.0, given by position, raise instead of becoming the name. (regression)"""
        with pytest.raises(TypeError, match="positional"):
            ProGED(None, False)

    @pytest.mark.parametrize(
        "grammar, got",
        [(42, "got int"), (["E -> 'X_0'"], "got list"), ({"start": "E"}, "got dict")],
        ids=["int", "list", "dict"],
    )
    def test_constructor_rejects_unsupported_grammar_type(self, grammar, got):
        """TypeError names the 4 valid types and the one received. (clause)"""
        with pytest.raises(TypeError, match=got) as info:
            ProGED(grammar)
        assert all(name in str(info.value) for name in ("grammar", "Grammar", "str", "SymbolLibrary", "None"))

    @pytest.mark.parametrize("text", ["E -> ", "not a grammar"], ids=["empty-rule", "no-arrow"])
    def test_constructor_rejects_invalid_grammar_string(self, text):
        """A grammar string that is not a grammar raises ValueError. (clause)"""
        with pytest.raises(ValueError):
            ProGED(text)


class TestAdaptationScope:
    @pytest.mark.parametrize(
        "given, guided, expected",
        [(True, False, "never"), (True, True, "experiment"), (False, False, "experiment")],
        ids=["given-unguided", "given-guided", "none-unguided"],
    )
    def test_adaptation_scope_depends_on_grammar_and_guiding(self, given, guided, expected):
        """'never' with a constructor grammar and no guiding, else 'experiment'. (clause)"""
        approach = ProGED(_products_of("X_0") if given else None, constrained_sampling=guided)
        assert approach.adaptation_scope == expected


class TestAdapt:
    @pytest.mark.parametrize(
        "reference, expected_grammar",
        [(_products_of("X_1"), _products_of("X_1")), (None, Grammar.from_symbol_library(_lib()))],
        ids=["reference", "symbol-library"],
    )
    def test_adapt_samples_like_the_sampling_grammar(self, reference, expected_grammar):
        """adapt samples from the reference or the generic library grammar. (clause)"""
        adapted = ProGED()  # advisory constraints do not shape the sampling grammar (detail)
        adapted.adapt(_X, BackgroundKnowledge(_lib(), constraints=[MaxTreeSize(1)], reference_grammar=reference), ())
        expected = _samples(ProGED(expected_grammar), _ev(), 7, 20)
        assert _samples(adapted, _ev(), 7, 20) == expected
        assert adapted.grammar is None

    def test_adapt_rechooses_grammar_per_task(self):
        """A reused instance samples the grammar of the latest task. (implied, regression)"""
        approach = ProGED()
        se = _ev()
        approach.adapt(_X, BackgroundKnowledge(_lib(), reference_grammar=_products_of("X_0")), ())
        assert "X_0" in {t for s in _samples(approach, se, 0, 20) for t in s}
        approach.adapt(_X, BackgroundKnowledge(_lib(), reference_grammar=_products_of("X_1")), ())
        tokens = {t for s in _samples(approach, se, 0, 20) for t in s}
        assert "X_1" in tokens and tokens <= {"X_1", "*"}
        assert approach.adaptation_scope == "experiment"  # adapt once stored the grammar, making it "never"

    def test_adapt_accepts_a_grammar_constraint_that_cannot_be_copied(self):
        """A constraint holding e.g. a lock does not stop the run. (regression)"""
        grammar = _products_of("X_0")
        limit = MaxDepth(1)
        limit.lock = threading.Lock()  # adapt once deep-copied the grammar, which raised TypeError
        grammar.add_constraint(limit)
        se = _ev()
        assert {len(s) for s in _samples(_adapted(ProGED(grammar), se), se, 0, 50)} == {1, 3}

    def test_adapt_keeps_constructor_grammar(self):
        """adapt keeps the grammar the constructor got. (detail)"""
        approach = ProGED(_products_of("X_0"))
        approach.adapt(_X, BackgroundKnowledge(_lib(), reference_grammar=_products_of("X_1")), ())
        tokens = {t for s in _samples(approach, _ev(), 0, 20) for t in s}
        assert "X_0" in tokens and tokens <= {"X_0", "*"}
        assert approach.grammar.to_dict() == _products_of("X_0").to_dict()


class TestStart:
    def test_same_seed_gives_same_samples(self):
        """Same seed, same samples (also on reuse); another seed differs. (clause)"""
        reused = ProGED(_products_of("X_0"))
        first = _samples(reused, _ev(), 3, 30)
        assert _samples(reused, _ev(), 3, 30) == first
        assert _samples(ProGED(_products_of("X_0")), _ev(), 3, 30) == first
        assert _samples(ProGED(_products_of("X_0")), _ev(), 4, 30) != first

    @pytest.mark.parametrize("seed, reference_seed", [(5, 5), (None, 123)], ids=["seed", "none"])
    def test_start_seeds_global_numpy_state(self, seed, reference_seed):
        """A seed sets NumPy's global state; None leaves it as it is. (clause)"""
        np.random.seed(reference_seed)
        expected = np.random.random(3)
        np.random.seed(123)
        ProGED(_products_of("X_0")).start(_ev(), seed=seed)
        np.testing.assert_array_equal(np.random.random(3), expected)

    def test_start_without_grammar_or_adapt_raises(self):
        """No constructor grammar and no adapt raises RuntimeError. (clause)"""
        with pytest.raises(RuntimeError, match="adapt"):
            ProGED().start(_ev(), seed=0)


class TestAsk:
    def test_ask_proposes_one_unskipped_sample(self):
        """One Candidate holding the sample, unskipped, no budget spent. (clause)"""
        se = _ev()
        approach = ProGED(_g(_ONE_X0))
        proposals = approach.ask(se, approach.start(se, seed=0))
        assert len(proposals) == 1 and isinstance(proposals[0], Candidate)
        assert (list(proposals[0].expr.tokens), proposals[0].skip) == (["X_0"], None)
        assert se.total_evaluations == 0

    def test_ask_marks_repeat(self):
        """A repeat is the skip 'evaluated', which ask itself does not count. (clause)"""
        se = _ev()
        se.evaluate_expr(["X_0"])
        approach = ProGED(_g(_ONE_X0))
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert candidate.skip == "evaluated"
        assert se.skips == {}  # ask only proposes; the step loop counts skips

    def test_ask_marks_constraint_breaker(self):
        """A pre-check breaker is the skip 'rejected'. (clause)"""
        se = _ev(required_constraints=[MaxTreeSize(2)])
        approach = ProGED(_g("E -> 'X_0' '+' 'X_0' [1.0]"), constrained_sampling=False)
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert (list(candidate.expr.tokens), candidate.skip) == (["X_0", "+", "X_0"], "rejected")

    @pytest.mark.parametrize(
        "role, constrained_sampling, guided",
        [
            ("required_constraints", True, True),
            ("required_constraints", False, False),
            ("advisory_constraints", True, False),
        ],
        ids=["required-on", "required-off", "advisory-on"],
    )
    def test_required_constraints_guide_sampling(self, role, constrained_sampling, guided):
        """Only required constraints exclude rules, unless switched off. (clause)"""
        se = _ev(**{role: [MaxTreeSize(3)]})
        approach = ProGED(_products_of("X_0"), constrained_sampling=constrained_sampling)
        lengths = {len(s) for s in _samples(_adapted(approach, se), se, 0, 50)}
        # Unguided, all 50 samples have at most 3 tokens with probability 0.75^50, about 6e-7.
        assert (lengths == {1, 3}) == guided

    def test_constraint_without_partial_check_only_rejects(self):
        """Without a partial_check it only rejects; the others still guide. (clause)"""
        se = _ev(required_constraints=[_NoX1(), MaxTreeSize(1)])
        approach = ProGED(_g("E -> E '+' 'X_0' [0.4] | 'X_0' [0.3] | 'X_1' [0.3]"))
        assert _outcomes(_adapted(approach, se), se, 0, 30) == {("X_0", None), ("X_1", "rejected")}

    def test_post_check_constraint_does_not_guide(self):
        """A constraint with only a post-check neither guides nor skips. (clause)"""
        # Every output is > 0, so each sample would fail the post-check.
        se = _ev(required_constraints=[OutputBounds(_X, upper=0), MaxTreeSize(3)])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            outcomes = _outcomes(_adapted(ProGED(_products_of("X_0")), se), se, 0, 30)
        assert outcomes == {("X_0", None), ("X_0 * X_0", None)}

    def test_grammar_constraints_also_apply_when_guided(self):
        """The grammar's own constraints hold next to the task's. (clause)"""
        grammar = _products_of("X_0")
        grammar.add_constraint(MaxDepth(1))  # one recursion: at most 3 tokens, where MaxTreeSize allows 5
        se = _ev(required_constraints=[MaxTreeSize(5)])
        assert {len(s) for s in _samples(_adapted(ProGED(grammar), se), se, 0, 50)} == {1, 3}

    @pytest.mark.parametrize(
        "lines",
        [
            ["E -> 'X_0' T [1.0]", "T -> '+' 'X_0' T [0.5] | '+' 'X_0' [0.5]"],
            ["E -> E '+' 'X_7' [0.5] | 'X_0' [0.5]"],
        ],
        ids=["incomplete-rule", "unknown-terminal"],
    )
    def test_grammar_that_does_not_fit_warns_once(self, lines):
        """A grammar that does not fit: one warning, then unguided samples. (clause)"""
        se = _ev(required_constraints=[MaxTreeSize(3)])
        with pytest.warns(UserWarning, match="cannot guide the sampling") as caught:
            samples = _samples(_adapted(ProGED(_g(*lines)), se), se, 0, 20)
            unguided = _samples(_adapted(ProGED(_g(*lines), constrained_sampling=False), se), se, 0, 20)
        assert len(caught) == 1  # none from the unguided run
        assert samples == unguided

    @pytest.mark.parametrize("canonicalise, skip", [(True, "evaluated"), (False, None)], ids=["canonicalise", "plain"])
    def test_ask_repeat_up_to_constant_labels(self, canonicalise, skip):
        """With canonicalise_constants, C_1*X_0 repeats C_0*X_0. (clause)"""
        se = _ev(settings={"canonicalise_constants": canonicalise})
        se.evaluate_expr(["C_0", "*", "X_0"])
        approach = ProGED(_g("E -> 'C_1' '*' 'X_0' [1.0]"))
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        # The Candidate holds the raw sample, not its canonical form.
        assert (list(candidate.expr.tokens), candidate.skip) == (["C_1", "*", "X_0"], skip)

    @pytest.mark.parametrize(
        "grammar, expected",
        [
            (_branches(9, 111), ["X_0", "+"] * 8 + ["X_0"]),
            (_branches(10, 100), None),
            (_no_rule_fits(), None),
        ],
        ids=["1000-steps", "1001-steps", "no-rule-fits"],
    )
    def test_ask_failed_derivation_is_none(self, grammar, expected):
        """Over 1000 rule applications, or no allowed rule, proposes None. (clause)"""
        se = _ev()
        approach = _adapted(ProGED(grammar), se)
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert (candidate if candidate is None else list(candidate.expr.tokens)) == expected

    def test_ask_samples_follow_rule_weights(self):
        """Rule weights 0.8/0.2 give about 80% X_0 in 500 samples. (clause)"""
        approach = ProGED(_g("E -> 'X_0' [0.8] | 'X_1' [0.2]"))
        samples = _samples(approach, _ev(), 0, 500)
        # Binomial(500, 0.8): mean 400, sd 8.9; the bounds are about 4.5 sd.
        assert 360 <= samples.count(["X_0"]) <= 440

    def test_each_run_follows_its_own_constraints(self):
        """A reused instance follows each task's constraints; its grammar stays as given. (implied)"""
        approach = ProGED(_products_of("X_0"))
        before = approach.grammar.to_dict()
        tasks = [_ev(required_constraints=[MaxTreeSize(n)]) for n in (1, 5)]
        longest = [max(len(s) for s in _samples(_adapted(approach, se), se, 0, 100)) for se in tasks]
        assert longest == [1, 5]
        assert approach.grammar.to_dict() == before

    def test_a_proposed_and_evaluated_sample_is_parsed_once(self, monkeypatch):
        """Unguided, a proposed then evaluated sample is parsed once. (implied)"""
        product = _g("E -> 'X_0' '*' 'X_1' [1.0]")
        se = _ev(required_constraints=[MaxTreeDepth(5)])
        approach = ProGED(product, constrained_sampling=False)  # guided, the grammar parses finished samples too
        state = approach.start(se, seed=0)
        parses = []
        monkeypatch.setattr(expression, "tokens_to_tree", lambda *args: parses.append(args) or tokens_to_tree(*args))
        (candidate,) = approach.ask(se, state)
        se.evaluate_expr(candidate.expr)
        assert (candidate.skip, len(parses)) == (None, 1)

    def test_ask_evaluated_repeat_that_breaks_constraint_is_evaluated_skip(self):
        """A repeat that also breaks a constraint is the skip 'evaluated'. (detail)"""
        se = _ev(required_constraints=[MaxTreeSize(2)])
        se.evaluate_expr(["X_0", "+", "X_0"])
        approach = ProGED(_g("E -> 'X_0' '+' 'X_0' [1.0]"), constrained_sampling=False)
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert candidate.skip == "evaluated"

    def test_ask_failed_derivation_is_not_redrawn(self):
        """A dead end is None, equal to one generate_one attempt. (detail, regression)"""
        grammar = _g("S -> 'X_0' [0.5] | L [0.5]", "L -> 'X_0' '+' 'X_0' [1.0]", start="S")
        limit = MaxTreeSize(2)  # L is chosen as a possible single node, then has no allowed rule
        limit.setup(_lib())
        constrained = copy.deepcopy(grammar)
        constrained.add_constraint(limit)
        np.random.seed(0)
        expected = [constrained.generate_one(max_retries=1) for _ in range(20)]  # the old code redrew
        se = _ev(required_constraints=[MaxTreeSize(2)])
        assert _samples(_adapted(ProGED(grammar), se), se, 0, 20) == expected
        assert None in expected and ["X_0"] in expected  # precondition: both outcomes occur

    @pytest.mark.parametrize("check", ["partial_check", "pre_check"])
    def test_exception_in_a_guiding_check_propagates(self, check):
        """An exception from a guiding constraint's check leaves ask. (detail)"""
        # ValueError, because a grammar that does not fit raises it too: it must not become the warning.
        se = _ev(required_constraints=[_RaisesIn(check)])
        # The expression is unfinished first, then finished.
        approach = _adapted(ProGED(_g("E -> A '+' A [1.0]", "A -> 'X_0' [1.0]")), se)
        state = approach.start(se, seed=0)
        with pytest.raises(ValueError, match="boom"):
            approach.ask(se, state)

    @pytest.mark.parametrize(
        "required_constraints, constrained_sampling, skip",
        [(None, True, None), ([MaxTreeSize(50)], False, "rejected")],
        ids=["no-constraint", "max-tree-size-rejects"],
    )
    def test_ask_proposes_long_samples(self, required_constraints, constrained_sampling, skip):
        """A 51-token sample is proposed, not redrawn; MaxTreeSize(50) rejects it. (regression)"""
        se = _ev(required_constraints=required_constraints)
        approach = _adapted(ProGED(_LONG_GRAMMAR, constrained_sampling=constrained_sampling), se)
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert (list(candidate.expr.tokens), candidate.skip) == (_LONG_EXPR, skip)


class TestRun:
    @pytest.mark.parametrize(
        "budget, stop_reason",
        [
            (Budget(proposed=20), "max_consecutive_skips"),
            (Budget(generated=20), "budget:generated"),
            (Budget(steps=20), "budget:steps"),
        ],
        ids=["proposed", "generated", "steps"],
    )
    def test_repeating_grammar_run_stop_reason(self, budget, stop_reason):
        """Limits on generated and steps count repeats; else the run ends on the skip limit. (clause)"""
        se = _ev(budget=budget, skips=50)
        ProGED(_g("E -> 'X_0' [0.5] | 'X_1' [0.5]")).search(se, seed=0)
        assert (se.stop_reason, se.total_evaluations) == (stop_reason, 2)
        assert budget.proposed is not None or se.skips == {"evaluated": 18}

    @pytest.mark.parametrize("guided, reason", [(False, "rejected"), (True, "not_expression")], ids=["off", "on"])
    def test_rejected_samples_are_never_evaluated(self, guided, reason):
        """Constraint breakers, or dead ends if guided, are skipped, so no model has one. (clause)"""
        se = _ev(budget=5, skips=50, required_constraints=[MaxTreeSize(2)])
        grammar = _g("E -> E '+' 'X_0' [0.5] | 'X_0' '+' 'X_0' [0.5]")
        _adapted(ProGED(grammar, constrained_sampling=guided), se).search(se, seed=0)
        assert (se.stop_reason, se.skips, se.models) == ("max_consecutive_skips", {reason: 50}, [])

    def test_unparseable_sample_is_evaluated_as_invalid(self):
        """An unparseable sample is evaluated once as 'invalid', then a repeat. (detail, regression)"""
        se = _ev(budget=3, skips=50)
        with pytest.warns(UserWarning, match="cannot guide the sampling"):
            _adapted(ProGED(_g("E -> 'X_0' '+' [1.0]")), se).search(se, seed=0)
        assert ([m.status for m in se.models], se.skips) == (["invalid"], {"evaluated": 50})

    def test_grammar_that_never_yields_stops_on_skip_limit(self):
        """A grammar with no derivation ends on max_consecutive_skips. (regression)"""
        se = _ev(budget=10, skips=3)
        # The old code raised a bare Exception. Unguided, because 1000 guided steps take seconds.
        ProGED(_g("E -> E '+' 'X_0' [1.0]"), constrained_sampling=False).search(se, seed=0)
        assert (se.stop_reason, se.skips, se.total_evaluations) == ("max_consecutive_skips", {"not_expression": 3}, 0)

    @pytest.mark.parametrize("among_skips", [False, True], ids=["mid-run", "among-skips"])
    def test_resume_equals_straight_run(self, tmp_path, among_skips):
        """A stopped run resumed with the same grammar equals a straight run. (clause)"""
        path = tmp_path / "run.sqlite"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            first = _resume_session(path, among_skips, interrupt=True)
            assert first.stop_reason == "interrupted"
            first.close()
            _resume_session(path, among_skips, resume=True).close()
            straight = _resume_session(None, among_skips)
        resumed = Results.from_checkpoint(path)[0]
        assert [m.to_dict() for m in resumed.all_models] == [m.to_dict() for m in straight.models]
        assert (resumed.trace(), resumed.skips, resumed.stop_reason) == (
            straight.trace(),
            straight.skips,
            straight.stop_reason,
        )


class TestFromDict:
    @pytest.mark.parametrize("given", [True, False], ids=["grammar", "no-grammar"])
    @pytest.mark.parametrize(
        "rebuild",
        [ProGED.from_dict, lambda d: Approach.from_dict(json.loads(json.dumps(d)))],
        ids=["ProGED.from_dict", "Approach.from_dict-json"],
    )
    def test_from_dict_round_trip_keeps_settings(self, rebuild, given):
        """to_dict then from_dict keeps the settings. (clause, implied)"""
        grammar = _weighted_constrained_grammar() if given else None
        saved = ProGED(grammar, constrained_sampling=False, name="P2").to_dict()
        before = copy.deepcopy(saved)
        rebuilt = rebuild(saved)
        assert saved == before  # the input dict is not mutated
        assert type(rebuilt) is ProGED
        assert (rebuilt.grammar.to_dict() if given else rebuilt.grammar) == (grammar.to_dict() if given else None)
        assert (rebuilt.constrained_sampling, rebuilt.name) == (False, "P2")

    @pytest.mark.parametrize("d", [{"grammar": None}, {}], ids=["none", "missing"])
    def test_from_dict_accepts_missing_or_none_grammar(self, d):
        """Older configs without a key give its default, so guided. (detail)"""
        rebuilt = ProGED.from_dict(d)
        assert (rebuilt.grammar, rebuilt.constrained_sampling, rebuilt.name) == (None, True, "ProGED")

    def test_from_dict_ignores_the_skip_options_of_2_0(self):
        """A config with the removed skip options loads without them. (detail)"""
        # Decided: they are ignored without a warning, also when they were False.
        saved = ProGED(name="P2").to_dict()
        rebuilt = Approach.from_dict({**saved, "skip_evaluated": False, "skip_rejected": False})
        assert rebuilt.to_dict() == saved
