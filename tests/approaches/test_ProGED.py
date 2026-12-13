"""Tests for SRToolkit.approaches.ProGED: constructor, adapt, start, ask, run, from_dict."""

import copy
import json
import signal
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
from SRToolkit.utils.expression_constraints import MaxTokens, MaxTreeDepth
from SRToolkit.utils.expression_tree import tokens_to_tree
from SRToolkit.utils.grammar.constraints import MaxDepth
from SRToolkit.utils.grammar.grammar import Grammar, Rule
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary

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


def _ev(max_evaluations=-1, skips=None, **kwargs):
    settings = kwargs.pop("settings", {})
    if skips is not None:
        settings["max_consecutive_skips"] = skips
    return Evaluator(
        _X,
        _Y,
        symbol_library=_lib(),
        max_evaluations=max_evaluations,
        success_threshold=-1,
        settings=Settings(evaluator=settings),
        **kwargs,
    )


def _no_rule_fits():
    """Only a recursive rule, forbidden from depth 2 on: no derivation can finish."""
    grammar = _g("E -> E '+' 'X_0' [1.0]")
    grammar.add_constraint(MaxDepth(2))
    return grammar


def _samples(approach, se, seed, k):
    """``start`` then ``k`` ``ask`` calls: the proposed token lists (``None`` for a failed derivation)."""
    state = approach.start(se, seed=seed)
    proposals = [approach.ask(se, state)[0] for _ in range(k)]
    return [c if c is None else list(c.expr.tokens) for c in proposals]


class _InterruptOnSecondSkipInARow(Callback):
    """Sends SIGINT once, at the second skip in a row. Rebuilt from a checkpoint, it is unarmed."""

    def __init__(self, armed=False):
        self.armed = armed

    def on_skip(self, event):
        if self.armed and event.skips_in_a_row == 2:
            self.armed = False
            send_signal(signal.SIGINT)


def _resume_session(path, among_skips, interrupt=False, resume=False):
    """A ProGED run on the generic grammar; ``among_skips`` uses a small library that repeats itself
    and a skip limit of 3, so the run ends on skips."""
    lib = SymbolLibrary.from_symbol_list(["+", "*"] if among_skips else ["+", "*", "C"], num_variables=2)
    approach = ProGED()
    approach.adapt(_X, BackgroundKnowledge(lib), ())
    se = Evaluator(
        _X,
        _Y,
        symbol_library=lib,
        max_evaluations=40,
        seed=0,
        success_threshold=-1,
        checkpoint=path,
        resume=resume,
        settings=Settings(evaluator={"max_consecutive_skips": 3}) if among_skips else None,
    )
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

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, (True, True, "ProGED")),
            ({"skip_evaluated": False, "skip_rejected": False, "name": "x"}, (False, False, "x")),
        ],
        ids=["defaults", "custom"],
    )
    def test_constructor_stores_flags_and_name(self, kwargs, expected):
        """The skip flags and the name are stored as given. (clause)"""
        approach = ProGED(**kwargs)
        assert (approach.skip_evaluated, approach.skip_rejected, approach.name) == expected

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
    @pytest.mark.parametrize("given, expected", [(True, "never"), (False, "experiment")], ids=["given", "none"])
    def test_adaptation_scope_depends_on_constructor_grammar(self, given, expected):
        """'never' with a constructor grammar, else 'experiment'. (clause)"""
        approach = ProGED(_products_of("X_0") if given else None)
        assert approach.adaptation_scope == expected


class TestAdapt:
    @pytest.mark.parametrize(
        "reference, expected_grammar",
        [(_products_of("X_1"), _products_of("X_1")), (None, Grammar.from_symbol_library(_lib()))],
        ids=["reference", "symbol-library"],
    )
    def test_adapt_samples_like_the_sampling_grammar(self, reference, expected_grammar):
        """adapt samples from the reference or the generic library grammar. (clause)"""
        required = MaxTokens(1)  # constraints do not shape the sampling grammar (detail)
        required.setup(_lib())
        adapted = ProGED()
        adapted.adapt(
            _X, BackgroundKnowledge(_lib(), constraints=[MaxTokens(1)], reference_grammar=reference), (required,)
        )
        expected = _samples(ProGED(expected_grammar), _ev(), 7, 20)
        assert _samples(adapted, _ev(), 7, 20) == expected
        assert adapted.grammar is None

    def test_adapt_rechooses_grammar_per_task(self):
        """A reused instance samples the grammar of the latest task. (implied, regression)"""
        approach = ProGED()
        approach.adapt(_X, BackgroundKnowledge(_lib(), reference_grammar=_products_of("X_0")), ())
        approach.adapt(_X, BackgroundKnowledge(_lib(), reference_grammar=_products_of("X_1")), ())
        tokens = {t for s in _samples(approach, _ev(), 0, 20) for t in s}
        assert "X_1" in tokens and tokens <= {"X_1", "*"}
        assert approach.adaptation_scope == "experiment"  # adapt once stored the grammar, making it "never"

    def test_adapt_keeps_constructor_grammar(self):
        """adapt does nothing when the constructor got a grammar. (detail)"""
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

    @pytest.mark.parametrize("flag, skip", [(True, "evaluated"), (False, None)], ids=["on", "off"])
    def test_ask_marks_repeat_by_skip_evaluated(self, flag, skip):
        """A repeat is the skip 'evaluated' exactly with skip_evaluated. (clause)"""
        se = _ev()
        se.evaluate_expr(["X_0"])
        approach = ProGED(_g(_ONE_X0), skip_evaluated=flag)
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert candidate.skip == skip
        assert se.skips == {}  # ask only proposes; the step loop counts skips

    @pytest.mark.parametrize("flag, skip", [(True, "rejected"), (False, None)], ids=["on", "off"])
    def test_ask_marks_constraint_breaker_by_skip_rejected(self, flag, skip):
        """A pre-check breaker is the skip 'rejected' iff skip_rejected. (clause)"""
        se = _ev(required_constraints=[MaxTokens(2)])
        approach = ProGED(_g("E -> 'X_0' '+' 'X_0' [1.0]"), skip_rejected=flag)
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert (list(candidate.expr.tokens), candidate.skip) == (["X_0", "+", "X_0"], skip)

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
        approach = ProGED(grammar)
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert (candidate if candidate is None else list(candidate.expr.tokens)) == expected

    def test_ask_samples_follow_rule_weights(self):
        """Rule weights 0.8/0.2 give about 80% X_0 in 500 samples. (clause)"""
        approach = ProGED(_g("E -> 'X_0' [0.8] | 'X_1' [0.2]"), skip_evaluated=False)
        samples = _samples(approach, _ev(), 0, 500)
        # Binomial(500, 0.8): mean 400, sd 8.9; the bounds are about 4.5 sd.
        assert 360 <= samples.count(["X_0"]) <= 440

    def test_a_proposed_and_evaluated_sample_is_parsed_once(self, monkeypatch):
        """A proposed then evaluated sample is parsed once. (implied)"""
        product = _g("E -> 'X_0' '*' 'X_1' [1.0]")
        se = _ev(required_constraints=[MaxTreeDepth(5)])
        approach = ProGED(product)
        state = approach.start(se, seed=0)
        parses = []
        monkeypatch.setattr(expression, "tokens_to_tree", lambda *args: parses.append(args) or tokens_to_tree(*args))
        (candidate,) = approach.ask(se, state)
        se.evaluate_expr(candidate.expr)
        assert (candidate.skip, len(parses)) == (None, 1)

    def test_ask_evaluated_repeat_that_breaks_constraint_is_evaluated_skip(self):
        """A repeat that also breaks a constraint is the skip 'evaluated'. (detail)"""
        se = _ev(required_constraints=[MaxTokens(2)])
        se.evaluate_expr(["X_0", "+", "X_0"])
        approach = ProGED(_g("E -> 'X_0' '+' 'X_0' [1.0]"))
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert candidate.skip == "evaluated"

    def test_ask_failed_derivation_is_not_redrawn(self):
        """A failed derivation is None, equal to one generate_one attempt. (detail, regression)"""
        half_failing = _g("S -> 'X_0' [0.5] | L [0.5]", "L -> L 'X_0' [1.0]", start="S")
        np.random.seed(0)
        expected = [half_failing.generate_one(max_retries=1) for _ in range(20)]  # the old code redrew
        samples = _samples(ProGED(half_failing), _ev(), 0, 20)
        assert samples == expected
        assert None in expected and ["X_0"] in expected  # precondition: both outcomes occur

    @pytest.mark.parametrize(
        "required_constraints, skip",
        [(None, None), ([MaxTokens(50)], "rejected")],
        ids=["no-constraint", "max-tokens-rejects"],
    )
    def test_ask_proposes_long_samples(self, required_constraints, skip):
        """A 51-token sample is proposed, not redrawn; MaxTokens(50) rejects it. (regression)"""
        se = _ev(required_constraints=required_constraints)
        approach = ProGED(_LONG_GRAMMAR)
        (candidate,) = approach.ask(se, approach.start(se, seed=0))
        assert (list(candidate.expr.tokens), candidate.skip) == (_LONG_EXPR, skip)


class TestRun:
    @pytest.mark.parametrize(
        "skip_evaluated, stop_reason, evaluations",
        [(True, "max_consecutive_skips", 2), (False, "max_evaluations", 20)],
        ids=["skip-evaluated", "evaluate-repeats"],
    )
    def test_repeating_grammar_run_stop_reason(self, skip_evaluated, stop_reason, evaluations):
        """Skipped repeats cost no budget; the run ends on the skip limit. (clause)"""
        se = _ev(max_evaluations=20, skips=50)
        ProGED(_g("E -> 'X_0' [0.5] | 'X_1' [0.5]"), skip_evaluated=skip_evaluated).search(se, seed=0)
        assert (se.stop_reason, se.total_evaluations) == (stop_reason, evaluations)

    @pytest.mark.parametrize(
        "skip_rejected, stop_reason, statuses",
        [(True, "max_consecutive_skips", []), (False, "max_evaluations", ["rejected"] * 5)],
        ids=["skip", "evaluate"],
    )
    def test_rejected_samples_in_results_only_without_skip_rejected(self, skip_rejected, stop_reason, statuses):
        """Without skip_rejected, breakers use budget and show as 'rejected'. (clause)"""
        se = _ev(max_evaluations=5, skips=50, required_constraints=[MaxTokens(2)])
        grammar = _g("E -> E '+' 'X_0' [0.5] | 'X_0' '+' 'X_0' [0.5]")
        ProGED(grammar, skip_rejected=skip_rejected).search(se, seed=0)
        assert (se.stop_reason, [m.status for m in se.models]) == (stop_reason, statuses)

    @pytest.mark.parametrize("skip_rejected", [True, False], ids=["skip-rejected", "evaluate-rejected"])
    def test_unparseable_sample_is_evaluated_as_invalid(self, skip_rejected):
        """An unparseable sample is evaluated as 'invalid'. (detail, regression)"""
        se = _ev(max_evaluations=3, skips=50)
        approach = ProGED(_g("E -> 'X_0' '+' [1.0]"), skip_evaluated=False, skip_rejected=skip_rejected)
        approach.search(se, seed=0)
        assert (se.stop_reason, se.total_evaluations, [m.status for m in se.models]) == (
            "max_evaluations",
            3,
            ["invalid"],
        )

    def test_grammar_that_never_yields_stops_on_skip_limit(self):
        """A grammar with no derivation ends on max_consecutive_skips. (regression)"""
        se = _ev(max_evaluations=10, skips=3)
        ProGED(_g("E -> E '+' 'X_0' [1.0]")).search(se, seed=0)  # the old code raised a bare Exception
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
        assert (resumed.trace, resumed.skips, resumed.stop_reason) == (
            list(straight.trace),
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
        """to_dict then from_dict keeps grammar, flags and name. (clause, implied)"""
        grammar = _weighted_constrained_grammar() if given else None
        saved = ProGED(grammar, skip_evaluated=False, skip_rejected=False, name="P2").to_dict()
        before = copy.deepcopy(saved)
        rebuilt = rebuild(saved)
        assert saved == before  # the input dict is not mutated
        assert type(rebuilt) is ProGED
        assert (rebuilt.grammar.to_dict() if given else rebuilt.grammar) == (grammar.to_dict() if given else None)
        assert (rebuilt.skip_evaluated, rebuilt.skip_rejected, rebuilt.name) == (False, False, "P2")

    @pytest.mark.parametrize("d", [{"grammar": None}, {}], ids=["none", "missing"])
    def test_from_dict_accepts_missing_or_none_grammar(self, d):
        """Older configs without a grammar give the defaults. (detail)"""
        rebuilt = ProGED.from_dict(d)
        assert (rebuilt.grammar, rebuilt.skip_evaluated, rebuilt.skip_rejected) == (None, True, True)
