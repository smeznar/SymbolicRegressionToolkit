"""Tests for SRToolkit.approaches.ProGED: how adapt chooses the grammar."""

import copy
import json
import logging
import signal
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pytest
from strategies import send_signal

from SRToolkit.approaches import Approach, ProGED
from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.evaluation import Evaluator
from SRToolkit.evaluation.model_store import ModelStore
from SRToolkit.evaluation.results import Results
from SRToolkit.utils import expression
from SRToolkit.utils.expression_constraints import MaxTokens, MaxTreeDepth
from SRToolkit.utils.expression_tree import tokens_to_tree
from SRToolkit.utils.grammar.constraints import MaxDepth
from SRToolkit.utils.grammar.grammar import Grammar, Rule
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary

_LOGGER = "SRToolkit.dataset.background_knowledge"
_X = np.random.default_rng(0).random((10, 2)) + 0.5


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


def _dataset(reference_grammar=None):
    return Dataset(_X, _lib(), y=_X[:, 0] + _X[:, 1], max_evaluations=5, reference_grammar=reference_grammar)


def _tokens(results):
    return {t for m in results[-1].all_models for t in m.expr}


def test_adapt_uses_reference_grammar(caplog):
    lib = _lib()
    bk = BackgroundKnowledge(lib, constraints=[MaxTokens(1)], reference_grammar=_products_of("X_0"))
    required = MaxTokens(1)
    required.setup(lib)
    approach = ProGED()
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        approach.adapt(_X, bk, (required,))
    se = Evaluator(_X, _X[:, 0], symbol_library=lib, max_evaluations=5, success_threshold=-1)
    approach.search(se, seed=0)
    assert {t for m in se.models for t in m.expr} <= {"X_0", "*"}
    assert any(len(m.expr) > 1 for m in se.models)  # the MaxTokens(1) constraints did not shape the grammar
    assert [r.levelno for r in caplog.records if r.name == _LOGGER] == [logging.INFO]


@pytest.mark.parametrize(
    "second_grammar, check",
    [
        (_products_of("X_1"), lambda tokens: tokens <= {"X_1", "*"}),
        (None, lambda tokens: not tokens <= {"X_0", "*"}),
    ],
    ids=["other-reference-grammar", "generic-grammar"],
)
def test_reused_instance_rechooses_grammar_per_dataset(second_grammar, check):
    # regression: adapt stored the chosen grammar as the constructor grammar, so the scope became
    # "never" and a reused instance kept sampling dataset A's grammar on dataset B.
    approach = ProGED()
    _dataset(_products_of("X_0")).evaluate_approach(approach, initial_seed=0, verbose=False)
    results = _dataset(second_grammar).evaluate_approach(approach, initial_seed=0, verbose=False)
    assert check(_tokens(results))
    assert approach.adaptation_scope == "experiment"
    assert approach.grammar is None
    assert approach.to_dict()["grammar"] is None


def test_constructor_grammar_is_kept():
    approach = ProGED(_products_of("X_0"))
    results = _dataset(_products_of("X_1")).evaluate_approach(approach, initial_seed=0, verbose=False)
    assert _tokens(results) <= {"X_0", "*"}
    assert approach.adaptation_scope == "never"
    # adapt does nothing with a constructor grammar, even if the task has a reference grammar.
    approach.adapt(_X, BackgroundKnowledge(_lib(), reference_grammar=_products_of("X_1")), ())
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), max_evaluations=5, success_threshold=-1)
    approach.search(se, seed=0)
    assert {t for m in se.models for t in m.expr} <= {"X_0", "*"}


_GRAMMAR_STRING = "# start: E\nE -> E '*' 'X_0' [0.5] | 'X_0' [0.5]"
_ONE_OP_LIBRARY = SymbolLibrary.from_symbol_list(["*"], num_variables=1)


# Reason: clause (grammar: a Grammar, a string for from_grammar_string, a SymbolLibrary converted with
# from_symbol_library, or None; the attribute is the constructor's grammar as a Grammar, or None).
@pytest.mark.parametrize(
    "grammar, expected",
    [
        (_weighted_constrained_grammar(), _weighted_constrained_grammar().to_dict()),
        (_GRAMMAR_STRING, Grammar.from_grammar_string(_GRAMMAR_STRING).to_dict()),
        (_ONE_OP_LIBRARY, Grammar.from_symbol_library(_ONE_OP_LIBRARY).to_dict()),
    ],
    ids=["grammar", "grammar-string", "symbol-library"],
)
def test_constructor_stores_grammar_as_grammar(grammar, expected):
    approach = ProGED(grammar)
    assert isinstance(approach.grammar, Grammar)
    assert approach.grammar.to_dict() == expected


# Reason: clause (Attributes name, grammar, skip_evaluated, skip_rejected; the defaults: name "ProGED", grammar None).
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, ("ProGED", None, True, True)),
        ({"grammar": None, "skip_evaluated": False, "skip_rejected": False, "name": "P2"}, ("P2", None, False, False)),
    ],
    ids=["defaults", "custom"],
)
def test_constructor_stores_name_and_skip_flags(kwargs, expected):
    approach = ProGED(**kwargs)
    assert (approach.name, approach.grammar, approach.skip_evaluated, approach.skip_rejected) == expected


# Reason: clause (Raises TypeError if grammar is not a Grammar, str, SymbolLibrary or None).
@pytest.mark.parametrize(
    "grammar",
    [_weighted_constrained_grammar().to_dict(), Rule.from_line("E -> 'X_0'"), 42],
    ids=["grammar-dict", "rule-list", "int"],
)
def test_constructor_rejects_unsupported_grammar_type(grammar):
    with pytest.raises(TypeError, match="grammar"):
        ProGED(grammar)


def test_search_skips_repeats_and_rejected_then_stops():
    grammar = Grammar(Rule.from_line("E -> E '+' 'X_0' [0.3] | 'X_0' [0.7]"), start="E")
    lib = _lib()
    se = Evaluator(
        _X,
        _X[:, 0],
        symbol_library=lib,
        max_evaluations=10,
        success_threshold=-1,
        required_constraints=[MaxTokens(3)],
        settings=Settings(evaluator={"max_consecutive_skips": 50}),
    )
    ProGED(grammar).search(se, seed=0)
    assert se.stop_reason == "max_consecutive_skips"
    assert se.total_evaluations == 2
    assert sorted("".join(m.expr) for m in se.models) == ["X_0", "X_0+X_0"]
    assert all(m.status != "rejected" for m in se.models)


# Reason: clause (grammar: with the evaluator setting canonicalise_constants, samples differing only
# in their labels are one expression, also for the repeat check; off by default): the grammar yields
# C_0*X_0+C_0 and C_1*X_0+C_1.
@pytest.mark.parametrize(
    "canonicalise, exprs",
    [
        (True, [["C_0", "*", "X_0", "+", "C_0"]]),
        (False, [["C_0", "*", "X_0", "+", "C_0"], ["C_1", "*", "X_0", "+", "C_1"]]),
    ],
    ids=["on", "off"],
)
def test_search_canonicalise_constants(canonicalise, exprs):
    grammar = Grammar(
        Rule.from_line("E -> 'C_0' '*' 'X_0' '+' 'C_0' [0.5] | 'C_1' '*' 'X_0' '+' 'C_1' [0.5]"), start="E"
    )
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), max_evaluations=10, success_threshold=-1, settings=Settings(evaluator={"max_consecutive_skips": 20, "canonicalise_constants": canonicalise}))  # fmt: skip
    ProGED(grammar).search(se, seed=0)
    assert se.stop_reason == "max_consecutive_skips"
    assert sorted(m.expr for m in se.models) == exprs


def test_search_spends_budget_on_new_expressions():
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), max_evaluations=20, success_threshold=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ProGED(_lib()).search(se, seed=0)
    assert se.total_evaluations == 20 == len(se.models)


@pytest.mark.parametrize(
    "skip_evaluated, skip_rejected",
    [(False, False), (True, False), (False, True)],
    ids=["no-skipping", "skip-evaluated-only", "skip-rejected-only"],
)
def test_search_skip_flags_are_independent(skip_evaluated, skip_rejected):
    grammar = Grammar(Rule.from_line("E -> E '+' 'X_0' [0.5] | 'X_0' [0.5]"), start="E")
    se = Evaluator(
        _X,
        _X[:, 0],
        symbol_library=_lib(),
        max_evaluations=5,
        success_threshold=-1,
        required_constraints=[MaxTokens(3)],
    )
    approach = ProGED(grammar, skip_evaluated=skip_evaluated, skip_rejected=skip_rejected)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        approach.search(se, seed=2)  # its first 5 samples include a repeat and rejected ones
    assert se.total_evaluations == 5
    assert (len(se.models) == 5) is skip_evaluated  # no repeats exactly when they are skipped
    assert any(m.status == "rejected" for m in se.models) is not skip_rejected
    assert set(se.skips) == {r for r, on in [("evaluated", skip_evaluated), ("rejected", skip_rejected)] if on}


# Reason: clause (from_dict converts the saved grammar back to a Grammar, then works as Approach.from_dict,
# directly or through Approach.from_dict on the JSON form) + implied (the input dict is not mutated).
@pytest.mark.parametrize(
    "rebuild",
    [ProGED.from_dict, lambda d: Approach.from_dict(json.loads(json.dumps(d)))],
    ids=["ProGED.from_dict", "Approach.from_dict-json"],
)
def test_dict_round_trip_keeps_settings(rebuild):
    d = ProGED(_weighted_constrained_grammar(), skip_evaluated=False, skip_rejected=False, name="P2").to_dict()
    saved = copy.deepcopy(d)
    rebuilt = rebuild(d)
    assert type(rebuilt) is ProGED
    assert isinstance(rebuilt.grammar, Grammar)
    assert rebuilt.grammar.to_dict() == _weighted_constrained_grammar().to_dict()
    assert (rebuilt.skip_evaluated, rebuilt.skip_rejected, rebuilt.name) == (False, False, "P2")
    assert d == saved


# Reason: clause (stops after exactly max_consecutive_skips skips, each counted once: as "evaluated" if both
# conditions hold, each with its flag set, otherwise as "rejected"). The grammar only gives X_0; in the
# rejecting cases the user evaluated it (as rejected) before the search.
@pytest.mark.parametrize(
    "rejects, skip_evaluated, expected",
    [
        (False, True, {"evaluated": 3}),
        (True, True, {"evaluated": 3}),
        (True, False, {"rejected": 3}),
    ],
    ids=["repeats", "evaluated-and-rejected", "rejected-skip-evaluated-off"],
)
def test_search_stops_after_exactly_max_consecutive_skips(rejects, skip_evaluated, expected):
    only_x0 = Grammar(Rule.from_line("E -> 'X_0' [1.0]"), start="E")
    constraints = [MaxTokens(0)] if rejects else None
    se = Evaluator(
        _X,
        _X[:, 0],
        symbol_library=_lib(),
        max_evaluations=10,
        success_threshold=-1,
        required_constraints=constraints,
        settings=Settings(evaluator={"max_consecutive_skips": 3}),
    )
    if rejects:
        se.evaluate_expr(["X_0"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ProGED(only_x0, skip_evaluated=skip_evaluated).search(se, seed=0)
    assert se.stop_reason == "max_consecutive_skips"
    assert se.total_evaluations == 1
    assert se.skips == expected


# Reason: clause (ask: one sample per call; a skipped sample is a lookup with its skip reason, which
# the step loop counts, not ask).
def test_ask_proposes_skipped_samples_as_lookups():
    only_x0 = Grammar(Rule.from_line("E -> 'X_0' [1.0]"), start="E")
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), max_evaluations=10, success_threshold=-1)
    approach = ProGED(only_x0)
    state = approach.start(se, seed=0)
    (first,) = approach.ask(se, state)
    assert (list(first.expr.tokens), first.skip) == (["X_0"], None)
    se.evaluate_expr(first.expr)
    (second,) = approach.ask(se, state)
    assert (list(second.expr.tokens), second.skip) == (["X_0"], "evaluated")
    assert (se.skips, se.should_stop) == ({}, False)


# Reason: implied (ask builds one Expression per sample and passes it to get_model, check_constraints
# and the Candidate, so a sample proposed and then evaluated is parsed once).
def test_a_proposed_and_evaluated_sample_is_parsed_once(monkeypatch):
    product = Grammar(Rule.from_line("E -> 'X_0' '*' 'X_1' [1.0]"), start="E")
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), success_threshold=-1, required_constraints=[MaxTreeDepth(5)])
    approach = ProGED(product)
    state = approach.start(se, seed=0)
    parses = []
    monkeypatch.setattr(expression, "tokens_to_tree", lambda *args: parses.append(args) or tokens_to_tree(*args))
    (candidate,) = approach.ask(se, state)
    se.evaluate_expr(candidate.expr)
    assert (candidate.skip, len(parses)) == (None, 1)


def test_search_is_reproducible_with_a_seed():
    def run():
        se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), max_evaluations=15, success_threshold=-1)
        ProGED(_lib()).search(se, seed=5)
        return ["".join(m.expr) for m in se.models]

    assert run() == run()


# Reason: boundary (a saved grammar of None, or no grammar key: missing keys take the constructor defaults,
# as in Approach.from_dict), giving an approach that adapts per experiment.
@pytest.mark.parametrize("d", [{"grammar": None}, {}], ids=["grammar-none", "no-grammar-key"])
def test_from_dict_defaults_for_older_configs(d):
    a = ProGED.from_dict(d)
    assert (a.name, a.grammar, a.skip_evaluated, a.skip_rejected) == ("ProGED", None, True, True)
    assert a.adaptation_scope == "experiment"


def test_start_without_grammar_or_adapt_raises():
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib())
    with pytest.raises(RuntimeError, match="adapt"):
        ProGED().start(se, seed=0)


# Reason: regression + clause (start: "seed ... None to leave NumPy's global random state as it is";
# "Seed NumPy's global random state"; returns None). The old start called np.random.seed(seed) for
# every seed, so seed=None reseeded from entropy. Oracle: the draws right after np.random.seed(ref).
@pytest.mark.parametrize(
    "seed, reference_seed",
    [(None, 123), (7, 7)],
    ids=["seed-none-leaves-state", "seed-sets-state"],
)
def test_start_seeds_or_leaves_global_random_state(seed, reference_seed):
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib())
    np.random.seed(reference_seed)
    expected = np.random.random(3)
    np.random.seed(123)
    assert ProGED(_products_of("X_0")).start(se, seed=seed) is None
    np.testing.assert_array_equal(np.random.random(3), expected)


# Reason: regression + clause (ask: "Each call makes one derivation attempt ([generate_one]) ... there is
# no redraw"). S yields X_0 or the never-ending L, each with p = 0.5. Oracle: from the same seed, 20 calls of
# generate_one(max_retries=1), the single attempt the docstring names. Any redraw (the old code, or more
# retries) gives fewer Nones and consumes the random state differently.
def test_ask_failed_derivation_is_none_not_redrawn():
    half_failing = Grammar(Rule.from_line("S -> 'X_0' [0.5] | L [0.5]") + Rule.from_line("L -> L 'X_0' [1.0]"), "S")
    np.random.seed(0)
    expected = [half_failing.generate_one(max_retries=1) for _ in range(20)]
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), max_evaluations=10, success_threshold=-1)
    approach = ProGED(half_failing)
    state = approach.start(se, seed=0)
    proposals = [approach.ask(se, state)[0] for _ in range(20)]
    assert [c if c is None else list(c.expr.tokens) for c in proposals] == expected
    assert {c.skip for c in proposals if c is not None} == {None}
    assert None in expected and ["X_0"] in expected  # precondition: both outcomes occur


# Reason: regression + clause (ask: "A run that finds only skips, e.g. with a grammar that never yields an
# expression, is stopped by the evaluator's max_consecutive_skips"; None counts as "not_expression").
# The old code raised a bare Exception after 100 failed derivations in a row.
def test_search_with_grammar_that_never_yields_stops_on_skip_limit():
    never_ends = Grammar(Rule.from_line("E -> E '+' 'X_0' [1.0]"), start="E")
    se = Evaluator(
        _X,
        _X[:, 0],
        symbol_library=_lib(),
        max_evaluations=10,
        success_threshold=-1,
        settings=Settings(evaluator={"max_consecutive_skips": 3}),
    )
    ProGED(never_ends).search(se, seed=0)
    assert se.stop_reason == "max_consecutive_skips"
    assert se.skips == {"not_expression": 3}
    assert se.total_evaluations == 0


_LONG_EXPR = ["X_0", "+"] * 25 + ["X_0"]  # 51 tokens
_LONG_GRAMMAR = Grammar(Rule.from_line("E -> " + " ".join(f"'{t}'" for t in _LONG_EXPR)), start="E")


# Reason: regression + clause (grammar: "Sample length is not limited by ProGED: a MaxTokens among the
# evaluator's required constraints rejects long samples"). The old code silently redrew every sample over
# 50 tokens, so this grammar's only sample was never proposed (and the search raised after 100 redraws).
@pytest.mark.parametrize(
    "required_constraints, skip",
    [(None, None), ([MaxTokens(50)], "rejected")],
    ids=["no-constraint", "max-tokens-rejects"],
)
def test_ask_proposes_long_samples(required_constraints, skip):
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), success_threshold=-1, required_constraints=required_constraints)
    approach = ProGED(_LONG_GRAMMAR)
    (candidate,) = approach.ask(se, approach.start(se, seed=0))
    assert (list(candidate.expr.tokens), candidate.skip) == (_LONG_EXPR, skip)


def _branches(copies, depth):
    """A grammar whose only derivation takes exactly ``1 + copies * depth`` rule applications: S joins
    ``copies`` chains C0 -> C1 -> ... -> 'X_0' of ``depth`` rules with '+'. Several shallow chains instead of
    one deep chain, because a derivation tree a few hundred levels deep can hit Python's recursion limit."""
    rules = Rule.from_line("S -> " + " '+' ".join(["C0"] * copies))
    rules += [r for i in range(depth - 1) for r in Rule.from_line(f"C{i} -> C{i + 1}")]
    return Grammar(rules + Rule.from_line(f"C{depth - 1} -> 'X_0'"), start="S")


# Reason: boundary (ask: a derivation attempt fails after "more than 1000 rule applications").
# 1 + 9 * 111 = 1000 applications give X_0 + ... + X_0 (9 terms); 1 + 10 * 100 = 1001 fail.
@pytest.mark.parametrize(
    "copies, depth, expr",
    [(9, 111, ["X_0", "+"] * 8 + ["X_0"]), (10, 100, None)],
    ids=["1000-steps", "1001-steps"],
)
def test_ask_derivation_step_limit_is_1000(copies, depth, expr):
    se = Evaluator(_X, _X[:, 0], symbol_library=_lib(), success_threshold=-1)
    approach = ProGED(_branches(copies, depth))
    (candidate,) = approach.ask(se, approach.start(se, seed=0))
    assert (candidate if candidate is None else list(candidate.expr.tokens)) == expr


# Acceptance: 2N calls straight == N calls, interrupt, resume to 2N
_SESSION = textwrap.dedent(
    """
    import sys

    import numpy as np

    sys.path.insert(0, sys.argv[1])
    from strategies import SignalAfter

    from SRToolkit.approaches import ProGED
    from SRToolkit.dataset.background_knowledge import BackgroundKnowledge
    from SRToolkit.evaluation.evaluator import Evaluator
    from SRToolkit.utils.symbol_library import SymbolLibrary


    def session(checkpoint=None, resume=False, signal_after=None):
        X = np.random.default_rng(0).random((10, 2)) + 0.5
        lib = SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)
        approach = ProGED()  # a fresh object each session
        approach.adapt(X, BackgroundKnowledge(lib), ())
        se = Evaluator(X, X[:, 0] + X[:, 1], symbol_library=lib, max_evaluations=40, seed=0,
                          success_threshold=-1, checkpoint=checkpoint, resume=resume)
        if signal_after is not None:
            se.register_callbacks(SignalAfter(signal_after))
        with se.stop_on_signals():
            approach.run(se, seed=0)
        return se


    if __name__ == "__main__":
        se = session(sys.argv[2], resume=sys.argv[3] == "resume", signal_after=int(sys.argv[4]) or None)
        se.close()
    """
)


def _session(checkpoint=None, resume=False, signal_after=None):
    namespace = {"__name__": "session"}
    exec(_SESSION, namespace)
    return namespace["session"](checkpoint, resume, signal_after)


def _run_session(script, path, mode, signal_after):
    tests_dir = str(Path(__file__).resolve().parents[1])
    done = subprocess.run(
        [sys.executable, str(script), tests_dir, str(path), mode, str(signal_after)], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "fresh_process", [False, pytest.param(True, marks=pytest.mark.slow)], ids=["same-process", "fresh-process"]
)
def test_proged_resume_equals_straight_run(tmp_path, fresh_process):
    """An interrupted then resumed ProGED run equals a straight run. (implied)"""
    path = tmp_path / "run.sqlite"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if fresh_process:
            script = tmp_path / "session.py"
            script.write_text(_SESSION)
            _run_session(script, path, "new", 20)
            assert len(Results.from_checkpoint(path)[0].trace) == 20  # interrupted at N
            _run_session(script, path, "resume", 0)
        else:
            first = _session(path, signal_after=20)
            assert len(first.trace) == 20
            first.close()
            _session(path, resume=True).close()
        straight = _session()
    resumed = Results.from_checkpoint(path)[0]
    assert [m.to_dict() for m in resumed.all_models] == [m.to_dict() for m in straight.models]
    assert resumed.trace == list(straight.trace)
    assert resumed.skips == straight.skips


def _proged_session(path=None, resume=False, signal_on_skip=False):
    # ProGED on a small grammar that repeats itself, so samples are skipped as already evaluated.
    X = np.random.default_rng(0).random((10, 2)) + 0.5
    lib = SymbolLibrary.from_symbol_list(["+", "*"], num_variables=2)
    approach = ProGED()
    approach.adapt(X, BackgroundKnowledge(lib), ())
    se = Evaluator(
        X,
        X[:, 0] + X[:, 1],
        symbol_library=lib,
        max_evaluations=40,
        seed=0,
        success_threshold=-1,
        checkpoint=path,
        resume=resume,
        # A small skip limit, so it decides where the run ends.
        settings=Settings(evaluator={"max_consecutive_skips": 3}),
    )
    if signal_on_skip:  # interrupt in the step of the second skip in a row, one before the limit
        get_model = se.get_model

        def lookup(*args, **kwargs):
            model = get_model(*args, **kwargs)
            if model is not None and se._skips_in_a_row == 1 and not se._interrupted:
                send_signal(signal.SIGINT)
            return model

        se.get_model = lookup
    with se.stop_on_signals():
        approach.run(se, seed=0)
    return se


def test_proged_interrupted_among_skips_resumes_as_straight_run(tmp_path):
    """A ProGED run interrupted among skips resumes as a straight run. (implied)"""
    path = tmp_path / "run.sqlite"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        first = _proged_session(path, signal_on_skip=True)
        assert first.stop_reason == "interrupted"
        first.close()
        assert ModelStore(path, "read").get_header("snapshot_skips")["in_a_row"] == 2  # one before the limit
        _proged_session(path, resume=True).close()
        straight = _proged_session()
    assert straight.stop_reason == "max_consecutive_skips"
    resumed = Results.from_checkpoint(path)[0]
    assert [m.to_dict() for m in resumed.all_models] == [m.to_dict() for m in straight.models]
    assert resumed.trace == list(straight.trace)
    assert resumed.skips == straight.skips
