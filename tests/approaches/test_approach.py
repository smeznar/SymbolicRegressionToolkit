"""Tests for SRToolkit.approaches.approach: Candidate, the step loop, run/resume and config saving."""

import contextlib
import copy
import itertools
import json
import pickle
import random
import signal
import threading
import warnings

import numpy as np
import pytest
from strategies import SignalAfter, SteppedApproach

import SRToolkit.approaches as approaches_package
from SRToolkit.approaches import ProGED
from SRToolkit.approaches.approach import Approach, Candidate, SinglePassApproach, check_dependencies
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.evaluation import model_store
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.evaluation.model_store import ModelStore
from SRToolkit.evaluation.results import Results
from SRToolkit.experiments import ExperimentGrid
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_constraints import MaxConstants
from SRToolkit.utils.free_constants import Constant, uniform_default
from SRToolkit.utils.serialization import from_json_safe, to_json_safe
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary

_X = np.array([[1.0], [2.0], [3.0]])
_Y = 2 * _X[:, 0]
_SPEC = Constant(label="C_0", bounds=(0.0, 10.0))


def _se(checkpoint=None, **kwargs):
    args = dict(seed=0, success_threshold=-1)
    args.update(kwargs)
    return Evaluator(_X, _Y, checkpoint=checkpoint, **args)


_A = ["X_0"]
_B = ["X_0", "*", "X_0"]
_C = ["X_0", "+", "X_0"]
_D = ["X_0", "*", "X_0", "*", "X_0"]
_E = ["X_0", "+", "X_0", "+", "X_0"]
_F = ["X_0", "*", "X_0", "+", "X_0"]


def _snapshot_state(path):
    """The unpickled state of the checkpoint's snapshot, or None if it has none."""
    snapshot = ModelStore(path, "read").snapshot
    return None if snapshot is None else pickle.loads(snapshot.state)


def _skip_se(limit):
    return _se(settings=Settings(evaluator={"max_consecutive_skips": limit}))


class _Script(Approach):
    """Proposes ``steps`` in turn, then nothing; logs (call, id(state)), seeds, evaluators, tells and the asks
    count each ask sees. ``fail_at_tell``: the tell (from 1) that raises; ``ask_skip``: a reason
    counted with count_skip in every ask."""

    def __init__(self, steps=(), fail_at_tell=None, ask_skip=None, name="script"):
        super().__init__(name)
        self.steps = list(steps)
        self.fail_at_tell = fail_at_tell
        self.ask_skip = ask_skip
        self.log, self.seeds, self.told, self.asks_seen, self.evaluators = [], [], [], [], []

    def start(self, evaluator, seed=None):
        self.seeds.append(seed)
        self.evaluators.append(evaluator)
        state = {"asks": 0}
        self.log.append(("start", id(state)))
        return state

    def ask(self, evaluator, state):
        self.log.append(("ask", id(state)))
        self.asks_seen.append(state["asks"])
        if self.ask_skip is not None:
            evaluator.count_skip(self.ask_skip)
        state["asks"] += 1
        return self.steps[state["asks"] - 1] if state["asks"] <= len(self.steps) else []

    def tell(self, evaluator, state, candidates, results):
        self.evaluators.append(evaluator)
        self.log.append(("tell", id(state)))
        self.told.append((list(candidates), list(results)))
        if len(self.told) == self.fail_at_tell:
            raise RuntimeError("boom")

    def dump_search_state(self, state):
        self.log.append(("dump", id(state)))
        return super().dump_search_state(state)


class _OwnSearch(Approach):
    """Overrides search only: records the seed, evaluates X_0, then stops with ``reason`` if set."""

    def __init__(self, reason=None, name="own-search"):
        super().__init__(name)
        self.reason = reason
        self.seeds = []

    def search(self, evaluator, seed=None):
        self.seeds.append(seed)
        evaluator.evaluate_expr(_A)
        if self.reason is not None:
            evaluator.stop(self.reason)


class _AskOnce(Approach):
    """One step evaluating X_0, then an empty ask (after stop(reason) if set); no tell."""

    def __init__(self, reason=None, name="ask-once"):
        super().__init__(name)
        self.reason = reason

    def start(self, evaluator, seed=None):
        return {"asks": 0}

    def ask(self, evaluator, state):
        state["asks"] += 1
        if state["asks"] == 1:
            return [_A]
        if self.reason is not None:
            evaluator.stop(self.reason)
        return []


class _Propose(SinglePassApproach):
    """Returns ``candidates`` and logs the arguments of propose."""

    def __init__(self, candidates=(), name="propose"):
        super().__init__(name)
        self.candidates = candidates
        self._log = []

    def propose(self, X, y, seed=None):
        self._log.append((X.copy(), y.copy(), seed))
        X[:], y[:] = 0, 0  # must not reach the evaluator
        return list(self.candidates)


class _Hyper(Approach):
    def __init__(self, alpha=1, bounds=(0,), *args, name="hyper", **kwargs):
        super().__init__(name)
        self.alpha = alpha
        self.bounds = bounds


class _Saveable:
    def to_dict(self):
        return {"k": 1}


class _NoAttribute(Approach):
    def __init__(self, depth=3):
        super().__init__("no-attribute")


class _NoName(Approach):
    def __init__(self, k=1):
        super().__init__("fixed")
        self.k = k


class _NeedsDepth(Approach):
    def __init__(self, depth, name="needs-depth"):
        super().__init__(name)
        self.depth = depth


class _Overriding(_Hyper):
    received = None
    returned = None

    @classmethod
    def from_dict(cls, d):
        cls.received = d
        cls.returned = super().from_dict(d)
        return cls.returned


class TestCheckDependencies:
    @pytest.mark.parametrize("modules", [[], ["json", "numpy"]], ids=["empty", "stdlib-and-numpy"])
    def test_passes_for_installed_modules(self, modules):
        """No error when every module is found. (clause, boundary)"""
        assert check_dependencies(modules=modules) is None

    @pytest.mark.parametrize(
        "kwargs, hint",
        [({}, "pip install 'symbolic-regression-toolkit[approaches]'"), ({"extra": "x"}, "[x]'")],
        ids=["default-extra", "custom-extra"],
    )
    def test_lists_every_missing_module(self, kwargs, hint):
        """One ImportError lists all missing modules, with the pip hint. (clause)"""
        with pytest.raises(ImportError) as info:
            check_dependencies(modules=["numpy", "srtk_no_a", "srtk_no_b.sub"], **kwargs)
        message = str(info.value)
        assert "srtk_no_a" in message and "srtk_no_b.sub" in message  # a missing parent counts too
        assert "numpy" not in message
        assert hint in message

    def test_is_exported(self):
        """check_dependencies is exported for bundle authors. (implied)"""
        assert approaches_package.check_dependencies is check_dependencies


class TestCandidate:
    @pytest.mark.parametrize("skip", ["", True, 3, b"dup"], ids=["empty", "bool", "int", "bytes"])
    def test_skip_must_be_a_non_empty_str(self, skip):
        """A skip that is not a non-empty str raises ValueError. (clause)"""
        with pytest.raises(ValueError, match="skip"):
            Candidate(_A, skip=skip)

    @pytest.mark.parametrize(
        "expr, kwargs, match",
        [
            (["C"], {"fixed": True}, "needs values"),
            (["C"], {"values": [np.nan]}, "finite"),
            (["C"], {"values": [-np.inf]}, "finite"),
            (Expression(["C_0"], free_constants=[_SPEC]), {"values": [1.0]}, "not both"),
        ],
        ids=["fixed-alone", "nan", "inf", "specs-and-values"],
    )
    def test_bad_values_raise(self, expr, kwargs, match):
        """Values that cannot be used raise when the candidate is made. (clause)"""
        with pytest.raises(ValueError, match=match):
            Candidate(expr, **kwargs)


class TestToDict:
    def test_saves_name_class_and_parameters(self):
        """Keys: name, approach_class and each named parameter. (clause)"""
        d = _Hyper(3, (1, 2), "positional", name="p", other=1).to_dict()
        assert set(d) == {"name", "approach_class", "alpha", "bounds"}
        assert (d["name"], d["approach_class"], d["alpha"]) == ("p", f"{__name__}._Hyper", 3)
        json.dumps(d)
        assert type(from_json_safe(d["bounds"])) is tuple and from_json_safe(d["bounds"]) == (1, 2)

    def test_saves_objects_by_their_to_dict(self):
        """A value with a to_dict method is saved as its to_dict(). (clause)"""
        assert _Hyper(alpha=_Saveable()).to_dict()["alpha"] == {"k": 1}

    @pytest.mark.parametrize(
        "make, exc, match",
        [
            (_NoAttribute, AttributeError, "depth"),
            (lambda: _Hyper(alpha=object()), TypeError, r"_Hyper\['alpha'\]"),
            # Decision: a class (even one with a to_dict attribute) is not saveable.
            (lambda: _Hyper(alpha=_Saveable), TypeError, "alpha"),
        ],
        ids=["unstored", "unsaveable", "class-value"],
    )
    def test_errors_name_the_parameter(self, make, exc, match):
        """Unstored parameter or unsaveable value raises, naming it. (clause)"""
        with pytest.raises(exc, match=match):
            make().to_dict()

    def test_saveable_objects_in_a_container_raise_with_override_hint(self):
        """to_dict objects inside a list are not converted: TypeError. (detail)"""
        # Decision: only top-level to_dict objects are converted; the error names the
        # parameter and tells the user to override to_dict().
        with pytest.raises(TypeError, match=r"(?s)alpha.*override to_dict\(\)"):
            _Hyper(alpha=[_Saveable(), _Saveable()]).to_dict()


class _Adapting(Approach):
    """Records each adapt call; ``scope`` overrides adaptation_scope unless None."""

    def __init__(self, scope=None, name="adapting"):
        super().__init__(name)
        self.scope = scope
        self.adapted = []

    @property
    def adaptation_scope(self):
        return super().adaptation_scope if self.scope is None else self.scope

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        self.adapted.append((np.array(X), background_knowledge, tuple(required_constraints)))

    def search(self, evaluator, seed=None):
        evaluator.evaluate_expr(_A)


_X2 = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 7.0]])


def _dataset(**kwargs):
    lib = SymbolLibrary.from_symbol_list(["+", "*", "C"], num_variables=2)
    return Dataset(_X2, lib, y=_X2[:, 0] + _X2[:, 1], seed=0, budget=2, **kwargs)


class TestAdaptationScope:
    @pytest.mark.parametrize(
        "scope, calls", [(None, 0), ("once", 1), ("experiment", 2)], ids=["never", "once", "experiment"]
    )
    def test_scope_sets_how_often_adapt_runs(self, scope, calls):
        """Default never; once: before the first experiment; else each. (clause)"""
        approach = _Adapting(scope)
        _dataset().evaluate_approach(approach, num_experiments=2, verbose=False)
        assert _Adapting().adaptation_scope == "never"
        assert len(approach.adapted) == calls

    def test_unknown_scope_raises_before_any_adapt(self):
        """An unknown scope raises ValueError naming it, before adapt. (clause)"""
        approach = _Adapting("Once")
        with pytest.raises(ValueError, match=r"_Adapting.*'Once'.*'never', 'once', 'experiment'"):
            _dataset().evaluate_approach(approach, num_experiments=2, verbose=False)
        assert approach.adapted == []

    def test_adapt_receives_inputs_knowledge_and_constraints(self):
        """adapt gets X, the background knowledge and required constraints. (clause)"""
        ds, approach = _dataset(required_constraints=[MaxConstants(2)]), _Adapting("once")
        ds.evaluate_approach(approach, verbose=False)
        [(X, knowledge, constraints)] = approach.adapted
        np.testing.assert_array_equal(X, _X2)
        assert knowledge.to_dict() == ds.background_knowledge.to_dict()
        assert constraints == tuple(ds.required_constraints) and len(constraints) >= 1


class TestStepLoop:
    def test_default_search_runs_the_step_loop(self):
        """search: start(seed), then ask, evaluate in order, tell. (clause)"""
        se, approach = _se(), _Script([[_A], [_B]])
        approach.search(se, seed=5)
        assert (approach.seeds, se.total_evaluations) == ([5], 2)
        assert [c for c, _ in approach.told] == [[_A], [_B]]
        assert [[m.expr for m in r] for _, r in approach.told] == [[_A], [_B]]

    def test_accepts_tokens_expressions_and_candidates(self):
        """Token lists, Expressions and Candidates are all evaluated. (clause)"""
        se, approach = (
            _se(),
            _Script([[_A, Expression(_C), Candidate(Expression(["C_0", "*", "X_0"], free_constants=[_SPEC]))]]),
        )
        approach.search(se, seed=0)
        [(_, results)] = approach.told
        assert se.total_evaluations == 3
        assert [m.expr for m in results] == [_A, _C, ["C_0", "*", "X_0"]]
        assert [m.free_constants for m in results] == [None, None, (_SPEC,)]  # a Candidate carries its specs

    def test_passes_one_state_object_in_order(self, tmp_path):
        """One state object reaches start/ask/tell/dump, in loop order. (clause)"""
        se = _se(tmp_path / "run.sqlite", snapshot_interval=None)
        approach = _Script([[_A], [_B]])
        approach.run(se, seed=0)
        assert [name for name, _ in approach.log] == ["start", "dump", "ask", "tell", "ask", "tell", "ask", "dump"]
        assert len({state_id for _, state_id in approach.log}) == 1
        assert approach.evaluators == [se, se, se]  # start and each tell get the run's evaluator

    @pytest.mark.parametrize(
        "reason, expected", [(None, "returned"), ("exhausted", "exhausted")], ids=["plain", "with-reason"]
    )
    def test_empty_ask_ends_the_search(self, reason, expected):
        """An empty ask ends the search; a stop(reason) before it is kept. (clause)"""
        se = _se()
        _AskOnce(reason).run(se, seed=0)
        assert (se.total_evaluations, se.stop_reason) == (1, expected)

    def test_stop_mid_step_tells_only_the_handled_prefix(self):
        """A step cut by a stop tells only the handled candidates. (clause)"""
        se, approach = _se(budget=3), _Script([[_A, _B], [_C, _D]])
        approach.search(se, seed=0)
        [_, (candidates, results)] = approach.told
        assert (candidates, [m.expr for m in results]) == ([_C], [_C])

    def test_skips_and_none_spend_no_budget(self):
        """Skips get their earlier model or None, None entries None. (clause)"""
        se = _se()
        approach = _Script([[None, _A, Candidate(_A, skip="dup"), Candidate(_B, skip="rejected")]])
        approach.search(se, seed=0)
        [(_, [none, model, again, never])] = approach.told
        assert (se.total_evaluations, model.expr, again, never, none) == (1, _A, model, None, None)
        assert se.skips == {"dup": 1, "rejected": 1, "not_expression": 1}

    def test_step_loop_records_steps_and_skipped_models(self):
        """The history has each candidate's step and model; only a cut step has no time. (clause)"""
        se = _se(budget=3)
        _Script([[_A, None, Candidate(_A, skip="dup")], [_B], [_A, _C]]).search(se, seed=0)
        history = se.history
        assert history.step.tolist() == [1, 1, 1, 2, 3]
        assert (history.idx.tolist(), history.skip.tolist()) == ([0, -1, 0, 1, 0], [-1, 0, 1, -1, -1])
        assert np.isfinite(history.step_times).tolist() == [True, True, False]

    @pytest.mark.parametrize(
        "step, evaluations, told, stop_reason",
        [
            ([Candidate(_A, skip="s"), Candidate(_B, skip="s"), _A], 0, 2, "max_consecutive_skips"),
            ([Candidate(_A, skip="s"), _A, Candidate(_A, skip="s"), _B], 2, 4, "returned"),
        ],
        ids=["stops", "reset-by-evaluation"],
    )
    def test_consecutive_skips_stop_the_run_in_order(self, step, evaluations, told, stop_reason):
        """max_consecutive_skips in a row stop the run; evaluation resets. (clause)"""
        se, approach = _skip_se(2), _Script([step])
        approach.run(se, seed=0)
        assert (se.total_evaluations, len(approach.told[0][0]), se.stop_reason) == (evaluations, told, stop_reason)

    @pytest.mark.parametrize(
        "checkpoint, raises, evaluations",
        [(True, pytest.raises(TypeError, match="pickle"), 0), (False, contextlib.nullcontext(), 1)],
        ids=["checkpoint", "none"],
    )
    def test_unpicklable_state_fails_first_only_with_checkpoint(self, tmp_path, checkpoint, raises, evaluations):
        """An unpicklable state fails before any evaluation iff checkpointed. (clause)"""

        class _Locked(_Script):
            def start(self, evaluator, seed=None):
                return {"asks": 0, "lock": threading.Lock()}

        se = _se(tmp_path / "run.sqlite" if checkpoint else None)
        with raises:
            _Locked([[_A]]).run(se, seed=0)
        assert se.total_evaluations == evaluations

    @pytest.mark.parametrize(
        "steps, budget, fail_at_tell, raises, expected",
        [
            ([[_A, _B], [_C, _D], [_E, _F]], 4, None, contextlib.nullcontext(), {"asks": 2}),
            ([[_A, _B], [_C, _D], [_E, _F]], 3, None, contextlib.nullcontext(), None),
            ([[_A, _B], [_C, _D], [_E, _F]], 10, 1, pytest.raises(RuntimeError, match="boom"), None),
            # boundary: an empty first ask still counts as a step (stepped is set before ask)
            ((), 10, None, contextlib.nullcontext(), {"asks": 1}),
        ],
        ids=["complete", "cut", "exception", "empty-first-ask"],
    )
    def test_final_snapshot_only_after_a_complete_step(self, tmp_path, steps, budget, fail_at_tell, raises, expected):
        """A final snapshot only after a complete step, not cut or raised. (clause, boundary)"""
        path = tmp_path / "run.sqlite"
        se = _se(path, budget=budget, snapshot_interval=None)
        with raises:
            _Script(steps, fail_at_tell=fail_at_tell).run(se, seed=0)
        se.close()
        assert _snapshot_state(path) == expected

    def test_due_snapshot_is_taken_between_steps(self, tmp_path, monkeypatch):
        """A due snapshot holds the state between two steps. (clause)"""
        monkeypatch.setattr(model_store.time, "monotonic", itertools.count(step=100.0).__next__)  # always due
        path = tmp_path / "run.sqlite"
        se = _se(path, snapshot_interval=1.0)
        with pytest.raises(RuntimeError, match="boom"):
            _Script([[_A, _B], [_C, _D]], fail_at_tell=2).run(se, seed=0)
        se.close()
        assert _snapshot_state(path) == {"asks": 1}

    def test_interrupt_in_step_completes_step_and_snapshots(self, tmp_path):
        """An interrupt lets the step finish, then snapshots. (clause)"""
        path = tmp_path / "run.sqlite"
        se, approach = _se(path, snapshot_interval=None), _Script([[_A, _B], [_C, _D]])
        se.register_callbacks(SignalAfter(1))
        with se.stop_on_signals():
            approach.run(se, seed=0)
        outcome = (se.stop_reason, se.total_evaluations, [len(c) for c, _ in approach.told])
        se.close()
        assert outcome == ("interrupted", 2, [2])
        assert _snapshot_state(path) == {"asks": 1}

    def test_session_without_steps_keeps_the_snapshot(self, tmp_path, monkeypatch):
        """A finished run resumed runs no step and keeps its snapshot. (detail)"""
        # Decision: no final snapshot in a session where should_stop was already true.
        # Regression: the old snapshot state was once saved with a newer call count.
        monkeypatch.setattr(model_store.time, "monotonic", itertools.count(step=100.0).__next__)  # always due
        path = tmp_path / "run.sqlite"
        se = _se(path, budget=3, snapshot_interval=1.0)
        _Script([[_A, _B], [_C, _D]]).run(se, seed=0)  # snapshot after step 1, step 2 cut
        se.close()
        before = ModelStore(path, "read").snapshot
        se = _se(path, resume=True, budget=3, snapshot_interval=1.0)
        _Script([[_E]]).run(se, seed=0)
        se.close()
        after = ModelStore(path, "read").snapshot
        assert (before.num_calls, pickle.loads(before.state)) == (2, {"asks": 1})
        assert (after.num_calls, after.state) == (before.num_calls, before.state)

    def test_count_skip_in_ask_can_stop_before_the_step(self):
        """count_skip in ask can stop the run before the step; tell gets []. (detail)"""
        # Decision: ask's count_skip counts before the candidates; tell may get two empty lists.
        se, approach = _skip_se(1), _Script([[_A]], ask_skip="x")
        approach.run(se, seed=0)
        assert (se.total_evaluations, se.stop_reason, approach.told) == (0, "max_consecutive_skips", [([], [])])


class _Bare(Approach):  # neither search nor the step interface
    def __init__(self):
        super().__init__("bare")


class _ScriptNoStart(_Script):
    start = Approach.start


class TestUnimplementedMethods:
    @pytest.mark.parametrize(
        "make, match",
        [(_Bare, r"_Bare.*search"), (_ScriptNoStart, r"_ScriptNoStart.*start")],
        ids=["no-search", "no-start"],
    )
    def test_search_raises_without_search_or_start(self, make, match):
        """No search/ask, or ask without start: raises naming the class. (clause)"""
        with pytest.raises(NotImplementedError, match=match):
            make().search(_se(), seed=0)

    @pytest.mark.parametrize(
        "call, method",
        [
            (lambda a, p: a.start(_se(), 0), "start"),
            (lambda a, p: a.ask(_se(), None), "ask"),
            (lambda a, p: a.save_adapted_state(str(p)), "save_adapted_state"),
            (lambda a, p: a.load_adapted_state(str(p)), "load_adapted_state"),
        ],
        ids=["start", "ask", "save", "load"],
    )
    def test_defaults_raise_naming_class_and_method(self, tmp_path, call, method):
        """Unoverridden defaults raise, naming the class and method. (clause)"""
        with pytest.raises(NotImplementedError) as info:
            call(_OwnSearch(), tmp_path / "state")
        assert "_OwnSearch" in str(info.value) and method in str(info.value)


class TestSupportsSteps:
    @pytest.mark.parametrize(
        "approach, expected",
        [(_Script(), True), (_OwnSearch(), False), (ProGED(), True), (_Propose(), False)],
        ids=["stepped", "search-only", "ProGED", "single-pass"],
    )
    def test_true_iff_ask_is_overridden(self, approach, expected):
        """supports_steps is True exactly when ask is overridden. (clause)"""
        assert approach.supports_steps is expected


def _interrupted_run(path, signal_after, approach=None, **kwargs):
    """A checkpointed run of ``approach`` (default SteppedApproach) interrupted at evaluation
    ``signal_after``, closed."""
    se = _se(path, **kwargs)
    se.register_callbacks(SignalAfter(signal_after))
    with se.stop_on_signals():
        (approach or SteppedApproach()).run(se, seed=0)
    se.close()


class _ResumeProbe(_Script):
    """Flags calls of start and search."""

    started = searched = False

    def start(self, evaluator, seed=None):
        self.started = True
        return super().start(evaluator, seed)

    def search(self, evaluator, seed=None):
        self.searched = True
        return super().search(evaluator, seed)


class _DisturbingLoad(SteppedApproach):
    """load_search_state draws from the global random generators."""

    def load_search_state(self, data):
        random.random()
        np.random.random()
        return super().load_search_state(data)


class _FailingLoad(_Script):
    def load_search_state(self, data):
        raise RuntimeError("bad state")


class _SearchAndAsk(_Script):
    """Overrides both search and ask; its search evaluates X_0 and records the seed."""

    def search(self, evaluator, seed=None):
        self.seeds.append(seed)
        evaluator.evaluate_expr(_A)


_RESUME_STEPS = [[_A, _B], [_C, _D], [_E, _F]]


class TestRun:
    @pytest.mark.parametrize("reason, expected", [(None, "returned"), ("done", "done")], ids=["returned", "own-reason"])
    def test_run_without_snapshot_calls_search(self, reason, expected):
        """A new run calls search(seed); a plain return stops as returned. (clause)"""
        se, approach = _se(), _OwnSearch(reason)
        approach.run(se, seed=7)
        assert (approach.seeds, se.stop_reason) == ([7], expected)

    @pytest.mark.filterwarnings(
        "ignore:.*callbacks differ:UserWarning"
    )  # the interrupting callback is not re-registered
    def test_resume_continues_from_the_snapshot_without_start_or_search(self, tmp_path):
        """A resume loads the state and steps on; no start or search. (clause)"""
        path = tmp_path / "run.sqlite"
        _interrupted_run(path, 2, _Script(_RESUME_STEPS), snapshot_interval=None)
        se, approach = _se(path, resume=True, snapshot_interval=None), _ResumeProbe(_RESUME_STEPS)
        approach.run(se, seed=0)
        assert (approach.started, approach.searched, approach.asks_seen[0]) == (False, False, 1)
        assert approach.told[0][0] == [_C, _D]

    @pytest.mark.filterwarnings(
        "ignore:.*callbacks differ:UserWarning"
    )  # the interrupting callback is not re-registered
    def test_resumed_run_equals_straight_run(self, tmp_path):
        """Global random states restored: a resumed run equals a straight one. (clause)"""
        straight = _se(budget=8)
        SteppedApproach().run(straight, seed=0)
        path = tmp_path / "run.sqlite"
        _interrupted_run(path, 4, budget=8)  # at the end of step 2
        resumed = _se(path, resume=True, budget=8)
        _DisturbingLoad().run(resumed, seed=0)
        assert [resumed.models[i].expr for i in resumed.trace()] == [straight.models[i].expr for i in straight.trace()]

    def test_run_with_snapshot_needs_the_step_interface(self, tmp_path):
        """A snapshot with no step interface: ValueError naming the class. (clause)"""
        path = tmp_path / "run.sqlite"
        se = _se(path)
        se.evaluate_expr(_A)
        se.save_snapshot(b"state")
        se.close()
        with pytest.raises(ValueError, match=r"_OwnSearch.*step"):
            _OwnSearch().run(_se(path, resume=True), seed=0)

    @pytest.mark.filterwarnings(
        "ignore:.*callbacks differ:UserWarning"
    )  # the interrupting callback is not re-registered
    def test_run_propagates_load_search_state_errors(self, tmp_path):
        """An error of load_search_state propagates from run. (detail)"""
        # Decision: run does not catch errors of load_search_state.
        path = tmp_path / "run.sqlite"
        _interrupted_run(path, 2, _Script(_RESUME_STEPS), snapshot_interval=None)
        with pytest.raises(RuntimeError, match="bad state"):
            _FailingLoad(_RESUME_STEPS).run(_se(path, resume=True), seed=0)

    def test_approach_overriding_search_and_ask_uses_its_search(self):
        """With search and ask overridden, a new run calls its search. (detail)"""
        # Decision: allowed; a new run calls the search override, supports_steps stays True.
        se, approach = _se(), _SearchAndAsk([[_B]])
        approach.run(se, seed=3)
        assert (approach.seeds, approach.log, se.total_evaluations, approach.supports_steps) == ([3], [], 1, True)


class TestSearchStateMethods:
    def test_default_search_state_round_trips_with_own_generator(self):
        """Default dump/load round-trip a generator; dump keeps the state. (clause)"""
        approach = _Script()
        state = {"rng": np.random.default_rng(0), "pop": [1, 2]}
        reference, untouched = copy.deepcopy(state), copy.deepcopy(state)
        loaded = approach.load_search_state(approach.dump_search_state(state))
        np.testing.assert_array_equal(loaded["rng"].random(3), reference["rng"].random(3))
        np.testing.assert_array_equal(state["rng"].random(3), untouched["rng"].random(3))
        assert loaded["pop"] == state["pop"] == [1, 2]


class TestFromDict:
    def test_dict_round_trip_rebuilds_the_approach(self):
        """Approach.from_dict(JSON of to_dict) rebuilds class and values. (clause)"""
        d = json.loads(json.dumps(_Hyper(3, (1, 2), name="p").to_dict()))
        rebuilt = Approach.from_dict(d)
        assert (type(rebuilt), rebuilt.alpha, rebuilt.bounds, type(rebuilt.bounds), rebuilt.name) == (
            _Hyper,
            3,
            (1, 2),
            tuple,
            "p",
        )

    def test_ignores_unknown_keys_and_defaults_missing(self):
        """Unknown keys are ignored, missing take defaults; d unchanged. (clause)"""
        d = {"approach_class": f"{__name__}._Hyper", "name": "p", "alpha": 5, "old": 1}
        before = copy.deepcopy(d)
        rebuilt = Approach.from_dict(d)
        assert (rebuilt.alpha, rebuilt.bounds, rebuilt.name) == (5, (0,), "p")
        assert d == before

    def test_on_approach_calls_the_override_with_decoded_values(self):
        """Approach.from_dict calls the override with decoded values. (clause)"""
        d = json.loads(json.dumps(_Overriding(bounds=(1, 2)).to_dict()))
        rebuilt = Approach.from_dict(d)
        assert rebuilt is _Overriding.returned
        assert type(_Overriding.received["bounds"]) is tuple and _Overriding.received["bounds"] == (1, 2)

    def test_subclass_from_dict_builds_the_subclass_without_decoding(self):
        """Subclass.from_dict builds that class and does not decode. (clause)"""
        encoded = to_json_safe((1, 2))
        rebuilt = _Hyper.from_dict({"approach_class": "srtk_other.Other", "name": "p", "bounds": encoded})
        assert (type(rebuilt), rebuilt.bounds) == (_Hyper, encoded)

    @pytest.mark.parametrize(
        "d, exc, match",
        [
            ({"name": "x"}, KeyError, "approach_class"),
            ({"approach_class": "srtk_no_such_module.X"}, ImportError, r"approach class 'srtk_no_such_module\.X'"),
            ({"approach_class": "srtk_unbound_gp.gp.UnboundGP"}, ImportError, "bundle"),
            (
                {"approach_class": "SRToolkit.evaluation.ranking.RMSERanking"},
                TypeError,
                r"Approach class .*RMSERanking",
            ),
            ({"approach_class": "SRToolkit.approaches.approach.Approach"}, TypeError, "Approach"),
            ({"approach_class": f"{__name__}._NeedsDepth", "name": "r"}, TypeError, "depth"),
        ],
        ids=["no-class", "unimportable", "unbound-bundle", "other-kind", "base-class", "missing-arg"],
    )
    def test_errors(self, d, exc, match):
        """Missing class key, unimportable, wrong class or missing arg raise. (clause)"""
        with pytest.raises(exc, match=match):
            Approach.from_dict(d)

    def test_keeps_the_saved_name_without_a_name_parameter(self):
        """A renamed approach keeps its name when __init__ has no name. (detail, regression)"""
        # Decision: from_dict sets the saved name even if __init__ has no name parameter.
        # Regression: a renamed approach used to come back with its default name.
        approach = _NoName(k=2)
        approach.name = "custom"
        rebuilt = Approach.from_dict(json.loads(json.dumps(approach.to_dict())))
        assert (type(rebuilt), rebuilt.k, rebuilt.name) == (_NoName, 2, "custom")

    def test_reserved_key_value_is_decoded_once(self):
        """A dict value shaped like an encoded tuple stays a dict. (regression)"""
        # Regression: parameter values used to be decoded twice, turning this dict into a tuple.
        approach = _Hyper(alpha={"__tuple__": [1, 2]})
        rebuilt = Approach.from_dict(json.loads(json.dumps(approach.to_dict())))
        assert rebuilt.alpha == {"__tuple__": [1, 2]}


def _propose(*candidates, **kwargs):
    """The evaluator after a run that proposes ``candidates``."""
    se = _se(**kwargs)
    _Propose(candidates).run(se, 7)
    return se


class TestSinglePassApproach:
    def test_submits_in_order_and_finishes(self):
        """propose gets the data and seed once; all it returns is scored in order. (clause)"""
        se, approach = _se(), _Propose([_B, Expression(_A), None, Candidate(_D, skip="rejected"), Candidate(_C)])
        approach.run(se, 7)
        ((X, y, seed),) = approach._log
        np.testing.assert_array_equal(X, _X)
        np.testing.assert_array_equal(y, _Y)
        assert seed == 7
        assert [m.expr for m in se.models] == [_B, _A, _C]
        # y = 2x: x+x is exact, x is off by [1, 2, 3], so its RMSE is sqrt(14/3).
        assert [se.models[i].error for i in (1, 2)] == pytest.approx([np.sqrt(14 / 3), 0.0])
        assert (se.stop_reason, se.skips) == ("finished", {"not_expression": 1, "rejected": 1})

    @pytest.mark.parametrize(
        "kwargs, calls, reason",
        [({"budget": 1}, 1, "budget:proposed"), ({"success_threshold": 1e-6}, 2, "success_threshold")],
        ids=["budget", "success"],
    )
    def test_stops_submitting_when_evaluation_stops(self, kwargs, calls, reason):
        """The budget and the success threshold end the submissions, without a warning. (clause)"""
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a call after the stop would warn
            se = _propose(_A, _C, _B, **kwargs)
        assert (se.total_evaluations, se.stop_reason) == (calls, reason)

    def test_no_expressions_finish_the_run(self):
        """An approach that finds nothing gives a finished run without models. (boundary)"""
        se = _propose()
        assert (se.total_evaluations, se.stop_reason) == (0, "finished")

    def test_interrupt_during_propose_is_kept_without_expressions(self):
        """An interrupted run that proposes nothing was recorded as finished. (regression)"""

        class Interrupted(_Propose):
            def propose(self, X, y, seed=None):
                signal.raise_signal(signal.SIGINT)
                return []

        se = _se()
        with se.stop_on_signals():
            Interrupted().run(se)
        assert se.stop_reason == "interrupted"

    def test_stopped_evaluator_is_left_alone(self):
        """A stopped run was marked as single-pass, and propose ran for nothing. (regression)"""
        se, approach = _se(), _Propose([_A])
        se.stop("done")
        approach.run(se)
        assert (approach._log, se.stop_reason, se.get_results()[0].single_pass) == ([], "done", False)

    def test_missing_targets_raise_before_propose(self):
        """Without y it raises, also if there is a ground truth to compute it from. (clause)"""
        approach = _Propose([_A])
        with pytest.raises(ValueError, match="needs the targets"):
            approach.run(Evaluator(_X, ground_truth=_C, seed=0))
        assert approach._log == []

    def test_run_is_marked_and_the_mark_is_kept(self, tmp_path):
        """single_pass is recorded, also in the checkpoint and once it is reopened. (clause)"""
        path = tmp_path / "run.db"
        se = _propose(_A, checkpoint=path)
        result = se.get_results()[0]
        se.close()
        assert (result.single_pass, result.targets_accessed) == (True, True)
        reopened = _se(checkpoint=path, resume=True)
        assert reopened.get_results()[0].single_pass is True
        reopened.close()
        assert Results.from_checkpoint(path)[0].single_pass is True

    def test_other_runs_are_not_marked(self):
        """A run of another approach has single_pass=False. (clause)"""
        se = _se()
        _OwnSearch().run(se)
        assert se.get_results()[0].single_pass is False

    def test_adapts_and_runs_in_a_grid(self, tmp_path):
        """Adaptation, saving and grids work as for any approach. (clause)"""
        dataset = Dataset(
            _X, SymbolLibrary.default_symbols(1), y=_Y, dataset_name="d", seed=0, benchmark="b", version="1"
        )
        grid = ExperimentGrid(
            datasets=dataset, approaches=[_AdaptedLine("line")], num_experiments=1, results_dir=str(tmp_path)
        )
        for job in grid.jobs():
            job.run()
        (result,) = grid.load_results("d", "line")
        assert (result.success, result.single_pass, result.stop_reason) == (True, True, "success_threshold")


class _AdaptedLine(SinglePassApproach):
    """Proposes C times the task's first variable, which it learns in adapt."""

    @property
    def adaptation_scope(self):
        return "experiment"

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        self._variable = background_knowledge.symbol_library.get_symbols_of_type("var")[0]

    def propose(self, X, y, seed=None):
        return [Candidate(["C", "*", self._variable], values=[y[0] / X[0, 0]], fixed=True)]


class TestCandidateValues:
    """How values of a Candidate reach the evaluator."""

    def test_fixed_values_are_scored_as_given(self):
        """Fixed values are not fitted and may lie outside the bounds [-5, 5]. (clause)"""
        (model,) = _propose(Candidate(["C", "*", "X_0", "+", "C"], values=[2, 9], fixed=True)).models
        assert model.error == pytest.approx(9.0)  # 2x + 9 - 2x
        np.testing.assert_array_equal(model.parameters, [2.0, 9.0])

    @pytest.mark.parametrize(
        "kwargs, values, starts",
        [
            ({}, [9, -0.5], [5.0, -0.5]),
            ({"default_constant": uniform_default((-1.0, 3.0))}, [9, -9], [3.0, -1.0]),
        ],
        ids=["default-bounds", "own-bounds"],
    )
    def test_free_values_start_the_fit(self, kwargs, values, starts):
        """Free values are the first starting point, moved into the task's bounds; the fit goes on. (clause)"""
        (model,) = _propose(Candidate(["C", "*", "X_0", "+", "C"], values=values), **kwargs).models
        assert [(c.value, c.fixed) for c in model.free_constants] == [(start, False) for start in starts]
        assert model.error == pytest.approx(0.0, abs=1e-6)

    def test_values_follow_the_parameter_labels(self):
        """A repeated label takes one value; bare constants get labels it does not use. (clause)"""
        expr = ["C_0", "*", "X_0", "+", "C", "-", "C_0"]
        (model,) = _propose(Candidate(Expression(expr), values=[2, 3], fixed=True)).models
        assert model.expr == ["C_0", "*", "X_0", "+", "C_1", "-", "C_0"]
        assert model.error == pytest.approx(1.0)  # 2x + 3 - 2 - 2x

    def test_fixed_values_count_toward_max_constants(self):
        """Fixed constants count like free ones. (clause)"""
        candidate = Candidate(["C", "*", "X_0", "+", "C"], values=[2, 1], fixed=True)
        (model,) = _propose(candidate, required_constraints=[MaxConstants(1)]).models
        assert (model.status, model.status_detail) == ("rejected", "MaxConstants: 2 constants, limit 1")

    @pytest.mark.parametrize("values", [[], [1, 2]], ids=["too-few", "too-many"])
    def test_wrong_number_of_values_raises(self, values):
        """The error names both numbers. (clause)"""
        with pytest.raises(ValueError, match=f"has 1 constants, but values has {len(values)}"):
            _propose(Candidate(["C", "*", "X_0"], values=values))

    def test_malformed_expression_is_scored_invalid(self):
        """Values do not turn a malformed expression into an error of the run. (detail)"""
        (model,) = _propose(Candidate(["C", "*"], values=[1, 2])).models
        assert model.status == "invalid"

    def test_step_loop_uses_values_also_for_skips(self):
        """ask can give values; a skip with them finds the model evaluated with them. (clause)"""
        approach = _Script([[Candidate(["C", "*", "X_0"], values=[3], fixed=True)],
                            [Candidate(["C", "*", "X_0"], skip="evaluated", values=[3], fixed=True)]])  # fmt: skip
        se = _se()
        approach.run(se)
        assert (se.total_evaluations, se.skips) == (1, {"evaluated": 1})
        [(_, [model]), (_, [again])] = approach.told
        assert again == model
