import io
import json
import math
import warnings
from datetime import timedelta

import numpy as np
import pytest
from tqdm import tqdm

import SRToolkit.evaluation.callbacks as callbacks_module
from SRToolkit.approaches.approach import Approach
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.evaluation.callbacks import (
    BestExpressionFound,
    Callback,
    CallbackDispatcher,
    EarlyStoppingCallback,
    ExperimentEvent,
    ExprEvaluated,
    ExprSkipped,
    LoggingCallback,
    ProgressBarCallback,
    TimeLimitCallback,
)
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory


def _make_eval_result():
    model = ModelResult(expr=["X_0"], error=0.05)
    return EvalResult(all_models=[model], history=RunHistory.from_calls([0]), approach_name="ap", success_threshold=0.1)


_CONTINUE = (True, None)


def _expr(n=1, error=0.5):
    return ExprEvaluated("X_0", error, n, "e1", False)


def _skip(n=0):
    return ExprSkipped("rejected", 1, n, "e1")


def _best(error=0.5, n=1):
    return BestExpressionFound("e1", "X_0", error, n)


def _exp(**kwargs):
    fields = dict(dataset_name="Nguyen-1", approach_name="ProGED", max_evaluations=100, success_threshold=None, seed=1)
    fields.update(kwargs)
    return ExperimentEvent(**fields)


_EVENTS = {
    "on_expr_evaluated": _expr,
    "on_best_expression": _best,
    "on_skip": _skip,
}


class _Recorder(Callback):
    """Records ``(hook, *args)`` for every call; returns ``returns`` from ``hook`` only."""

    def __init__(self, returns=None, hook=None):
        self.returns, self.hook = returns, hook
        self.calls = []

    def _record(self, hook, *args):
        self.calls.append((hook, *args))
        return self.returns if hook == self.hook else None

    def on_expr_evaluated(self, event):
        return self._record("on_expr_evaluated", event)

    def on_best_expression(self, event):
        return self._record("on_best_expression", event)

    def on_skip(self, event):
        return self._record("on_skip", event)

    def on_experiment_start(self, event):
        return self._record("on_experiment_start", event)

    def on_experiment_end(self, event, results):
        return self._record("on_experiment_end", event, results)


class _Third(_Recorder):
    pass


class _Saver(Callback):
    def __init__(self, v=0):
        self.v = v
        self.got = []

    def get_state(self):
        return {"v": self.v}

    def set_state(self, state):
        self.got.append(state)


class _OtherSaver(_Saver):
    pass


class _ThirdSaver(_Saver):
    pass


class _Empty(_Saver):
    def get_state(self):
        return {}


class _OtherEmpty(_Empty):
    pass


class _BadState(Callback):
    def get_state(self):
        return {"x": object()}


class _Script(Approach):
    """Runs a fixed list of ``("eval", tokens)`` / ``("skip", reason)`` steps."""

    def __init__(self, steps):
        super().__init__("script")
        self.steps = steps

    def search(self, evaluator, seed=None):
        for kind, arg in self.steps:
            if kind == "eval":
                evaluator.evaluate_expr(arg)
            else:
                evaluator.count_skip(arg)


# Data y = X_0 at X = 1, 2, 3 (RMSE). Residuals: X_0*X_0 -> 0, 2, 6; X_0+X_0 -> 1, 2, 3;
# X_0*X_0*X_0 -> 0, 6, 24.
_SQ = ["X_0", "*", "X_0"]
_DBL = ["X_0", "+", "X_0"]
_CUBE = ["X_0", "*", "X_0", "*", "X_0"]
_ERR_SQ, _ERR_DBL, _ERR_CUBE = math.sqrt(40 / 3), math.sqrt(14 / 3), math.sqrt(612 / 3)
_S = [("eval", _SQ), ("eval", _SQ), ("eval", _DBL), ("skip", "rejected"), ("skip", "rejected"), ("eval", _CUBE)]


def _run(steps, callback, **dataset_kwargs):
    ds = Dataset(
        np.array([[1.0], [2.0], [3.0]]),
        SymbolLibrary.default_symbols(1),
        y=np.array([1.0, 2.0, 3.0]),
        dataset_name="toy",
        **dataset_kwargs,
    )
    return ds.evaluate_approach(_Script(steps), callbacks=[callback], verbose=False)


def _of(recorder, hook):
    return [c[1] for c in recorder.calls if c[0] == hook]


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(callbacks_module.time, "monotonic", lambda: now[0])
    return now


class _Bar(tqdm):
    made: list = []

    def __init__(self, *args, **kwargs):
        kwargs["file"] = io.StringIO()
        super().__init__(*args, **kwargs)
        self.was_closed = False
        _Bar.made.append(self)

    def close(self):
        self.was_closed = True
        super().close()


@pytest.fixture
def bars(monkeypatch):
    _Bar.made = []
    monkeypatch.setattr(callbacks_module, "tqdm", _Bar)
    return _Bar.made


class TestEventsFromDatasetRun:
    def test_dataset_run_sends_events_in_order(self):
        """A run sends start, eval/best and skip events, then end. (clause)"""
        rec = _Recorder()
        _run(_S, rec)
        assert [c[0] for c in rec.calls] == [
            "on_experiment_start",
            "on_expr_evaluated",
            "on_best_expression",
            "on_expr_evaluated",
            "on_expr_evaluated",
            "on_best_expression",
            "on_skip",
            "on_skip",
            "on_expr_evaluated",
            "on_experiment_end",
        ]

    def test_expr_events_carry_counts_and_new_best(self):
        """Eval, best and skip events carry counts, errors and one id. (clause)"""
        rec = _Recorder()
        _run(_S, rec)
        evals, bests, skips = _of(rec, "on_expr_evaluated"), _of(rec, "on_best_expression"), _of(rec, "on_skip")
        assert [(e.evaluation_number, e.is_new_best, e.status) for e in evals] == [
            (1, True, "ok"),
            (2, False, "ok"),
            (3, True, "ok"),
            (4, False, "ok"),
        ]
        np.testing.assert_allclose([e.error for e in evals], [_ERR_SQ, _ERR_SQ, _ERR_DBL, _ERR_CUBE])
        assert [b.evaluation_number for b in bests] == [1, 3]
        np.testing.assert_allclose([b.error for b in bests], [_ERR_SQ, _ERR_DBL])
        assert [(s.reason, s.skips_in_a_row, s.evaluation_number) for s in skips] == [
            ("rejected", 1, 3),
            ("rejected", 2, 3),
        ]
        assert len({e.experiment_id for e in evals + bests + skips}) == 1

    def test_experiment_event_describes_the_run(self):
        """Start and end get the run's ExperimentEvent; end its EvalResult. (clause)"""
        rec = _Recorder()
        results = _run(_S, rec, max_evaluations=50, success_threshold=0.5, seed=3)
        expected = ExperimentEvent("toy", "script", 50, 0.5, 3)
        (start,), (end,) = _of(rec, "on_experiment_start"), _of(rec, "on_experiment_end")
        assert start == expected
        assert end == expected
        assert rec.calls[-1][2] is results.results[0]

    def test_event_threshold_is_rankings_default(self):
        """Without a dataset threshold the event has RMSE's default 1e-7. (clause)"""
        rec = _Recorder()
        _run(_S, rec)
        assert _of(rec, "on_experiment_start")[0].success_threshold == pytest.approx(1e-7)

    @pytest.mark.parametrize(
        "steps, returns, expected",
        [
            ([("eval", _SQ)], "mine", "mine"),
            ([("eval", _SQ)], False, "callback:_Recorder"),
            ([("eval", ["X_0"])], "mine", "success_threshold"),
        ],
        ids=["str-reason", "false", "evaluator-first"],
    )
    def test_hook_stop_reason_ends_the_run(self, steps, returns, expected):
        """A hook's reason stops the run; the evaluator's own check wins. (clause)"""
        results = _run(steps, _Recorder(returns, "on_expr_evaluated"), success_threshold=1e-6)
        assert results.results[0].stop_reason == expected

    def test_on_skip_fires_after_stop(self):
        """on_skip is still called after the run has stopped. (clause)"""
        rec = _Recorder("stop", "on_expr_evaluated")
        results = _run([("eval", _SQ), ("skip", "rejected")], rec)
        assert results.results[0].stop_reason == "stop"
        assert len(_of(rec, "on_skip")) == 1


class TestCallbackSpec:
    @pytest.mark.parametrize(
        "hook, args",
        [
            ("on_expr_evaluated", (_expr(),)),
            ("on_best_expression", (_best(),)),
            ("on_skip", (_skip(),)),
            ("on_experiment_start", (_exp(),)),
            ("on_experiment_end", (_exp(), _make_eval_result())),
        ],
        ids=["expr", "best", "skip", "start", "end"],
    )
    def test_default_hooks_return_none(self, hook, args):
        """Callback() is instantiable and its hooks return None. (clause)"""
        assert getattr(Callback(), hook)(*args) is None

    def test_default_state_is_empty(self):
        """get_state is {} and set_state does nothing by default. (clause)"""
        cb = Callback()
        assert cb.get_state() == {}
        cb.set_state({"x": 1})
        assert cb.get_state() == {}

    @pytest.mark.parametrize(
        "make, expected",
        [
            (lambda: _Recorder(), {"callback_class": f"{__name__}._Recorder"}),
            (lambda: ProgressBarCallback("bar"), {"desc": "bar"}),
            (lambda: ProgressBarCallback(), {"desc": None}),
            (lambda: EarlyStoppingCallback(1e-3, 10), {"threshold": 1e-3, "max_evaluations": 10}),
            (lambda: EarlyStoppingCallback(None, 5), {"threshold": None, "max_evaluations": 5}),
            (lambda: TimeLimitCallback(timedelta(minutes=1)), {"time_limit": 60.0}),
            (lambda: TimeLimitCallback(60), {"time_limit": 60.0}),
            (lambda: LoggingCallback("logs/{seed}.log"), {"log_file": "logs/{seed}.log"}),
            (lambda: LoggingCallback(), {"log_file": None}),
        ],
        ids=["subclass", "bar", "bar-default", "early", "early-no-threshold", "time-td", "time-s", "log", "log-stdout"],
    )
    def test_config_round_trip(self, make, expected):
        """to_dict is JSON-safe with the params; from_config_dict rebuilds. (clause)"""
        cb = make()
        d = cb.to_dict()
        assert d.items() >= expected.items()
        assert d["callback_class"].endswith("." + type(cb).__name__)
        assert json.loads(json.dumps(d)) == d
        rebuilt = Callback.from_config_dict(d)
        assert type(rebuilt) is type(cb)
        assert rebuilt.to_dict() == d

    @pytest.mark.parametrize(
        "config, error, match",
        [
            ({"callback_class": "SRToolkit.evaluation.ranking.RMSERanking"}, TypeError, "RMSERanking"),
            ({"callback_class": "nonexistent_pkg.Foo"}, ImportError, "callback class 'nonexistent_pkg.Foo'"),
            ({}, KeyError, "callback_class"),
        ],
        ids=["not-a-callback", "not-importable", "no-class-key"],
    )
    def test_from_config_dict_rejects_bad_config(self, config, error, match):
        """from_config_dict raises for a bad class or missing key. (clause)"""
        with pytest.raises(error, match=match):
            Callback.from_config_dict(config)

    def test_unserialisable_state_fails_snapshot(self, tmp_path):
        """A non-JSON get_state makes saving the snapshot raise. (detail)"""
        ev = Evaluator(
            np.array([[1.0], [2.0]]),
            np.array([1.0, 2.0]),
            SymbolLibrary.default_symbols(1),
            checkpoint=tmp_path / "run.sqlite",
        )
        ev.register_callbacks(_BadState())
        with pytest.raises(TypeError, match="JSON serializable"):
            ev.save_snapshot(b"state")


class TestCallbackDispatcherSpec:
    def test_add_and_remove_keep_order(self):
        """Starts empty; add appends, remove removes, order is kept. (clause)"""
        a, b, c = Callback(), Callback(), Callback()
        d = CallbackDispatcher()
        assert d.get_callbacks() == []
        d.add(a)
        d.add(b)
        d.add(c)
        d.remove(b)
        assert d.get_callbacks() == [a, c]

    @pytest.mark.parametrize("hook", list(_EVENTS), ids=["expr", "best", "skip"])
    @pytest.mark.parametrize(
        "third, fourth, expected",
        [
            ("mine", "second", "mine"),
            (False, "second", "callback:_Third"),
            ("", "second", "callback:_Third"),
            (None, "second", "second"),
            (None, None, None),
            (np.False_, "second", "callback:_Third"),
        ],
        ids=["str", "false", "empty-str", "later-reason", "no-reason", "numpy-false"],
    )
    def test_returns_first_reason_and_calls_all(self, hook, third, fourth, expected):
        """First stop reason returned; False and "" name the class. (clause)"""
        event = _EVENTS[hook]()
        recs = [_Recorder(None, hook), _Recorder(True, hook), _Third(third, hook), _Recorder(fourth, hook)]
        assert getattr(CallbackDispatcher(recs), hook)(event) == expected
        assert [r.calls for r in recs] == [[(hook, event)]] * 4

    def test_lifecycle_events_reach_all(self):
        """Start and end events reach every callback. (clause)"""
        recs = [_Recorder(), _Recorder()]
        d = CallbackDispatcher(recs)
        event, results = _exp(), _make_eval_result()
        d.on_experiment_start(event)
        d.on_experiment_end(event, results)
        assert [r.calls for r in recs] == [[("on_experiment_start", event), ("on_experiment_end", event, results)]] * 2

    def test_get_state_lists_class_and_state(self):
        """get_state lists import path and state per callback, in order. (clause)"""
        assert CallbackDispatcher([_Saver(1), _Empty()]).get_state() == [
            {"callback_class": f"{__name__}._Saver", "state": {"v": 1}},
            {"callback_class": f"{__name__}._Empty", "state": {}},
        ]

    @pytest.mark.parametrize(
        "saved_from, targets, expected_got, warns",
        [
            ((_Saver, _OtherSaver), (_Saver, _OtherSaver), [[{"v": 1}], [{"v": 2}]], []),
            ((_Saver, _OtherSaver), (_OtherSaver, _Saver), [[], []], [UserWarning, UserWarning]),
            ((_Saver, _OtherSaver), (_Saver, _ThirdSaver), [[{"v": 1}], []], []),
            ((_Empty, _OtherEmpty), (_OtherEmpty, _Empty), [[], []], []),
            ((_Saver,), (_Saver, _OtherSaver), [[{"v": 1}], []], []),
            ((_Saver, _OtherSaver), (_Saver,), [[{"v": 1}]], []),
        ],
        ids=["same-order", "swapped", "class-absent", "moved-empty", "fewer-states", "more-states"],
    )
    def test_set_state_matches_position_and_class(self, saved_from, targets, expected_got, warns):
        """States go by position; a moved non-empty one is dropped, warned. (clause)"""
        saved = json.loads(json.dumps(CallbackDispatcher([cls(i) for i, cls in enumerate(saved_from, 1)]).get_state()))
        callbacks = [cls() for cls in targets]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            CallbackDispatcher(callbacks).set_state(saved)
        assert [cb.got for cb in callbacks] == expected_got
        assert [w.category for w in caught if "is dropped" in str(w.message)] == warns

    def test_remove_unregistered_raises(self):
        """Removing a callback that was never added raises ValueError. (detail)"""
        with pytest.raises(ValueError):
            CallbackDispatcher([Callback()]).remove(Callback())

    def test_does_not_mutate_callers_list(self):
        """The dispatcher copies its input list and get_callbacks's result. (detail)"""
        a, b = Callback(), Callback()
        given = [a]
        d = CallbackDispatcher(given)
        d.add(b)
        d.get_callbacks().append(Callback())
        assert given == [a]
        assert d.get_callbacks() == [a, b]


class TestProgressBarCallbackSpec:
    @pytest.mark.parametrize(
        "desc, expected_desc",
        [(None, "ProGED on Nguyen-1"), ("My search", "My search")],
        ids=["default-desc", "custom-desc"],
    )
    def test_bar_total_and_desc(self, bars, desc, expected_desc):
        """The bar is sized to the budget and labelled. (clause)"""
        ProgressBarCallback(desc).on_experiment_start(_exp(max_evaluations=100))
        (bar,) = bars
        assert (bar.total, bar.desc) == (100, expected_desc)

    def test_bar_follows_evaluation_number(self, bars):
        """The bar jumps to evaluation_number, continues, closes at end. (clause)"""
        cb = ProgressBarCallback()
        cb.on_experiment_start(_exp())
        assert cb.on_expr_evaluated(_expr(n=50)) is None
        (bar,) = bars
        assert bar.n == 50
        cb.on_expr_evaluated(_expr(n=52))
        assert bar.n == 52
        cb.on_experiment_end(_exp(), _make_eval_result())
        assert bar.was_closed
        assert cb.on_expr_evaluated(_expr(n=53)) is None
        assert bar.n == 52

    def test_no_bar_without_start(self, bars):
        """Without on_experiment_start no bar is shown and nothing fails. (boundary)"""
        cb = ProgressBarCallback()
        assert cb.on_expr_evaluated(_expr()) is None
        cb.on_experiment_end(_exp(), _make_eval_result())
        assert bars == []

    def test_no_limit_gives_unbounded_bar(self, bars):
        """A negative max_evaluations gives an unbounded bar. (clause)"""
        ProgressBarCallback().on_experiment_start(_exp(max_evaluations=-1))
        assert (bars[0].total, bars[0].desc) == (None, "ProGED on Nguyen-1")

    def test_no_limit_bar_closed_at_end(self, bars):
        """A run without a limit also gets its bar closed at the end. (clause)"""
        cb = ProgressBarCallback()
        cb.on_experiment_start(_exp(max_evaluations=-1))
        cb.on_experiment_end(_exp(max_evaluations=-1), _make_eval_result())
        assert (bars[0].was_closed, cb.pbar) == (True, None)


class TestEarlyStoppingCallbackSpec:
    @pytest.mark.parametrize(
        "threshold, error, expected",
        [
            (1e-6, 1e-7, ("early_stopping:success_threshold",)),
            (1e-6, 1e-6, _CONTINUE),
            (1e-6, 1e-5, _CONTINUE),
            (None, 0.0, _CONTINUE),
        ],
        ids=["below", "equal", "above", "no-threshold"],
    )
    def test_stops_below_threshold(self, threshold, error, expected):
        """Stops when a new best is strictly below threshold. (clause)"""
        result = EarlyStoppingCallback(threshold).on_best_expression(_best(error=error))
        assert result in expected

    @pytest.mark.parametrize(
        "max_evaluations, n, expected",
        [
            (10, 9, _CONTINUE),
            (10, 10, ("early_stopping:max_evaluations",)),
            (10, 11, ("early_stopping:max_evaluations",)),
            (None, 10**9, _CONTINUE),
            (1, 1, ("early_stopping:max_evaluations",)),
        ],
        ids=["below", "at", "past", "no-budget", "smallest-budget"],
    )
    def test_stops_at_max_evaluations(self, max_evaluations, n, expected):
        """Stops once max_evaluations calls are counted. (clause)"""
        result = EarlyStoppingCallback(None, max_evaluations).on_expr_evaluated(_expr(n=n))
        assert result in expected

    def test_none_ignores_experiment_limits(self):
        """Both default to None, which never takes the experiment's limits. (clause)"""
        assert EarlyStoppingCallback(max_evaluations=10).to_dict()["threshold"] is None
        cb = EarlyStoppingCallback()
        cb.on_experiment_start(_exp(max_evaluations=5, success_threshold=1.0))
        assert cb.on_expr_evaluated(_expr(n=7)) in _CONTINUE
        assert cb.on_best_expression(_best(error=0.5)) in _CONTINUE

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"threshold": None, "max_evaluations": 0}, "max_evaluations"),
            ({"threshold": None, "max_evaluations": -1}, "max_evaluations"),
            ({"threshold": float("nan")}, "threshold"),
        ],
        ids=["zero-budget", "negative-budget", "nan-threshold"],
    )
    def test_rejects_invalid_limits(self, kwargs, match):
        """max_evaluations < 1 or a NaN threshold raise ValueError. (clause)"""
        with pytest.raises(ValueError, match=match):
            EarlyStoppingCallback(**kwargs)


class TestTimeLimitCallbackSpec:
    @pytest.mark.parametrize("hook", ["on_expr_evaluated", "on_skip"], ids=["expr", "skip"])
    @pytest.mark.parametrize("t, expected", [(159.0, _CONTINUE), (160.0, ("time_limit",))], ids=["before", "at-limit"])
    def test_stops_once_limit_elapsed(self, clock, hook, t, expected):
        """Returns "time_limit" at the next event once the limit has elapsed. (clause)"""
        cb = TimeLimitCallback(60)
        clock[0] = 100.0
        cb.on_experiment_start(_exp())
        clock[0] = t
        assert getattr(cb, hook)(_EVENTS[hook]()) in expected

    def test_never_stops_before_start(self, clock):
        """Unstarted, or after set_state({}), the timer never runs. (boundary)"""
        cb = TimeLimitCallback(60)
        cb.set_state({})
        clock[0] = 1e6
        assert cb.on_expr_evaluated(_expr()) in _CONTINUE
        assert cb.on_skip(_skip()) in _CONTINUE
        assert cb.get_state() == {}

    def test_state_is_elapsed_time(self, clock):
        """get_state is {"elapsed": seconds since start}. (clause)"""
        cb = TimeLimitCallback(60)
        clock[0] = 100.0
        cb.on_experiment_start(_exp())
        clock[0] = 130.0
        assert cb.get_state() == {"elapsed": pytest.approx(30.0)}

    @pytest.mark.parametrize("started", [True, False], ids=["started", "not-started"])
    def test_set_state_continues_from_elapsed(self, clock, started):
        """set_state continues from "elapsed", started or not. (detail)"""
        cb = TimeLimitCallback(60)
        if started:
            cb.on_experiment_start(_exp())
        clock[0] = 1000.0
        cb.set_state({"elapsed": 50.0})
        clock[0] = 1005.0
        assert cb.on_expr_evaluated(_expr()) in _CONTINUE
        clock[0] = 1011.0
        assert cb.on_expr_evaluated(_expr()) == "time_limit"

    def test_accepts_sub_second_limit(self, clock):
        """Any positive limit is valid: 0.5 s stops after 0.6 s. (boundary)"""
        cb = TimeLimitCallback(0.5)
        cb.on_experiment_start(_exp())
        clock[0] = 0.6
        assert cb.on_expr_evaluated(_expr()) == "time_limit"

    @pytest.mark.parametrize(
        "time_limit, error",
        [
            (0, ValueError),
            (-1, ValueError),
            (timedelta(0), ValueError),
            (float("nan"), ValueError),
            ("60", TypeError),
        ],
        ids=["zero", "negative", "zero-timedelta", "nan", "str"],
    )
    def test_rejects_invalid_limit(self, time_limit, error):
        """A non-positive or NaN limit raises ValueError, a str TypeError. (clause)"""
        with pytest.raises(error, match="time_limit"):
            TimeLimitCallback(time_limit)

    def test_infinite_limit_never_stops(self, clock):
        """An inf limit is accepted and never stops the run. (detail)"""
        cb = TimeLimitCallback(float("inf"))
        cb.on_experiment_start(_exp())
        clock[0] = 1e12
        assert cb.on_expr_evaluated(_expr()) in _CONTINUE


class TestLoggingCallbackSpec:
    def test_logs_new_best_to_stdout(self, capsys):
        """Without log_file each new best is printed; it never stops. (clause)"""
        cb = LoggingCallback()
        cb.on_experiment_start(_exp())
        assert cb.on_best_expression(BestExpressionFound("e1", "X_0+C", 1e-3, 10)) is None
        assert capsys.readouterr().out == "[Experiment e1] New best: X_0+C (error=1.000000e-03)\n"

    def test_log_file_per_experiment(self, tmp_path):
        """Placeholders give each experiment its own file, appended to. (clause)"""
        (tmp_path / "Nguyen-1_ProGED_1.log").write_text("old\n")
        cb = LoggingCallback(str(tmp_path / "{dataset_name}_{approach_name}_{seed}.log"))
        cb.on_experiment_start(_exp(seed=1))
        cb.on_best_expression(BestExpressionFound("e1", "X_0", 1.0, 1))
        cb.on_experiment_start(_exp(seed=2))
        cb.on_best_expression(BestExpressionFound("e2", "X_0", 1.0, 1))
        assert (tmp_path / "Nguyen-1_ProGED_1.log").read_text() == (
            "old\n[Experiment e1] New best: X_0 (error=1.000000e+00)\n"
        )
        assert (
            tmp_path / "Nguyen-1_ProGED_2.log"
        ).read_text() == "[Experiment e2] New best: X_0 (error=1.000000e+00)\n"

    def test_placeholders_unresolved_without_start(self, tmp_path):
        """Without on_experiment_start the file name keeps its placeholders. (boundary)"""
        LoggingCallback(str(tmp_path / "{seed}.log")).on_best_expression(_best())
        assert (tmp_path / "{seed}.log").read_text().startswith("[Experiment e1]")

    def test_unknown_placeholder_raises_at_start(self, tmp_path):
        """An unknown placeholder raises KeyError naming it at start. (detail)"""
        cb = LoggingCallback(str(tmp_path / "{foo}.log"))
        with pytest.raises(KeyError, match="foo"):
            cb.on_experiment_start(_exp())

    @pytest.mark.parametrize(
        "template, seed, expected",
        [("{seed}.log", None, "None.log"), ("sub/dir/{seed}.log", 4, "sub/dir/4.log")],
        ids=["seed-none", "missing-dirs"],
    )
    def test_log_file_name_details(self, tmp_path, template, seed, expected):
        """seed None renders "None"; missing parent dirs are created. (detail)"""
        cb = LoggingCallback(str(tmp_path / template))
        cb.on_experiment_start(_exp(seed=seed))
        cb.on_best_expression(_best())
        assert (tmp_path / expected).read_text().startswith("[Experiment e1]")

    @pytest.mark.parametrize(
        "failing_op",
        [
            "LOCK_EX",
            "LOCK_UN",
        ],
        ids=["lock-fails", "unlock-fails"],
    )
    def test_writes_when_lock_fails(self, tmp_path, monkeypatch, failing_op):
        """One event gives exactly one line even if (un)locking fails. (detail)"""
        fcntl = pytest.importorskip("fcntl")
        real_flock, failing = fcntl.flock, getattr(fcntl, failing_op)

        def flock(f, op):
            if op == failing:
                raise OSError("no locks")
            real_flock(f, op)

        monkeypatch.setattr(fcntl, "flock", flock)
        LoggingCallback(str(tmp_path / "x.log")).on_best_expression(_best())
        (line,) = (tmp_path / "x.log").read_text().splitlines()
        assert line.startswith("[Experiment e1]")
