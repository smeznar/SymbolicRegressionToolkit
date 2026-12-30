"""Tests for SRToolkit.experiments.experiment_grid."""

import contextlib
import dataclasses
import fcntl
import json
import os
import re
import signal
import sqlite3
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from strategies import (
    SCRIPTED_CALLS,
    EventLog,
    FitsAt2,
    OnceApproach,
    ScriptedApproach,
    SignalAfter,
    SteppedApproach,
    command_seeds,
    held_lock,
    isolate_cache,
    make_dataset,
    make_grid,
    refit_with,
    result_dict,
)

import SRToolkit
from SRToolkit.approaches import Approach, ProGED
from SRToolkit.dataset import Benchmark, Dataset, data_cache
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.evaluation.callbacks import EarlyStoppingCallback, ExperimentEvent
from SRToolkit.evaluation.model_store import ModelStore
from SRToolkit.evaluation.results import Results
from SRToolkit.experiments import AdaptedState, ExperimentGrid, ExperimentInfo, ExperimentJob
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils.expression_constraints import MaxConstants, MaxTreeDepth, MaxTreeSize
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.types import Budget


class _OnceProGED(ProGED):
    """ProGED-backed approach forced to ``adaptation_scope='once'`` for prepare tests."""

    @property
    def adaptation_scope(self):
        return "once"


_TASK_REQUIRED = [MaxConstants(8), MaxTreeSize(20), MaxTreeDepth(5)]


def _task_dataset():
    """Grid dataset whose required list is _TASK_REQUIRED, with a hint and a description."""
    return Dataset.from_samplers(
        ground_truth=["X_0", "*", "X_0"],
        samplers=[UniformSampling(0.5, 5.0)],
        n_samples=16,
        seed=1,
        dataset_name="ds1",
        benchmark="unit_test",
        version="1.0.0",
        budget=5,
        required_constraints=[MaxTreeDepth(5)],
        max_expr_length=20,
        advisory_constraints=[MaxTreeDepth(3)],
        description="Toy task",
    )


class _GridRecorder(Approach):
    """Logs calls; its saved state is a JSON record of what the last ``adapt`` received."""

    def __init__(self, scope="experiment"):
        super().__init__("recorder")
        self.scope = scope
        self.events = []
        self.adapt_args = []
        self.adapt_seeds = []
        self.loaded_from = []

    @property
    def adaptation_scope(self):
        return self.scope

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        self.events.append("adapt")
        required = tuple(required_constraints)
        checked = [c.pre_check(["X_0"]).passed for c in required]  # raises unless set up
        self.adapt_args.append((X, background_knowledge, required, checked))
        self.adapt_seeds.append(seed)

    def search(self, evaluator, seed=None):
        self.events.append("search")
        evaluator.evaluate_expr(["X_0"])

    def save_adapted_state(self, path):
        self.events.append("save")
        X, bk, required, checked = self.adapt_args[-1]
        record = {
            "X_shape": list(X.shape),
            "X_sum": float(X.sum()),
            "background_knowledge": bk.to_dict(),
            "required": [c.to_dict() for c in required],
            "checked": checked,
            "seed": self.adapt_seeds[-1],
        }
        with open(path, "w") as fh:
            json.dump(record, fh)

    def load_adapted_state(self, path):
        self.events.append("load")
        self.loaded_from.append(path)


def _journal_modes(directory):
    """The journal mode of each checkpoint file in ``directory`` ("delete" once compacted)."""
    modes = {}
    for name in sorted(os.listdir(directory)):
        if name.endswith(".sqlite"):
            with sqlite3.connect(directory / name) as con:
                modes[name] = con.execute("PRAGMA journal_mode").fetchone()[0]
    return modes


def _job(tmp_path, approach, dataset=None, keep_checkpoint=False, name="r.json", callbacks=None, **info_kwargs):
    info = ExperimentInfo(seed=7, result_path=str(tmp_path / name), keep_checkpoint=keep_checkpoint, **info_kwargs)
    return ExperimentJob(dataset or make_dataset(), approach, info, callbacks=callbacks)


def _result(path):
    return result_dict(Results.load(str(path))[0])


def _lock_taken(path):
    """``True`` if some open file holds an exclusive flock on ``path``."""
    with open(path, "a") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def _scope_all(section, **changes):
    """A dataset with a test split that refits or scores ("holdout") all models; ``changes`` to that section."""
    settings = {"refit": {"enabled": False}, "holdout": {}, section: {"scope": "all", **changes}}
    X = np.array([[1.0], [2.0], [3.0]])
    arrays = dict(X=X, y=2 * X[:, 0], test_X=X, test_y=2 * X[:, 0])
    return Dataset(
        symbol_library=SymbolLibrary.default_symbols(1),
        **arrays,
        dataset_name="all",
        benchmark="b",
        version="1",
        budget=3,
        settings=Settings(**settings),
    )


def _files(directory):
    return sorted(set(os.listdir(directory)) - {"cache"})


def _refitted(path):
    """``(constants, the search's constants)`` of each model the refit improved in the result at ``path``."""
    return {
        "".join(m.expr): (list(m.refitted_parameters), list(m.parameters))
        for m in Results.load(str(path))[0].top_models(-1)
        if m.refitted_error is not None
    }


def _no_files(tmp_path):
    pass


def _finished(tmp_path):
    _job(tmp_path, ScriptedApproach(), keep_checkpoint=True).run()


def _finished_unsaved(tmp_path):  # killed while saving its result
    _finished(tmp_path)
    os.remove(tmp_path / "r.json")


def _interrupted(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        _job(tmp_path, ScriptedApproach(kill_seed=7)).run()


def _raised(tmp_path):  # a checkpoint without a stop reason, as after SIGKILL
    with pytest.raises(RuntimeError, match="boom"):
        _job(tmp_path, ScriptedApproach(raise_seed=7)).run()


def _garbage(tmp_path):
    (tmp_path / "r.sqlite").write_text("not a database")


class _LockProbe(_GridRecorder):
    """Records, in ``adapt`` and ``search``, whether the job's lock file is locked."""

    def __init__(self, lock_path):
        super().__init__("experiment")
        self.lock_path = lock_path
        self.locked = []

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        self.locked.append(("adapt", _lock_taken(self.lock_path)))

    def search(self, evaluator, seed=None):
        self.locked.append(("search", _lock_taken(self.lock_path)))
        evaluator.evaluate_expr(["X_0"])


def _bad_header(tmp_path):  # a checkpoint whose stop reason cannot be read
    _interrupted(tmp_path)
    with contextlib.closing(sqlite3.connect(tmp_path / "r.sqlite")) as con, con:
        con.execute("UPDATE header SET value = 'not json' WHERE key = 'stop_reason'")


class _StatusProbe(_GridRecorder):
    """Records ``job.status`` during its search."""

    def search(self, evaluator, seed=None):
        self.seen = self.job.status
        evaluator.evaluate_expr(["X_0"])


class _FailingSetup(_GridRecorder):
    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        raise RuntimeError("setup failed")


def _before_lock(monkeypatch, action):
    """Run ``action`` between ``run()`` opening the lock file and locking it, as another process
    finishing the job at that moment would."""
    real = fcntl.flock

    def flock(file, operation):
        action()
        monkeypatch.setattr(fcntl, "flock", real)
        return real(file, operation)

    monkeypatch.setattr(fcntl, "flock", flock)


def _grid_with_statuses(tmp_path, monkeypatch, budget=None):
    """A grid of seeds 7-11: 7 done, 8 crashed, 9 running (lock held by the caller), 10 interrupted,
    11 not started. ``budget`` is the dataset's."""
    isolate_cache(monkeypatch, tmp_path / "cache")
    run = tmp_path / "run"
    grid = make_grid(
        str(run), datasets=[make_dataset(budget=budget)],
        approaches=[ScriptedApproach(raise_seed=8, kill_seed=10)], num_experiments=5,
    )  # fmt: skip
    grid.build_job("ds1", "scripted", 7).run()
    with pytest.raises(RuntimeError, match="boom"):
        grid.build_job("ds1", "scripted", 8).run()
    with pytest.raises(KeyboardInterrupt):
        grid.build_job("ds1", "scripted", 10).run()
    return grid, run / "ds1" / "scripted" / "exp_9.lock"


def _running_with_checkpoint(tmp_path, monkeypatch):
    """_grid_with_statuses with budget 1000, but seed 10 (3 calls checkpointed) is the running one."""
    return _running_with_budget(tmp_path, monkeypatch, 1000)


def _running_with_budget(tmp_path, monkeypatch, budget):
    grid, _ = _grid_with_statuses(tmp_path, monkeypatch, budget)
    return grid, tmp_path / "run" / "ds1" / "scripted" / "exp_10.lock"


def _unreadable_checkpoint(tmp_path, monkeypatch):
    """_grid_with_statuses with garbage in the checkpoint of the crashed seed 8."""
    grid, lock = _grid_with_statuses(tmp_path, monkeypatch)
    (tmp_path / "run" / "ds1" / "scripted" / "exp_8.sqlite").write_text("not a database")
    return grid, lock


def _best_after_three_calls(dataset):
    """The best error after SCRIPTED_CALLS[:3], as progress shows it: X_0 + C, with the least-squares
    C = mean(y - X_0) clipped to the constant bounds (the RMSE is convex in C)."""
    residual = dataset.y - dataset.X[:, 0]
    c = np.clip(residual.mean(), *dataset.constant_bounds)
    return f"{np.sqrt(np.mean((residual - c) ** 2)):.3g}"


def _clear_log():
    for log in (EventLog.events, EventLog.ended, EventLog.references, EventLog.ids, EventLog.experiments):
        log.clear()


def _sized_dataset(name, n_samples, num_variables=1):
    return Dataset.from_samplers(
        ground_truth=["X_0", "*", "X_0"],
        samplers=[UniformSampling(0.5, 5.0)] * num_variables,
        n_samples=n_samples,
        seed=1,
        dataset_name=name,
        benchmark="unit_test",
        version="1.0.0",
    )


def _array_dataset():
    """A dataset built from arrays: it has no data_source."""
    X = np.linspace(1.0, 2.0, 8).reshape(-1, 1)
    return Dataset(
        X, SymbolLibrary.default_symbols(1), y=X[:, 0] ** 2, dataset_name="arr", benchmark="unit_test", version="1.0.0"
    )


def _ow_array(name, offset=0.0):
    """An array dataset of benchmark "ow_bench" (own names: the data cache is shared)."""
    X = np.linspace(1.0, 2.0, 8).reshape(-1, 1) + offset
    return Dataset(
        X, SymbolLibrary.default_symbols(1), y=X[:, 0] ** 2, dataset_name=name, benchmark="ow_bench", version="1.0.0"
    )


def _in_form(obj, form, path):
    """``obj`` itself, its ``to_dict()``, or the path of a JSON file holding it."""
    if form == "object":
        return obj
    if form == "dict":
        return obj.to_dict()
    path.write_text(json.dumps(obj.to_dict()))
    return str(path)


def _tree(directory):
    return sorted(os.path.relpath(p, directory) for p in directory.rglob("*"))


def _bytes(directory, *names):
    return {name: (directory / name).read_bytes() for name in names}


def _state_content(path):
    """``"OLD"`` for a placeholder state, else the X shape the recorder adapted on."""
    text = path.read_text()
    return text if text == "OLD" else json.loads(text)["X_shape"]


def _state_seeds(directory):
    """The seed the recorder adapted with, by name of the state file ("OLD" for a placeholder)."""
    texts = {path.name: path.read_text() for path in directory.glob("*.state")}
    return {name: text if text == "OLD" else json.loads(text)["seed"] for name, text in texts.items()}


class _CrashingStepped(SteppedApproach):
    """A step approach whose every ask raises, as a resumed search that crashes."""

    def ask(self, evaluator, state):
        raise RuntimeError("boom")


def _resumed_then_crashed(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        _job(tmp_path, SteppedApproach(), callbacks=SignalAfter(3)).run()
    with pytest.raises(RuntimeError, match="boom"):
        _job(tmp_path, _CrashingStepped()).run()


def _budget_job(tmp_path, approach=None, budget=5, keep_checkpoint=True, callbacks=None, name="r.json", **info):
    return _job(
        tmp_path,
        approach or SteppedApproach(),
        dataset=make_dataset(budget=budget),
        keep_checkpoint=keep_checkpoint,
        callbacks=callbacks,
        name=name,
        **{"snapshot_interval": 1e-9, **info},
    )


def _other_data_dataset():
    """``make_dataset`` with ground truth ``X_0 + X_0``: other data for the same names."""
    return Dataset.from_samplers(
        ground_truth=["X_0", "+", "X_0"],
        samplers=[UniformSampling(0.5, 5.0)],
        n_samples=64,
        seed=1,
        dataset_name="ds1",
        benchmark="unit_test",
        version="1.0.0",
    )


def _recorder_grid(tmp_path, states, scope="once", datasets=None):
    return make_grid(
        str(tmp_path / "run"),
        datasets=datasets or [make_dataset()],
        approaches=[_GridRecorder(scope)],
        adapted_states=None if states is None else [AdaptedState(p, "recorder", ds) for ds, p in states.items()],
    )


def _shared_state_grid(tmp_path):
    """Datasets o1 (64 rows) and o2 (32), seeds 7 and 8, one state "s.json" listing o2 and 8 first."""
    state = AdaptedState(str(tmp_path / "s.json"), dataset=["o2", "o1"], seed=[8, 7])
    datasets = [_sized_dataset("o1", 64), _sized_dataset("o2", 32)]
    return make_grid(str(tmp_path / "run"), datasets=datasets, approaches=[_GridRecorder("once")], adapted_states=state)


def _warnings_of(call, *args, **kwargs):
    """The messages of the UserWarnings of a call."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args, **kwargs)
    return [str(w.message) for w in caught if issubclass(w.category, UserWarning)]


def _done_grid(tmp_path, monkeypatch):
    grid = make_grid(
        str(tmp_path / "run"), approaches=[ScriptedApproach(), SteppedApproach(stop_after_asks=1)], num_experiments=1
    )
    grid.build_job("ds1", "scripted", 7).run()
    grid.build_job("ds1", "stepped", 7).run()
    return grid, None


def _triples(grid):
    return [(job.approach_name, job.dataset_name, job.seed) for job in grid.jobs()]


def _no_fcntl(monkeypatch):
    monkeypatch.setattr("SRToolkit.experiments.experiment_grid.fcntl", None)


def _flock_fails(monkeypatch):
    def unsupported(*args):
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(fcntl, "flock", unsupported)


_FULL_INFO = ExperimentInfo(
    3, "/r/x.json", 4, "/s.pkl", True, None, True, noise_level=0.1, noise_kind="laplace", adaptation_seed=5
)
_DEFAULT_INFO = ExperimentInfo(
    3, "/r/x.json", 100, None, False, 300.0, False, noise_level=0.0, noise_kind="gaussian", adaptation_seed=None
)


class TestExperimentInfo:
    @pytest.mark.parametrize(
        "given, expected",
        [
            (lambda: json.loads(json.dumps(_FULL_INFO.to_dict())), _FULL_INFO),
            (lambda: {"seed": 3, "result_path": "/r/x.json"}, _DEFAULT_INFO),
        ],
        ids=["json-round-trip", "missing-defaults"],
    )
    def test_info_from_dict(self, given, expected):
        """from_dict rebuilds a JSON-safe to_dict; missing keys get defaults. (clause)"""
        assert ExperimentInfo.from_dict(given()) == expected


class TestExperimentJob:
    @pytest.mark.parametrize("form", ["object", "dict", "json-path"])
    def test_job_accepts_object_dict_or_json_path(self, tmp_path, form):
        """Dataset, approach and info may be objects, dicts or JSON paths. (clause)"""
        info = ExperimentInfo(seed=7, result_path=str(tmp_path / "r.json"), top_k=3)
        job = ExperimentJob(
            _in_form(make_dataset(), form, tmp_path / "d.json"),
            _in_form(ScriptedApproach(), form, tmp_path / "a.json"),
            _in_form(info, form, tmp_path / "i.json"),
        )
        assert (job.dataset_name, job.approach_name, job.seed, job.info) == ("ds1", "scripted", 7, info)
        job.run()
        assert job.status == "done"

    @pytest.mark.parametrize(
        "given, result, checkpoint",
        [
            ("d/r.json", "d/r.json", "d/r.sqlite"),
            ("d", "d/exp_7.json", "d/exp_7.sqlite"),
            pytest.param("new" + os.sep, "new/exp_7.json", "new/exp_7.sqlite"),
        ],
        ids=["json-file", "existing-dir", "new-dir-with-separator"],
    )
    def test_job_result_and_checkpoint_paths(self, tmp_path, given, result, checkpoint):
        """A .json path or a directory gives the result and checkpoint. (clause)"""
        (tmp_path / "d").mkdir()
        job = ExperimentJob(make_dataset(), ScriptedApproach(), ExperimentInfo(7, str(tmp_path) + os.sep + given))
        assert (os.fspath(job.result_path), os.fspath(job.checkpoint_path)) == (
            str(tmp_path / result),
            str(tmp_path / checkpoint),
        )

    @pytest.mark.parametrize("given", ["r.txt", "missing"], ids=["txt-extension", "missing-dir-no-separator"])
    def test_job_invalid_result_path_raises(self, tmp_path, given):
        """A result_path neither .json nor a directory raises. (clause)"""
        with pytest.raises(ValueError, match="result_path"):
            ExperimentJob(make_dataset(), ScriptedApproach(), ExperimentInfo(7, str(tmp_path / given)))

    @pytest.mark.parametrize(
        "callbacks",
        [lambda probe: EventLog(), lambda probe: EventLog().to_dict(), lambda probe: [EventLog().to_dict(), probe]],
        ids=["instance", "dict", "mixed-list"],
    )
    def test_job_callbacks_in_any_form_get_fresh_instances(self, tmp_path, callbacks):
        """Callbacks in any form run, each run on fresh instances. (clause)"""
        _clear_log()
        probe = SignalAfter(1000)  # counts the events it sees, never signals
        _job(tmp_path, ScriptedApproach(), callbacks=callbacks(probe)).run()
        assert (len(EventLog.events), probe.count) == (len(SCRIPTED_CALLS), 0)

    @pytest.mark.parametrize(
        "setup, locked, expected",
        [
            (_no_files, False, "not started"),
            (_finished, False, "done"),
            (_no_files, True, "running"),
            (_finished, True, "done"),
            (_interrupted, False, "interrupted"),
            (_raised, False, "crashed"),
            (_garbage, False, "crashed"),
            (_resumed_then_crashed, False, "crashed"),
            (_finished_unsaved, False, "crashed"),
            (_bad_header, False, "crashed"),
        ],
        ids=[
            "no-files",
            "done",
            "locked",
            "done-and-locked",
            "interrupted",
            "search-raised",
            "garbage-checkpoint",
            "resumed-then-crashed",
            "finished-unsaved",
            "bad-header",
        ],
    )
    def test_status_from_files(self, tmp_path, setup, locked, expected):
        """Status is the first state that applies; it creates no lock file. (clause)"""
        setup(tmp_path)
        job = _job(tmp_path, ScriptedApproach())
        with held_lock(tmp_path / "r.lock") if locked else contextlib.nullcontext():
            lock_file = (tmp_path / "r.lock").exists()
            assert job.status == expected
            assert (tmp_path / "r.lock").exists() is lock_file

    def test_status_read_changes_no_file(self, tmp_path):
        """Reading the status of an unfinished job changes no file. (implied)"""
        _interrupted(tmp_path)
        before = _bytes(tmp_path, "r.lock", "r.sqlite")
        assert _job(tmp_path, ScriptedApproach()).status == "interrupted"
        assert (_files(tmp_path), _bytes(tmp_path, "r.lock", "r.sqlite")) == (["r.lock", "r.sqlite"], before)

    @pytest.mark.parametrize("break_locking", [_no_fcntl, _flock_fails], ids=["no-fcntl", "flock-fails"])
    def test_status_without_locking_is_never_running(self, tmp_path, monkeypatch, break_locking):
        """Where files cannot be locked, a running job is not "running". (clause)"""
        break_locking(monkeypatch)
        approach = _StatusProbe()
        job = _job(tmp_path, approach)
        approach.job = job
        with pytest.warns(UserWarning, match="lock"):
            job.run()
        assert approach.seen in ("not started", "crashed")
        assert _files(tmp_path) == ["r.json"]  # and no lock file is left

    def test_lock_of_a_killed_process_is_free(self, tmp_path, monkeypatch):
        """A job whose lock holder was killed is "crashed" and runs again. (implied)"""
        isolate_cache(monkeypatch, tmp_path / "cache")
        _raised(tmp_path)
        holder = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import fcntl, sys, time; f = open(sys.argv[1], 'a'); fcntl.flock(f, fcntl.LOCK_EX); "
                "print('locked', flush=True); time.sleep(60)",
                str(tmp_path / "r.lock"),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert holder.stdout.readline().strip() == "locked"
            assert _job(tmp_path, ScriptedApproach()).status == "running"
        finally:
            holder.kill()
            holder.wait()
        job = _job(tmp_path, ScriptedApproach())
        assert job.status == "crashed"
        with pytest.warns(UserWarning, match="snapshot"):  # it cannot resume, so it restarts
            job.run()
        assert job.status == "done"

    def test_status_during_the_run_does_not_lock(self, tmp_path, monkeypatch):
        """Status inside the running process never flocks the lock file. (regression)"""
        # On NFS, locking the run's own lock file again would release the run's lock.
        approach = _StatusProbe()
        job = _job(tmp_path, approach)
        approach.job = job
        calls = []
        real = fcntl.flock
        monkeypatch.setattr(fcntl, "flock", lambda file, operation: (calls.append(operation), real(file, operation)))
        job.run()
        assert (approach.seen, calls) == ("running", [fcntl.LOCK_EX | fcntl.LOCK_NB])


# With y = X_0^2 on U(0.5, 5), the search at C = 1 and a refit step at 2, the refit improves X_0+C (best
# shift: the mean of x^2 - x, about 6.5) and C (the mean of x^2, about 9.25), but not X_0-C.
_IMPROVED = {"X_0+C": ([2.0], [1.0]), "C": ([2.0], [1.0])}


class TestJobRun:
    @pytest.mark.parametrize(
        "top_k, keep_all_models, improved",
        [(20, True, _IMPROVED), (2, False, {"X_0+C": _IMPROVED["X_0+C"]})],  # C is not in the top 2
        ids=["all-models", "compact-top_k-2"],
    )
    def test_run_saves_same_result_as_evaluate_approach(self, tmp_path, top_k, keep_all_models, improved):
        """run saves the refitted result evaluate_approach returns. (clause)"""
        dataset = make_dataset(settings=refit_with(FitsAt2))
        job = _job(tmp_path, ScriptedApproach(), dataset, top_k=top_k, keep_all_models=keep_all_models)
        job.run()
        expected = dataset.evaluate_approach(
            ScriptedApproach(), initial_seed=7, top_k=top_k, keep_all_models=keep_all_models, verbose=False
        )
        assert _result(tmp_path / "r.json") == result_dict(expected[0])
        assert _refitted(tmp_path / "r.json") == improved
        assert (_files(tmp_path), job.status) == (["r.json"], "done")

    def test_step_budget_needs_the_step_interface(self, tmp_path):
        """A budget on steps with an own search raises before a checkpoint is written. (clause)"""
        job = _job(tmp_path, ScriptedApproach(), dataset=make_dataset(budget=Budget(steps=3)))
        with pytest.raises(ValueError, match="step interface"):
            job.run()
        assert job.status == "not started"

    def test_run_events_describe_the_job(self, tmp_path):
        """Events carry the job's names, limits, seed and experiment id. (clause)"""
        _clear_log()
        _job(tmp_path, ScriptedApproach(), callbacks=EventLog()).run()
        experiment = ExperimentEvent("ds1", "scripted", Budget(), 1e-7, 7)  # no budget; RMSE's default threshold
        assert EventLog.experiments == [("start", experiment), ("end", experiment)]
        assert set(EventLog.ids) == {"ds1_scripted_7"}

    @pytest.mark.parametrize(
        "scope, with_path, expected",
        [
            ("never", False, (0, 0, 0, False)),
            ("experiment", False, (1, 1, 0, False)),
            ("once", False, (1, 1, 0, False)),
            ("once", True, (1, 0, 1, True)),
        ],
        ids=["never", "experiment", "once-no-path", "once-with-path"],
    )
    def test_run_adapts_as_scope_says(self, tmp_path, scope, with_path, expected):
        """Jobs adapt per adaptation_scope; "once" reuses a state path. (clause)"""
        state = tmp_path / "state.json"
        path = str(state) if with_path else None
        first, second = _GridRecorder(scope), _GridRecorder(scope)
        _job(tmp_path, first, name="r0.json", adapted_state_path=path).run()
        _job(tmp_path, second, name="r1.json", adapted_state_path=path).run()
        got = (first.events.count("adapt"), second.events.count("adapt"), len(second.loaded_from), state.exists())
        assert got == expected

    @pytest.mark.parametrize(
        "scope, adaptation_seed, expected",
        [("experiment", 3, 7), ("once", None, 7), ("once", 3, 3)],
        ids=["experiment", "once", "once-given"],
    )
    def test_run_adapts_with_seed(self, tmp_path, scope, adaptation_seed, expected):
        """It adapts with its seed; adaptation_seed wins for "once". (clause)"""
        approach = _GridRecorder(scope)
        _job(tmp_path, approach, adaptation_seed=adaptation_seed).run()
        assert approach.adapt_seeds == [expected]

    def test_run_adapts_on_the_dataset_task(self, tmp_path):
        """An "experiment" job adapts on the dataset's X, knowledge, constraints. (clause)"""
        ds = _task_dataset()
        approach = _GridRecorder("experiment")
        ExperimentJob(ds, approach, ExperimentInfo(seed=0, result_path=str(tmp_path / "r.json"))).run()
        [(X, bk, required, checked)] = approach.adapt_args
        assert X.tolist() == ds.X.tolist()
        assert bk is ds.background_knowledge
        assert [c.to_dict() for c in required] == [c.to_dict() for c in _TASK_REQUIRED]
        assert checked == [True, True, True]
        assert all(a is b for a, b in zip(required, ds.required_constraints))

    def test_lock_is_held_during_adaptation_and_search(self, tmp_path):
        """The job's lock is held while it adapts and searches. (clause)"""
        approach = _LockProbe(tmp_path / "r.lock")
        _job(tmp_path, approach).run()
        assert approach.locked == [("adapt", True), ("search", True)]

    def test_run_done_job_does_nothing(self, tmp_path):
        """Running a done job again does nothing, even while it is locked. (clause)"""
        _finished(tmp_path)
        before = _bytes(tmp_path, "r.json", "r.sqlite")
        approach = ScriptedApproach()
        with held_lock(tmp_path / "r.lock"):
            _job(tmp_path, approach).run()
        assert (approach.seeds, _bytes(tmp_path, "r.json", "r.sqlite")) == ([], before)

    @pytest.mark.parametrize("interrupt", [False, True], ids=["done", "interrupted"])
    def test_rerun_runs_afresh(self, tmp_path, interrupt):
        """rerun runs a done or unfinished job from the start. (clause)"""
        first = _job(tmp_path, SteppedApproach(stop_after_asks=3), callbacks=SignalAfter(3) if interrupt else None)
        with pytest.raises(KeyboardInterrupt) if interrupt else contextlib.nullcontext():
            first.run()
        _clear_log()
        _job(tmp_path, SteppedApproach(stop_after_asks=3), callbacks=EventLog()).run(rerun=True)
        rerun_events = list(EventLog.events)
        _clear_log()
        _job(tmp_path, SteppedApproach(stop_after_asks=3), name="fresh.json", callbacks=EventLog()).run()
        assert rerun_events == EventLog.events
        assert _result(tmp_path / "r.json") == _result(tmp_path / "fresh.json")

    def test_resume_after_interrupt_equals_uninterrupted_run(self, tmp_path):
        """An interrupted job reports its end and resumes on the next run. (clause)"""
        _clear_log()
        with pytest.raises(KeyboardInterrupt):
            _job(tmp_path, SteppedApproach(stop_after_asks=3), callbacks=[SignalAfter(3), EventLog()]).run()
        assert EventLog.ended == ["interrupted"]
        assert [r["path"] for r in EventLog.references] == [str(tmp_path / "r.sqlite")]
        _clear_log()
        _job(tmp_path, SteppedApproach(stop_after_asks=3), callbacks=EventLog()).run()
        assert 0 < len(EventLog.events) < 6  # continued, not restarted: 3 asks of 2 = 6 calls in all
        _job(tmp_path, SteppedApproach(stop_after_asks=3), name="fresh.json").run()
        assert _result(tmp_path / "r.json") == _result(tmp_path / "fresh.json")

    def test_unresumable_job_restarts_with_warning(self, tmp_path):
        """A search-only job restarts afresh with a UserWarning. (clause)"""
        _interrupted(tmp_path)
        with pytest.warns(UserWarning):
            _job(tmp_path, ScriptedApproach()).run()
        _job(tmp_path, ScriptedApproach(), name="fresh.json").run()
        assert _result(tmp_path / "r.json") == _result(tmp_path / "fresh.json")

    @pytest.mark.parametrize(
        "approach, error, ended",
        [
            (lambda: ScriptedApproach(kill_seed=7), KeyboardInterrupt, ["interrupted"]),
            (lambda: ScriptedApproach(kill_seed=7, sig=int(signal.SIGTERM)), KeyboardInterrupt, ["interrupted"]),
            (lambda: ScriptedApproach(raise_seed=7), RuntimeError, []),
        ],
        ids=["sigint", "sigterm", "search-raises"],
    )
    def test_unfinished_run_keeps_checkpoint_and_lock_file(self, tmp_path, approach, error, ended):
        """A stopped run keeps checkpoint and lock file, saves no result. (clause)"""
        # Decided: on_experiment_end is not called when the search raises; the lock file stays.
        _clear_log()
        with pytest.raises(error):
            _job(tmp_path, approach(), callbacks=EventLog()).run()
        assert EventLog.ended == ended
        assert [(tmp_path / n).exists() for n in ("r.json", "r.sqlite", "r.lock")] == [False, True, True]

    @pytest.mark.parametrize(
        "info, keep, reference, files, modes",
        [
            ({}, True, "r.sqlite", ["r.json", "r.sqlite"], {"r.sqlite": "delete"}),
            ({"keep_all_models": False, "top_k": 1}, True, "r.sqlite", ["r.json", "r.sqlite"], {"r.sqlite": "delete"}),
            ({}, False, None, ["r.json"], {}),
        ],
        ids=["keep", "keep-compact", "discard"],
    )
    def test_kept_checkpoint_is_referenced_by_result(self, tmp_path, info, keep, reference, files, modes):
        """keep_checkpoint keeps one compacted file the result refers to. (clause)"""
        _job(tmp_path, ScriptedApproach(), keep_checkpoint=keep, **info).run()
        saved = Results.load(str(tmp_path / "r.json"))[0]
        assert (saved.checkpoint and saved.checkpoint["path"]) == (reference and str(tmp_path / reference))
        assert (_files(tmp_path), _journal_modes(tmp_path)) == (files, modes)  # compacted: no -wal or -shm

    @pytest.mark.parametrize(
        "approach, info, locked, error, match, calls",
        [
            (ScriptedApproach, {}, True, RuntimeError, "process", "seeds"),
            (ScriptedApproach, {"keep_all_models": False, "top_k": 0}, False, ValueError, "top_k", "seeds"),
            (_FailingSetup, {}, False, RuntimeError, "setup failed", "events"),  # detail: adapts before it deletes
        ],
        ids=["locked", "compact-top_k-0", "failing-setup"],
    )
    def test_failed_rerun_changes_no_file(self, tmp_path, approach, info, locked, error, match, calls):
        """A rerun that fails changes no file and searches nothing. (clause)"""
        _finished(tmp_path)
        before = _bytes(tmp_path, "r.json", "r.sqlite")
        approach = approach()
        with held_lock(tmp_path / "r.lock") if locked else contextlib.nullcontext():
            with pytest.raises(error, match=match):
                _job(tmp_path, approach, **info).run(rerun=True)
        assert (getattr(approach, calls), _bytes(tmp_path, "r.json", "r.sqlite")) == ([], before)

    @pytest.mark.parametrize(
        "other",
        [
            lambda tmp_path: _job(tmp_path, SteppedApproach(), dataset=make_dataset(budget=50)),
            lambda tmp_path: ExperimentJob(
                make_dataset(),
                SteppedApproach(stop_after_asks=5),
                ExperimentInfo(seed=8, result_path=str(tmp_path / "r.json")),
            ),  # stops by itself: the dataset sets no budget
            lambda tmp_path: _job(tmp_path, SteppedApproach(), dataset=_other_data_dataset()),
        ],
        ids=["other-limits", "other-seed", "other-data"],
    )
    def test_run_checkpoint_of_other_settings_raises(self, tmp_path, other):
        """Resuming a checkpoint of other limits, seed or data raises. (clause)"""
        with pytest.raises(KeyboardInterrupt):
            _job(tmp_path, SteppedApproach(), callbacks=SignalAfter(3)).run()
        before = _bytes(tmp_path, "r.sqlite")
        with pytest.raises(ValueError, match="checkpoint"):
            other(tmp_path).run()
        assert _bytes(tmp_path, "r.sqlite") == before

    def test_finished_checkpoint_of_other_ranking_raises(self, tmp_path):
        """A finished checkpoint scored by another ranking is not saved as this job's result. (regression)"""
        # Regression: a BED copy of the dataset, which keeps its name, got the RMSE run's result.
        _finished_unsaved(tmp_path)
        before = _bytes(tmp_path, "r.sqlite")
        with pytest.raises(ValueError, match="another ranking"):
            _job(tmp_path, ScriptedApproach(), make_dataset().replace(ranking_function="bed")).run()
        assert _bytes(tmp_path, "r.sqlite") == before
        assert not (tmp_path / "r.json").exists()

    @pytest.mark.parametrize("keep_all_models", [True, False], ids=["full", "compact"])
    def test_finished_checkpoint_gives_result_without_running(self, tmp_path, keep_all_models):
        """A finished checkpoint is refitted into the result, not rerun. (detail)"""
        dataset, approach = make_dataset(settings=refit_with(FitsAt2)), ScriptedApproach()
        _job(tmp_path, ScriptedApproach(), dataset, keep_checkpoint=True).run()
        os.remove(tmp_path / "r.json")  # as if killed while saving its result
        _job(tmp_path, approach, dataset, keep_all_models=keep_all_models).run()
        _job(tmp_path, ScriptedApproach(), dataset, name="fresh.json", keep_all_models=keep_all_models).run()
        assert (approach.seeds, _result(tmp_path / "r.json")) == ([], _result(tmp_path / "fresh.json"))
        assert _refitted(tmp_path / "r.json") == _IMPROVED
        saved = Results.load(str(tmp_path / "r.json"))[0]
        assert (saved.checkpoint, (tmp_path / "r.sqlite").exists()) == (None, False)  # deleted, as when uninterrupted

    @pytest.mark.parametrize(
        "case, scored, info",
        [
            ("fresh", True, {}),
            ("finished-checkpoint", True, {}),
            ("disabled-via-dict", False, {}),
            ("noisy", True, {"noise_level": 0.1}),  # the test split stays clean
        ],
        ids=["fresh", "finished-checkpoint", "disabled-via-dict", "noisy"],
    )
    def test_saved_result_has_test_score(self, tmp_path, monkeypatch, case, scored, info):
        """The saved result carries the test-split score, as settings.holdout says. (clause)"""
        isolate_cache(monkeypatch, tmp_path)

        def dataset(**holdout):
            return Dataset.from_samplers(
                ground_truth=["X_0", "*", "X_0"], samplers=[UniformSampling(0.5, 5.0)], n_samples=16, n_test=8,
                seed=1, dataset_name="ds1", benchmark="unit_test", version="1.0.0",
                settings=Settings(holdout=holdout, refit={"enabled": False}),
            )  # fmt: skip

        if case == "finished-checkpoint":  # an unscored finished run, killed while saving its result
            _job(tmp_path, ScriptedApproach(), dataset(enabled=False).to_dict(), keep_checkpoint=True).run()
            os.remove(tmp_path / "r.json")
        given = dataset(enabled=False).to_dict() if case == "disabled-via-dict" else dataset()
        _job(tmp_path, ScriptedApproach(), given, **info).run()
        saved = Results.load(str(tmp_path / "r.json"))[0]
        assert ("test_rmse" in saved.augmentations) is scored
        if scored:
            dataset().holdout_metric(seed=7, name="by_hand").write_results(saved)
            expected = saved.augmentations["by_hand"]["best_value"]
            assert saved.augmentations["test_rmse"]["best_value"] == pytest.approx(expected)

    @pytest.mark.parametrize(
        "removed, rerun",
        [(["r.lock"], False), ([], False), (["r.lock"], True)],
        ids=["plain", "plain-lock-file-kept", "rerun"],
    )
    def test_job_finished_while_taking_the_lock(self, tmp_path, monkeypatch, removed, rerun):
        """Finished by another process meanwhile: run skips, rerun raises. (detail)"""
        _finished(tmp_path)
        os.replace(tmp_path / "r.json", tmp_path / "done.json")
        os.replace(tmp_path / "r.sqlite", tmp_path / "done.sqlite")

        def finish():  # as the other process saving its result: result back, lock file deleted
            os.replace(tmp_path / "done.json", tmp_path / "r.json")
            os.replace(tmp_path / "done.sqlite", tmp_path / "r.sqlite")
            for name in removed:
                os.remove(tmp_path / name)

        _before_lock(monkeypatch, finish)
        approach = ScriptedApproach()
        with pytest.raises(RuntimeError, match="finished") if rerun else contextlib.nullcontext():
            _job(tmp_path, approach).run(rerun=rerun)
        assert (approach.seeds, _files(tmp_path)) == ([], ["r.json", "r.sqlite"])

    def test_failed_result_save_keeps_checkpoint(self, tmp_path, monkeypatch):
        """An error while saving the result keeps the checkpoint. (implied)"""

        def disk_full(*args, **kwargs):
            raise OSError("No space left on device")

        job = _job(tmp_path, ScriptedApproach())
        monkeypatch.setattr(os, "replace", disk_full)  # the last step of an atomic save
        monkeypatch.setattr(os, "rename", disk_full)
        with pytest.raises(OSError, match="No space"):
            job.run()
        assert (job.status != "done", (tmp_path / "r.sqlite").exists()) == (True, True)


class TestJobExtend:
    @pytest.mark.parametrize(
        "interrupt, info",
        [(False, {}), (True, {}), (False, {"keep_all_models": False, "top_k": 2}), (False, {"noise_level": 0.1})],
        ids=["done-kept", "interrupted", "done-compact", "noisy"],
    )  # noisy: on the clean data the checkpoint would hold other data and resuming would raise
    def test_extend_continues_run_to_new_budget(self, tmp_path, interrupt, info):
        """extend continues to new limits without the job's callbacks. (clause)"""
        callbacks = [EventLog(), SignalAfter(3)] if interrupt else [EventLog()]
        job = _budget_job(tmp_path, callbacks=callbacks, **info)
        with pytest.raises(KeyboardInterrupt) if interrupt else contextlib.nullcontext():
            job.run()
        _clear_log()
        job.extend(budget=10, success_threshold=5e-8)  # below RMSE's default 1e-7, met by no candidate
        assert EventLog.events == []
        assert (_files(tmp_path), _journal_modes(tmp_path)) == (["r.json", "r.sqlite"], {"r.sqlite": "delete"})
        _budget_job(tmp_path, budget=10, keep_checkpoint=False, name="fresh.json", **info).run()
        extended = Results.load(str(tmp_path / "r.json"))[0]
        assert (extended.limits[-1]["budget"]["proposed"], extended.limits[-1]["success_threshold"]) == (10, 5e-8)
        assert {**_result(tmp_path / "r.json"), "checkpoint": None, "success_threshold": None} == {
            **_result(tmp_path / "fresh.json"),
            "success_threshold": None,
        }
        again = SteppedApproach()
        _budget_job(tmp_path, approach=again).run()
        assert (job.status, again.started) == ("done", False)

    def test_interrupted_extension_keeps_done_result(self, tmp_path):
        """A done job keeps its result until its extension finishes. (clause)"""
        job = _budget_job(tmp_path)
        job.run()
        before = _bytes(tmp_path, "r.json")
        with pytest.raises(KeyboardInterrupt):
            job.extend(budget=10, callbacks=SignalAfter(1))
        assert (_bytes(tmp_path, "r.json"), job.status, (tmp_path / "r.sqlite").exists()) == (before, "done", True)

    def test_extend_uses_adapted_state_and_snapshot_interval(self, tmp_path):
        """run and extend use the saved "once" state and the interval. (clause)"""
        approach = OnceApproach()
        state = str(tmp_path / "state.json")
        job = _budget_job(tmp_path, approach=approach, adapted_state_path=state, snapshot_interval=60.0)
        job.run()
        run_interval = approach.evaluator.snapshot_interval
        approach.events.clear()
        job.extend(budget=10)
        assert (run_interval, approach.events, approach.evaluator.snapshot_interval) == (60.0, ["load"], 60.0)

    def test_extend_adapts_with_adaptation_seed(self, tmp_path):
        """Without a saved state, extend adapts with the seed run used. (clause)"""
        approach = OnceApproach()
        job = _budget_job(tmp_path, approach=approach, adaptation_seed=3)
        job.run()
        job.extend(budget=10)
        assert approach.adapt_seeds == [3, 3]

    @pytest.mark.parametrize(
        "run_first, keep, locked, error, match",
        [
            (False, True, False, ValueError, "never started"),
            (True, False, False, ValueError, "checkpoint"),
            (True, True, True, RuntimeError, "process"),
        ],
        ids=["never-started", "done-not-kept", "locked"],
    )
    def test_extend_without_checkpoint_or_while_locked_raises(self, tmp_path, run_first, keep, locked, error, match):
        """No checkpoint raises ValueError, a locked job RuntimeError. (clause)"""
        job = _budget_job(tmp_path, keep_checkpoint=keep)
        if run_first:
            job.run()
        with held_lock(tmp_path / "r.lock") if locked else contextlib.nullcontext():
            with pytest.raises(error, match=match):
                job.extend(budget=10)


class TestGridSetup:
    @pytest.mark.parametrize(
        "datasets, approaches, pairs",
        [
            (lambda: make_dataset(), lambda: ScriptedApproach(), [("scripted", "ds1")]),
            (
                lambda: [make_dataset("ds1"), make_dataset("ds2")],
                lambda: ScriptedApproach(),
                [("scripted", "ds1"), ("scripted", "ds2")],
            ),
            (
                lambda: Benchmark("bench", datasets=[make_dataset("ds1"), make_dataset("ds2")]),
                lambda: ScriptedApproach(),
                [("scripted", "bench_1"), ("scripted", "bench_2")],  # Benchmark names them <name>_<i>
            ),
            (
                lambda: [
                    Benchmark("bench", datasets=[make_dataset("ds1"), make_dataset("ds2")]),
                    make_dataset("ds3"),
                ],
                lambda: ScriptedApproach(),
                [("scripted", "bench_1"), ("scripted", "bench_2"), ("scripted", "ds3")],
            ),
            (
                lambda: make_dataset(),
                lambda: [ScriptedApproach(), SteppedApproach()],
                [("scripted", "ds1"), ("stepped", "ds1")],
            ),
        ],
        ids=["dataset", "list", "benchmark-of-2", "mixed-list", "approach-list"],
    )
    def test_grid_accepts_single_list_or_benchmark(self, tmp_path, capsys, datasets, approaches, pairs):
        """Datasets/benchmarks and approaches may be single or lists. (clause)"""
        given = datasets(), approaches()
        capsys.readouterr()
        grid = ExperimentGrid(*given, 2, str(tmp_path / "run"), initial_seed=7)
        assert capsys.readouterr().out == ""  # adding a benchmark lists nothing
        jobs = grid.jobs(state="remaining")
        assert (sorted({(j.approach_name, j.dataset_name) for j in jobs}), len(jobs)) == (pairs, 2 * len(pairs))

    def test_grid_defaults(self, tmp_path):
        """Seeds start at 0; jobs get the documented default settings. (clause)"""
        grid = ExperimentGrid(make_dataset(), ScriptedApproach(), 2, str(tmp_path / "run"))
        jobs = grid.jobs(state="remaining")
        assert [job.seed for job in jobs] == [0, 1]
        assert dataclasses.replace(jobs[0].info, result_path=None) == ExperimentInfo(
            0, None, 100, None, False, 300.0, False
        )

    @pytest.mark.parametrize(
        "get, expected",
        [
            pytest.param(
                lambda job: os.fspath(job.result_path),
                "runs/ds1/OnceAp/exp_7.json",
                id="results_dir",
            ),
            pytest.param(lambda job: job.info.adapted_state_path, "s.pkl", id="adapted_states"),
        ],
    )
    def test_grid_relative_paths_are_made_absolute(self, tmp_path, monkeypatch, get, expected):
        """Relative results_dir and state paths are made absolute. (clause)"""
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path)
        grid = ExperimentGrid(
            make_dataset(), _OnceProGED(name="OnceAp"), 1, "runs", initial_seed=7,
            adapted_states=AdaptedState("s.pkl"),
        )  # fmt: skip
        monkeypatch.chdir(tmp_path / "elsewhere")
        assert get(grid.build_job("ds1", "OnceAp", 7)) == str(tmp_path / expected)

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            pytest.param(lambda: dict(keep_all_models=False, top_k=0), ValueError, "top_k", id="compact-top_k-0"),
            pytest.param(lambda: dict(datasets=[_scope_all("refit")]), ValueError, "refit.scope.*keep_all_models=True", id="refit-all"),
            pytest.param(lambda: dict(datasets=[_scope_all("holdout")]), ValueError, "holdout.scope.*keep_all_models=True", id="holdout-all"),
            pytest.param(lambda: dict(snapshot_interval=0), ValueError, "snapshot_interval", id="snapshot-0"),
            pytest.param(lambda: dict(snapshot_interval=-1.0), ValueError, "snapshot_interval", id="snapshot-neg"),
            pytest.param(lambda: dict(datasets=[make_dataset(), make_dataset()]), ValueError, "ds1", id="dup-dataset"),
            pytest.param(
                lambda: dict(approaches=[ScriptedApproach(), ScriptedApproach()]), ValueError, "scripted",
                id="dup-approach",
            ),
            pytest.param(
                lambda: dict(datasets=[make_dataset(), "ds2"]), TypeError, "(?i)dataset", id="wrong-type",
            ),
            pytest.param(
                lambda: dict(num_experiments=0), ValueError, "num_experiments", id="num_experiments-0",
            ),
        ],
    )  # fmt: skip
    def test_grid_invalid_arguments_raise(self, tmp_path, kwargs, error, match):
        """Invalid grid arguments raise, naming the problem. (clause)"""
        with pytest.raises(error, match=match):
            make_grid(str(tmp_path / "run"), **{"approaches": [ScriptedApproach()], **kwargs()})

    @pytest.mark.parametrize("section", ["refit", "holdout"])
    def test_scope_all_needs_all_models(self, tmp_path, section):
        """A job raises before its search; with all models, or turned off, it is fine. (regression)"""
        with pytest.raises(ValueError, match=f"{section}.scope.*keep_all_models=True"):
            _job(tmp_path, ScriptedApproach(), _scope_all(section)).run()
        assert not (tmp_path / "r.sqlite").exists()
        make_grid(str(tmp_path / "a"), datasets=[_scope_all(section)], keep_all_models=True)
        make_grid(str(tmp_path / "b"), datasets=[_scope_all(section, enabled=False)])

    @pytest.mark.parametrize("command", ["run", "extend"])
    def test_scope_all_keeps_a_finished_checkpoint(self, tmp_path, command):
        """A finished run is not saved without its other models or its refit. (regression)"""
        kept = dict(keep_checkpoint=True, keep_all_models=True)
        _job(tmp_path, SteppedApproach(), _scope_all("refit"), **kept).run()
        os.remove(tmp_path / "r.json")  # as if killed while saving
        before = _bytes(tmp_path, "r.sqlite")
        job = _job(tmp_path, SteppedApproach(), _scope_all("refit"))
        with pytest.raises(ValueError, match="refit.scope.*keep_all_models=True"):
            job.run() if command == "run" else job.extend(budget=5)
        assert (_bytes(tmp_path, "r.sqlite"), (tmp_path / "r.json").exists()) == (before, False)

    @pytest.mark.parametrize(
        "add, expected",
        [
            (
                lambda grid: grid.add_approach(SteppedApproach()),
                [("scripted", "ds1", 7), ("scripted", "ds1", 8), ("stepped", "ds1", 7), ("stepped", "ds1", 8)],
            ),
            (
                lambda grid: grid.add_dataset(make_dataset("ds2")),
                [("scripted", "ds1", 7), ("scripted", "ds1", 8), ("scripted", "ds2", 7), ("scripted", "ds2", 8)],
            ),
            (
                lambda grid: grid.add_dataset(Benchmark("bench", datasets=[make_dataset("ds2"), make_dataset("ds3")])),
                [
                    ("scripted", "ds1", 7), ("scripted", "ds1", 8), ("scripted", "bench_1", 7),
                    ("scripted", "bench_1", 8), ("scripted", "bench_2", 7), ("scripted", "bench_2", 8),
                ],
            ),
        ],
        ids=["approach", "dataset", "benchmark"],
    )  # fmt: skip
    def test_add_extends_a_loaded_grid(self, tmp_path, add, expected):
        """add_approach / add_dataset extend a loaded grid. (clause)"""
        run = str(tmp_path / "run")
        grid = ExperimentGrid.from_dict(make_grid(run, approaches=[ScriptedApproach()]).to_dict(), results_dir=run)
        add(grid)
        assert _triples(grid) == expected

    @pytest.mark.parametrize(
        "add, error, match",
        [
            pytest.param(lambda grid: grid.add_approach(ScriptedApproach()), ValueError, "scripted", id="dup-approach"),
            pytest.param(
                lambda grid: grid.add_approach(_GridRecorder("sometimes")), ValueError, "adaptation_scope",
                id="bad-scope",
            ),
            pytest.param(lambda grid: grid.add_dataset(make_dataset()), ValueError, "ds1", id="dup-dataset"),
            pytest.param(
                lambda grid: grid.add_dataset([make_dataset("ds2")]), TypeError, "(?i)dataset", id="wrong-type",
            ),
        ],
    )  # fmt: skip
    def test_add_invalid_raises(self, tmp_path, add, error, match):
        """Duplicate names, a bad scope or a wrong type raise. (clause)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        with pytest.raises(error, match=match):
            add(grid)

    @pytest.mark.parametrize(
        "datasets, clash, match",
        [
            ([make_dataset("ow_b")], lambda: None, "ow_b"),
            ([make_dataset("ow_x")], lambda: _ow_array("ow_b", offset=5.0).to_dict(), r"data_cache\.remove"),
        ],
        ids=["duplicate-name", "other-cached-data"],
    )
    def test_add_benchmark_adds_nothing_if_one_raises(self, tmp_path, monkeypatch, datasets, clash, match):
        """If one dataset of a benchmark raises, none is added. (clause)"""
        isolate_cache(monkeypatch, tmp_path)
        grid = make_grid(str(tmp_path / "run"), datasets=datasets, approaches=[ScriptedApproach()])
        before = _triples(grid)
        clash()  # cache holds other data under the second dataset's name, or nothing
        benchmark = Benchmark("ow_bench", datasets=[("ow_a", _ow_array("ow_a")), ("ow_b", _ow_array("ow_b"))])
        with pytest.raises(ValueError, match=match):
            grid.add_dataset(benchmark)
        assert _triples(grid) == before

    @pytest.mark.parametrize(
        "fill, cached",
        [
            (lambda grid, tmp_path: grid.materialize_data(), True),
            (lambda grid, tmp_path: grid.save_commands(str(tmp_path / "cmds.txt")), True),
            (lambda grid, tmp_path: grid.save_commands(str(tmp_path / "cmds.txt"), materialize_data=False), False),
            (lambda grid, tmp_path: grid.jobs(), False),
        ],
        ids=["materialize_data", "save_commands", "save_commands-disabled", "jobs"],
    )
    def test_data_is_cached_unless_disabled(self, tmp_path, monkeypatch, fill, cached):
        """save_commands caches the data unless disabled; jobs never. (clause)"""
        isolate_cache(monkeypatch, tmp_path)
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        assert not data_cache.dataset_path("unit_test", "1.0.0", "ds1").exists()
        fill(grid, tmp_path)
        assert data_cache.dataset_path("unit_test", "1.0.0", "ds1").exists() is cached

    def test_materialize_data_without_source_or_cache_raises(self, tmp_path, monkeypatch):
        """A dataset with no data_source and no cached data raises. (clause)"""
        isolate_cache(monkeypatch, tmp_path)
        grid = make_grid(str(tmp_path / "run"), datasets=[_array_dataset()], approaches=[ScriptedApproach()])
        data_cache.remove("unit_test")
        with pytest.raises(FileNotFoundError, match="arr"):
            grid.materialize_data()


class TestGridAdapt:
    @pytest.mark.parametrize(
        "existing, force, expected",
        [(False, False, [64, 1]), (True, False, "OLD"), (True, True, [64, 1])],
        ids=["missing", "exists", "exists-force"],
    )
    def test_adapt_one_adapts_and_saves_state(self, tmp_path, existing, force, expected):
        """adapt_one saves a missing state, overwrites only with force. (clause)"""
        state = tmp_path / "s.json"
        if existing:
            state.write_text("OLD")
        grid = _recorder_grid(tmp_path, {"ds1": str(state)})
        if force:
            grid.adapt_one("recorder", "ds1", force=True)
        else:
            grid.adapt_one("recorder", "ds1")  # force=False is the default
        assert _state_content(state) == expected

    @pytest.mark.parametrize(
        "scope, listed", [("experiment", True), ("once", False)], ids=["experiment-scope", "no-state-path"]
    )
    def test_adapt_one_does_nothing_for_unlisted_or_non_once(self, tmp_path, scope, listed):
        """A non-"once" approach or a pair without state path is a no-op. (clause)"""
        grid = _recorder_grid(tmp_path, {"ds1": str(tmp_path / "s.json")} if listed else None, scope=scope)
        before = _tree(tmp_path)
        grid.adapt_one("recorder", "ds1")
        assert _tree(tmp_path) == before

    @pytest.mark.parametrize(
        "states, approach, dataset",
        [
            pytest.param(None, "Nope", "ds1", id="unknown-approach"),
            pytest.param({"ds1": "a.json", "zz": "b.json"}, "recorder", "zz", id="unknown-dataset-listed"),
            pytest.param(None, "recorder", "zz", id="unknown-dataset"),
        ],
    )
    def test_adapt_one_unknown_name_raises(self, tmp_path, monkeypatch, states, approach, dataset):
        """An unknown approach or dataset name raises KeyError. (clause)"""
        monkeypatch.chdir(tmp_path)
        grid = _recorder_grid(tmp_path, states)
        with pytest.raises(KeyError, match="Nope|zz"):
            grid.adapt_one(approach, dataset)

    def test_adapt_if_missing_adapts_only_missing_pairs(self, tmp_path):
        """adapt_if_missing adapts only pairs whose state is missing. (clause)"""
        a, b = tmp_path / "a.json", tmp_path / "b.json"
        a.write_text("OLD")
        datasets = [make_dataset("ds1"), make_dataset("ds2")]
        grid = _recorder_grid(tmp_path, {"ds1": str(a), "ds2": str(b)}, datasets=datasets)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # distinct state paths warn nothing
            grid.adapt_if_missing()
        assert (_state_content(a), _state_content(b)) == ("OLD", [64, 1])

    @pytest.mark.parametrize("num_variables, warns", [(1, False), (2, True)], ids=["same-library", "other-library"])
    def test_shared_state_adapts_on_first_dataset(self, tmp_path, num_variables, warns):
        """It adapts on the first dataset; warns only if libraries differ. (clause)"""
        # Own names: the session's data cache already holds other data for "ds1" ... "ds3".
        first, second = _sized_dataset("shared1", 64), _sized_dataset(f"shared{num_variables}v", 32, num_variables)
        state = tmp_path / "s.json"
        grid = make_grid(
            str(tmp_path / "run"), datasets=[first, second], approaches=[_GridRecorder("once")],
            adapted_states=AdaptedState(str(state)),
        )  # fmt: skip
        of_commands = _warnings_of(grid.save_commands, str(tmp_path / "c.txt"), materialize_data=False)
        of_adapt = _warnings_of(grid.adapt_if_missing)
        assert _state_content(state) == [64, 1]
        assert [second.dataset_name in message for message in of_commands] == [True] * warns
        assert [second.dataset_name in message for message in of_adapt] == [True] * warns

    @pytest.mark.parametrize(
        "adapt, rows",
        [
            (lambda grid: grid.adapt_if_missing(), 32),
            (lambda grid: grid.adapt_one("recorder", "o1"), 64),
            (lambda grid: grid.build_job("o1", "recorder", 7).run(), 64),
        ],
        ids=["adapt_if_missing", "adapt_one", "job"],
    )
    def test_shared_state_dataset_and_seed(self, tmp_path, adapt, rows):
        """adapt_if_missing uses the first dataset listed, others their own. (clause)"""
        adapt(_shared_state_grid(tmp_path))
        record = json.loads((tmp_path / "s.json").read_text())
        assert (record["X_shape"], record["seed"]) == ([rows, 1], 8)  # always the first seed listed

    @pytest.mark.parametrize("old_format", [False, True], ids=["current", "library-at-top-level"])
    def test_states_of_single_datasets_do_not_warn(self, tmp_path, old_format):
        """Datasets with other symbols and their own states give no warning. (clause)"""
        datasets = [_sized_dataset("own1", 64), _sized_dataset("own2", 32, 2)]
        states = [AdaptedState(str(tmp_path / f"{d.dataset_name}.json"), dataset=d.dataset_name) for d in datasets]
        grid = make_grid(
            str(tmp_path / "run"), datasets=datasets, approaches=[_GridRecorder("once")], adapted_states=states
        )
        if old_format:  # as in dataset configs before format 4
            for config in grid.datasets.values():
                config["symbol_library"] = config.pop("background_knowledge")["symbol_library"]
        assert _warnings_of(grid.save_commands, str(tmp_path / "c.txt"), materialize_data=False) == []

    def test_adapt_if_missing_adapts_each_state_on_its_first_dataset(self, tmp_path):
        """A dataset's other states are not adapted on it, but on their own first one. (clause)"""
        datasets = [_sized_dataset("o1", 64), _sized_dataset("o2", 32)]
        states = [
            AdaptedState(str(tmp_path / "a.json"), dataset="o1", seed=7),
            AdaptedState(str(tmp_path / "b.json"), dataset=["o2", "o1"], seed=8),
        ]
        make_grid(
            str(tmp_path / "run"), datasets=datasets, approaches=[_GridRecorder("once")], adapted_states=states
        ).adapt_if_missing()
        assert [_state_content(tmp_path / name) for name in ("a.json", "b.json")] == [[64, 1], [32, 1]]

    @pytest.mark.parametrize(
        "scope, seeds, warns",
        [("once", (0, [1, 2]), True), ("once", (7, 0), False), ("experiment", (7, 0), False)],
        ids=["none-used", "one-used", "no-once-approach"],
    )
    def test_warns_if_no_state_is_used(self, tmp_path, scope, seeds, warns):
        """One warning if no run uses any state; some unused are silent. (clause)"""
        states = [AdaptedState(str(tmp_path / f"{i}.state"), seed=seed) for i, seed in enumerate(seeds)]
        grid = make_grid(str(tmp_path / "run"), approaches=[_GridRecorder(scope)], adapted_states=states)
        of_commands = _warnings_of(grid.save_commands, str(tmp_path / "c.txt"), materialize_data=False)
        of_adapt = _warnings_of(grid.adapt_if_missing)
        assert ["adapted_states" in message for message in of_commands] == [True] * warns
        assert ["adapted_states" in message for message in of_adapt] == [True] * warns

    @pytest.mark.parametrize(
        "states, expected",
        [
            (lambda: [AdaptedState("a")], [("a", 7)] * 6),
            (lambda: [{"path": "a", "approach": "recorder", "dataset": "ds1"}], [("a", 7)] * 3 + [(None, None)] * 3),
            (lambda: [AdaptedState("a", seed=[8, 9]), AdaptedState("b", seed=7)], [("b", 7), ("a", 8), ("a", 8)] * 2),
            (lambda: [AdaptedState("a", seed=[3, 9, 8])], [(None, None), ("a", 9), ("a", 9)] * 2),
            (lambda: [AdaptedState("a", "recorder", "ds2", 7)], [(None, None)] * 3 + [("a", 7)] + [(None, None)] * 2),
            (
                lambda: [AdaptedState("a", dataset="ds2", seed=9), AdaptedState("a", dataset="ds1", seed=7)],
                [("a", 9), (None, None), (None, None), (None, None), (None, None), ("a", 9)],
            ),
        ],
        ids=["all", "dict", "seed-groups", "listed-order", "one-run", "two-entries-one-path"],
    )
    def test_states_select_runs(self, tmp_path, monkeypatch, states, expected):
        """A run gets the state that selects it and that state's first seed. (clause)"""
        monkeypatch.chdir(tmp_path)
        datasets = [make_dataset("ds1"), make_dataset("ds2")]
        approaches = [ScriptedApproach(), _GridRecorder("once")]
        grid = make_grid(str(tmp_path / "run"), datasets=datasets, approaches=approaches, num_experiments=3,
                         adapted_states=states())  # fmt: skip
        infos = [job.info for job in grid.jobs()]
        got = [(i.adapted_state_path and os.path.basename(i.adapted_state_path), i.adaptation_seed) for i in infos]
        assert got == [(None, None)] * 6 + expected  # "scripted" does not adapt once

    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, {"a.state": "OLD", "b.state": 9}),
            ({"force": True}, {"a.state": 7, "b.state": 9}),
            ({"seed": 8, "force": True}, {"a.state": 7}),
        ],
        ids=["every-state", "force", "one-seed"],
    )
    def test_adapt_one_adapts_the_states_of_the_seeds(self, tmp_path, kwargs, expected):
        """All the pair's states or that of one seed, with its first seed. (clause)"""
        (tmp_path / "a.state").write_text("OLD")
        states = [AdaptedState(str(tmp_path / "a.state"), seed=[7, 8]), AdaptedState(str(tmp_path / "b.state"), seed=9)]
        grid = make_grid(str(tmp_path / "run"), approaches=[_GridRecorder("once")], num_experiments=3,
                         adapted_states=states)  # fmt: skip
        grid.adapt_one("recorder", "ds1", **kwargs)
        assert _state_seeds(tmp_path) == expected

    def test_adapt_one_unknown_seed_raises(self, tmp_path):
        """A seed outside the grid raises ValueError. (clause)"""
        with pytest.raises(ValueError, match="seed 9"):
            _recorder_grid(tmp_path, {"ds1": str(tmp_path / "s.state")}).adapt_one("recorder", "ds1", seed=9)

    @pytest.mark.parametrize(
        "states, error, match",
        [
            (lambda: [AdaptedState("a"), AdaptedState("b", seed=7)], ValueError, "same runs"),
            (
                lambda: [AdaptedState("a", dataset=["ds1", "ds2"]), AdaptedState("b", "recorder", "ds2")],
                ValueError,
                "same runs",
            ),
            (lambda: {"recorder": {"ds1": "a"}}, TypeError, "AdaptedState"),
            (lambda: [{"path": "a", "datset": "ds1"}], TypeError, "datset"),
            (lambda: [{"approach": "recorder"}], TypeError, "path"),
            (lambda: [AdaptedState("a", dataset=[make_dataset()])], TypeError, "dataset"),
            (lambda: [AdaptedState("a", approach=ScriptedApproach())], TypeError, "approach"),
        ],
        ids=[
            "all-and-one",
            "one-common-dataset",
            "dict-of-2.0",
            "misspelled-key",
            "no-path",
            "dataset-object",
            "approach-object",
        ],
    )
    def test_invalid_adapted_states_raise(self, tmp_path, states, error, match):
        """States for the same run raise ValueError, other objects TypeError. (clause)"""
        with pytest.raises(error, match=match):
            make_grid(str(tmp_path / "run"), approaches=[_GridRecorder("once")], adapted_states=states())

    @pytest.mark.parametrize("field", ["approach", "dataset"])
    @pytest.mark.parametrize(
        "call",
        [lambda grid, path: grid.adapt_if_missing(), lambda grid, path: grid.save_commands(path)],
        ids=["adapt_if_missing", "save_commands"],
    )
    def test_state_for_unknown_name_raises(self, tmp_path, call, field):
        """A state for a name that is not in the grid raises ValueError. (clause)"""
        state = AdaptedState("a", **{field: "nope"})
        grid = make_grid(str(tmp_path / "run"), approaches=[_GridRecorder("once")], adapted_states=state)
        with pytest.raises(ValueError, match="nope"):
            call(grid, str(tmp_path / "c.txt"))


class TestGridJobs:
    @pytest.mark.parametrize(
        "callbacks, n_logs",
        [(lambda: EventLog(), 1), (lambda: [EventLog(), EventLog()], 2)],
        ids=["one-callback", "callback-list"],
    )
    def test_build_job_paths_and_settings(self, tmp_path, callbacks, n_logs):
        """build_job places the result and passes the grid settings. (clause)"""
        grid = make_grid(
            str(tmp_path / "run"), approaches=[ScriptedApproach()], top_k=5, keep_checkpoint=True,
            snapshot_interval=60.0, keep_all_models=False, callbacks=callbacks(),
        )  # fmt: skip
        job = grid.build_job("ds1", "scripted", 8)
        assert os.fspath(job.result_path) == str(tmp_path / "run" / "ds1" / "scripted" / "exp_8.json")
        assert dataclasses.replace(job.info, result_path=None) == ExperimentInfo(8, None, 5, None, True, 60.0, False)
        _clear_log()
        job.run()
        assert len(EventLog.events) == n_logs * len(SCRIPTED_CALLS)  # every callback sees every call

    @pytest.mark.parametrize(
        "dataset, approach",
        [
            pytest.param("zz", "scripted", id="dataset"),
            pytest.param("ds1", "zz", id="approach"),
        ],
    )
    def test_build_job_unknown_name_raises(self, tmp_path, dataset, approach):
        """An unknown dataset or approach name raises KeyError. (clause)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        with pytest.raises(KeyError, match="zz"):
            grid.build_job(dataset, approach, 7)

    @pytest.mark.parametrize("seed", [6, 9], ids=["below", "above"])
    def test_build_job_seed_outside_grid_raises(self, tmp_path, seed):
        """A seed outside initial_seed .. +num_experiments-1 raises. (clause)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        with pytest.raises(ValueError, match="seed"):
            grid.build_job("ds1", "scripted", seed)

    @pytest.mark.parametrize(
        "grid_kwargs, key, expected",
        [
            (
                {"datasets": [make_dataset("ds1"), make_dataset("ds2")], "approaches": [ScriptedApproach(), SteppedApproach()]},
                lambda j: (j.approach_name, j.dataset_name, j.seed),
                [
                    ("scripted", "ds1", 7), ("scripted", "ds1", 8), ("scripted", "ds2", 7), ("scripted", "ds2", 8),
                    ("stepped", "ds1", 7), ("stepped", "ds1", 8), ("stepped", "ds2", 7), ("stepped", "ds2", 8),
                ],
            ),
            (
                {"approaches": [ScriptedApproach()], "noise_levels": [0, 0.1]},
                lambda j: (j.info.noise_level, j.seed),
                [(0.0, 7), (0.0, 8), (0.1, 7), (0.1, 8)],
            ),
            (
                {"approaches": [ScriptedApproach()], "num_experiments": 1, "noise_levels": [0, 0.1, 0.01],
                 "noise_kinds": ["laplace", "gaussian"]},
                lambda j: (j.info.noise_level, j.info.noise_kind if j.info.noise_level else "none"),
                [(0.0, "none"), (0.1, "laplace"), (0.01, "laplace"), (0.1, "gaussian"), (0.01, "gaussian")],
            ),
        ],
        ids=["datasets-approaches-seeds", "clean-before-noise", "kind-then-level-in-grid-order"],
    )  # fmt: skip
    def test_jobs_covers_cross_product_in_order(self, tmp_path, grid_kwargs, key, expected):
        """Every job, by approach, dataset, noise condition, seed. (clause)"""
        grid = make_grid(str(tmp_path / "run"), **grid_kwargs)
        assert [key(job) for job in grid.jobs()] == expected

    @pytest.mark.parametrize(
        "state, seeds",
        [
            (None, [7, 8, 9, 10, 11]),
            ("remaining", [8, 10, 11]),
            ("unfinished", [8, 10]),
            (["done", "running"], [7, 9]),
            ("not started", [11]),
            (["crashed", "unfinished"], [8, 10]),
        ],
        ids=["all", "remaining", "unfinished", "list", "one-state", "overlapping-states"],
    )
    def test_jobs_filters_by_state(self, tmp_path, monkeypatch, state, seeds):
        """state keeps jobs in the named states; groups expand. (clause)"""
        grid, lock = _grid_with_statuses(tmp_path, monkeypatch)  # 7 done, 8 crashed, 9 running, 10 interrupted
        with held_lock(lock):
            jobs = grid.jobs(state=state)
        assert [job.seed for job in jobs] == seeds

    @pytest.mark.parametrize(
        "filters, expected",
        [
            ({"dataset": "ds2", "seed": [8], "noise": [0]}, [("scripted", "ds2", 8, 0.0, "gaussian"), ("stepped", "ds2", 8, 0.0, "gaussian")]),
            ({"approach": "stepped", "dataset": "ds1", "noise": 0}, [("stepped", "ds1", 7, 0.0, "gaussian"), ("stepped", "ds1", 8, 0.0, "gaussian")]),
            (
                {"approach": "scripted", "dataset": "ds1", "seed": 7, "noise_kind": "laplace"},
                [("scripted", "ds1", 7, 0.0, "gaussian"), ("scripted", "ds1", 7, 0.1, "laplace")],
            ),
            (
                {"approach": "scripted", "dataset": "ds1", "seed": 7, "noise": 0.1},
                [("scripted", "ds1", 7, 0.1, "gaussian"), ("scripted", "ds1", 7, 0.1, "laplace")],
            ),
            ({"approach": "scripted", "dataset": "ds1", "seed": 7, "noise": 0.1, "noise_kind": "laplace"}, [("scripted", "ds1", 7, 0.1, "laplace")]),
            ({"approach": "scripted", "dataset": "ds1", "seed": np.int64(8), "noise": np.float64(0)}, [("scripted", "ds1", 8, 0.0, "gaussian")]),
        ],
        ids=["dataset-and-seed", "approach-and-no-noise", "kind-keeps-clean", "level-every-kind", "level-and-kind", "numpy-scalars"],
    )  # fmt: skip
    def test_jobs_filters_by_axis(self, tmp_path, filters, expected):
        """Axis filters take a value or list; noise_kind keeps clean jobs. (clause)"""
        grid = make_grid(
            str(tmp_path / "run"),
            datasets=[make_dataset("ds1"), make_dataset("ds2")],
            approaches=[ScriptedApproach(), SteppedApproach()],
            noise_levels=[0, 0.1],
            noise_kinds=["gaussian", "laplace"],
        )
        jobs = grid.jobs(**filters)
        assert [
            (j.approach_name, j.dataset_name, j.seed, j.info.noise_level, j.info.noise_kind) for j in jobs
        ] == expected

    def test_jobs_uses_the_grids_values_once(self, tmp_path):
        """Equal values of other types and repeats select a job once, with the grid's seed. (regression)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        jobs = grid.jobs(seed=[7.0, np.int64(7), 7], noise=[np.float64(0), 0])
        assert [(type(job.seed), os.path.basename(job.result_path)) for job in jobs] == [(int, "exp_7.json")]

    @pytest.mark.parametrize(
        "filters, match",
        [
            ({"state": "finished"}, "Unknown job state 'finished'"),
            ({"dataset": ["ds1", "ds9"]}, r"dataset \['ds9'\] not in the grid"),
            ({"approach": "x"}, "approach"),
            ({"seed": 0}, "seed"),
            ({"noise": 0.5}, "noise"),
            ({"noise_kind": "uniform"}, "noise_kind"),
        ],
        ids=["state", "dataset", "approach", "seed", "noise", "noise-kind"],
    )
    def test_jobs_rejects_unknown_filter_values(self, tmp_path, filters, match):
        """A value not in the grid raises ValueError. (clause)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()], noise_levels=[0, 0.1])
        with pytest.raises(ValueError, match=match):
            grid.jobs(**filters)


class TestGridCommands:
    @pytest.mark.parametrize(
        "done, select, rerun, seeds",
        [
            ((7,), lambda grid: None, False, ["8"]),
            ((7,), lambda grid: grid.jobs(), False, ["7", "8"]),
            ((7,), lambda grid: grid.jobs(), True, ["7 --rerun", "8"]),
            ((7, 8), lambda grid: None, False, []),
            ((), lambda grid: [], False, []),
        ],
        ids=["remaining-by-default", "given-jobs", "rerun-marks-done", "no-job", "empty-jobs"],
    )
    def test_save_commands_writes_one_line_per_job(self, tmp_path, done, select, rerun, seeds):
        """One run_job line per given job (default: remaining); rerun: --rerun on done ones. (clause)"""
        run = tmp_path / "run"
        grid = make_grid(str(run), approaches=[ScriptedApproach()])
        for seed in done:
            grid.build_job("ds1", "scripted", seed).run()
        commands = tmp_path / "cmds.txt"
        returned = grid.save_commands(
            str(commands), jobs=select(grid), rerun=rerun, python_executable="py", materialize_data=False
        )
        prefix = (
            f"py -m SRToolkit.experiments run_job --grid {run / 'grid.json'} --dataset ds1 --approach scripted --seed "
        )
        lines = [line for line in commands.read_text().splitlines() if line and not line.startswith("#")]
        assert (returned, lines) == (None, [prefix + s for s in seeds])
        assert _triples(ExperimentGrid.from_dict(str(run / "grid.json"))) == _triples(grid)

    def test_save_commands_takes_a_generator(self, tmp_path):
        """jobs may be any iterable, e.g. a generator. (regression)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        grid.save_commands(str(tmp_path / "c.txt"), jobs=(job for job in grid.jobs()), materialize_data=False)
        assert command_seeds(tmp_path / "c.txt") == ["7", "8"]

    def test_save_commands_writes_prepare_file(self, tmp_path):
        """Only missing "once" states go to prepare_<name> as adapt lines. (clause)"""
        run = tmp_path / "run"
        (tmp_path / "s1.json").write_text("OLD")
        grid = make_grid(
            str(run), datasets=[make_dataset("ds1"), make_dataset("ds2")],
            approaches=[ScriptedApproach(), _GridRecorder("once")],
            adapted_states=[AdaptedState(str(tmp_path / f"s{i}.json"), dataset=f"ds{i}") for i in (1, 2)],
        )  # fmt: skip
        prepare = grid.save_commands(str(tmp_path / "new" / "cmds.txt"), materialize_data=False)
        lines = [line for line in open(prepare).read().splitlines() if line and not line.startswith("#")]
        assert (prepare, lines) == (
            str(tmp_path / "new" / "prepare_cmds.txt"),
            [
                f"python -m SRToolkit.experiments adapt --grid {run / 'grid.json'} --dataset ds2 --approach recorder --seed 7"
            ],
        )

    @pytest.mark.parametrize(
        "select, rerun, expected",
        [
            (lambda grid: None, False, [("ds1", "8"), ("ds2", "7"), ("ds2", "8")]),
            (lambda grid: grid.jobs(dataset="ds2", seed=8), False, [("ds2", "8")]),
            (lambda grid: grid.jobs(approach="scripted"), False, []),
            (lambda grid: grid.jobs(dataset="ds1"), False, [("ds1", "8")]),
            (lambda grid: grid.jobs(dataset="ds1"), True, [("ds1", "7"), ("ds1", "8")]),
        ],
        ids=["default", "one-job", "other-approach", "done-job", "rerun-done-job"],
    )
    def test_prepare_file_has_only_states_the_jobs_need(self, tmp_path, select, rerun, expected):
        """One line per missing state that a job which will run needs. (clause)"""
        states = [
            AdaptedState(str(tmp_path / f"{name}_{seed}.state"), dataset=name, seed=seed)
            for name in ("ds1", "ds2")
            for seed in (7, 8)
        ]
        grid = make_grid(
            str(tmp_path / "run"), datasets=[make_dataset("ds1"), make_dataset("ds2")],
            approaches=[ScriptedApproach(), _GridRecorder("once")], adapted_states=states,
        )  # fmt: skip
        grid.build_job("ds1", "recorder", 7).run()
        (tmp_path / "ds1_7.state").unlink()  # done, but its state is gone
        prepare = grid.save_commands(str(tmp_path / "c.txt"), jobs=select(grid), rerun=rerun, materialize_data=False)
        text = open(prepare).read() if prepare else ""
        lines = [line.split() for line in text.splitlines() if not line.startswith("#")]
        assert [(line[line.index("--dataset") + 1], line[line.index("--seed") + 1]) for line in lines] == expected

    def test_prepare_line_names_first_run_of_shared_state(self, tmp_path):
        """It names the state's first run, even if only another is written. (clause)"""
        grid = _shared_state_grid(tmp_path)
        jobs = grid.jobs(dataset="o1", seed=7)
        prepare = grid.save_commands(str(tmp_path / "c.txt"), jobs=jobs, materialize_data=False)
        [line] = [line for line in open(prepare).read().splitlines() if not line.startswith("#")]
        assert line.endswith("--dataset o2 --approach recorder --seed 8")

    @pytest.mark.parametrize(
        "scope, state_exists, listed",
        [("once", True, True), ("experiment", False, True), ("once", False, False)],
        ids=["state-exists", "no-once-approach", "no-state-path"],
    )
    def test_save_commands_without_pending_adaptation_has_no_prepare(self, tmp_path, scope, state_exists, listed):
        """No state to create: no prepare file, returns None. (clause)"""
        state = tmp_path / "s.json"
        if state_exists:
            state.write_text("OLD")
        grid = _recorder_grid(tmp_path, {"ds1": str(state)} if listed else None, scope=scope)
        assert grid.save_commands(str(tmp_path / "cmds.txt"), materialize_data=False) is None
        assert not (tmp_path / "prepare_cmds.txt").exists()

    @pytest.mark.parametrize(
        "setup, kwargs, expected",
        [
            (
                _grid_with_statuses,
                {},
                [
                    "5 jobs: 1 dataset × 1 approach × 5 seeds",
                    "done 1 (20%) · running 1 · interrupted 1 · crashed 1 · not started 1",
                    "",
                    "Dataset   scripted",
                    "------------------",
                    "ds1      1/5 ▸1 ✗2",
                    "",
                    "crashed      ds1  scripted  seed 8   3 evaluations · best <best> · Ns",
                    "running      ds1  scripted  seed 9",
                    "interrupted  ds1  scripted  seed 10  3 evaluations · best <best> · Ns",
                ],
            ),
            (
                _grid_with_statuses,
                {"state": None},
                [
                    "5 jobs: 1 dataset × 1 approach × 5 seeds",
                    "done 1 (20%) · running 1 · interrupted 1 · crashed 1 · not started 1",
                    "",
                    "Dataset   scripted",
                    "------------------",
                    "ds1      1/5 ▸1 ✗2",
                    "",
                    "done         ds1  scripted  seed 7",
                    "crashed      ds1  scripted  seed 8   3 evaluations · best <best> · Ns",
                    "running      ds1  scripted  seed 9",
                    "interrupted  ds1  scripted  seed 10  3 evaluations · best <best> · Ns",
                    "not started  ds1  scripted  seed 11",
                ],
            ),
            (
                _grid_with_statuses,
                {"state": []},
                [
                    "5 jobs: 1 dataset × 1 approach × 5 seeds",
                    "done 1 (20%) · running 1 · interrupted 1 · crashed 1 · not started 1",
                    "",
                    "Dataset   scripted",
                    "------------------",
                    "ds1      1/5 ▸1 ✗2",
                ],
            ),
            (
                _running_with_checkpoint,
                {},
                [
                    "5 jobs: 1 dataset × 1 approach × 5 seeds",
                    "done 1 (20%) · running 1 · crashed 1 · not started 2",
                    "",
                    "Dataset   scripted",
                    "------------------",
                    "ds1      1/5 ▸1 ✗1",
                    "",
                    "crashed  ds1  scripted  seed 8   3/1,000 evaluations · best <best> · Ns",
                    "running  ds1  scripted  seed 10  3/1,000 evaluations · best <best> · Ns",
                ],
            ),
            (
                _grid_with_statuses,
                {"state": "not started", "seed": [10, 11], "by": "dataset"},
                [
                    "2 jobs: 1 dataset × 1 approach × 2 seeds",
                    "done 0 (0%) · interrupted 1 · not started 1",
                    "",
                    "Approach     ds1",
                    "----------------",
                    "scripted  0/2 ✗1",
                    "",
                    "not started  ds1  scripted  seed 11",
                ],
            ),
            (
                _done_grid,
                {},
                [
                    "2 jobs: 1 dataset × 2 approaches × 1 seed",
                    "done 2 (100%)",
                    "",
                    "Dataset  scripted  stepped",
                    "--------------------------",
                    "ds1           1/1      1/1",
                ],
            ),
        ],
        ids=["mixed", "filtered-by-dataset", "all-done", "state-none-lists-all", "state-empty-lists-none",
             "running-with-checkpoint"],
    )  # fmt: skip
    def test_progress_prints_summary_table_and_jobs(self, tmp_path, monkeypatch, capsys, setup, kwargs, expected):
        """Summary, aligned table with markers, then listed jobs with checkpoint details. (clause)"""
        grid, lock = setup(tmp_path, monkeypatch)
        with held_lock(lock) if lock else contextlib.nullcontext():
            capsys.readouterr()
            grid.progress(**kwargs)
        best = _best_after_three_calls(make_dataset())
        out = re.sub(r"\d+s$", "Ns", capsys.readouterr().out, flags=re.M).splitlines()
        assert out == [line.replace("<best>", best) for line in expected]

    @pytest.mark.parametrize(
        "budget, details",
        [
            (Budget(scored=100, proposed=1000), "3/1,000 evaluations · 2/100 scored · best <best> · Ns"),
            (Budget(scored=100, proposed=10), "3/10 evaluations · best <best> · Ns"),
            (Budget(time=36000, scored=10**9), "3 evaluations · best <best> · Ns/10h00m"),
        ],
        ids=["scored", "calls", "time"],
    )
    def test_progress_shows_the_closest_limit(self, tmp_path, monkeypatch, capsys, budget, details):
        """Besides the calls a job shows the limit it is closest to reaching. (clause)"""
        grid, lock = _running_with_budget(tmp_path, monkeypatch, budget)
        store = ModelStore(str(lock).replace(".lock", ".sqlite"), "resume")
        assert store.counts["scored"] == 2
        store.set_header("wall_time", 9.0)
        store.close()
        with held_lock(lock):
            capsys.readouterr()
            grid.progress(state="running")
        line = re.sub(r"\b\d+s\b", "Ns", capsys.readouterr().out.splitlines()[-1])
        assert line.endswith(details.replace("<best>", _best_after_three_calls(make_dataset())))

    @pytest.mark.parametrize(
        "kwargs, match",
        [({"by": "seed"}, "by"), ({"state": "finished"}, "finished"), ({"dataset": "zz"}, "dataset")],
        ids=["unknown-by", "unknown-state", "dataset-not-in-grid"],
    )
    def test_progress_rejects_invalid_arguments(self, tmp_path, kwargs, match):
        """An unknown by or state, or a value not in the grid, raises. (clause)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        with pytest.raises(ValueError, match=match):
            grid.progress(**kwargs)

    @pytest.mark.parametrize(
        "filters",
        [
            {"approach": []},
            {"dataset": []},
            {"seed": []},
            {"noise_kind": []},
        ],
        ids=["approach", "dataset", "seed", "noise-kind"],
    )
    def test_empty_filter_selects_no_job(self, tmp_path, capsys, filters):
        """An empty list selects nothing; progress says so. (implied)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        grid.progress(**filters)
        assert (grid.jobs(**filters), capsys.readouterr().out) == ([], "No jobs selected.\n")

    def test_progress_counts_seeds_and_filters_noise_kind(self, tmp_path, capsys):
        """A cell counts all its finished seeds, and noise_kind leaves out the other kinds. (clause)"""
        grid = make_grid(
            str(tmp_path / "run"), approaches=[ScriptedApproach()], noise_levels=[0.0, 0.1],
            noise_kinds=["gaussian", "uniform"],
        )  # fmt: skip
        for job in grid.jobs()[:2]:  # both seeds without noise
            job.run()
        capsys.readouterr()
        grid.progress(noise_kind="uniform")
        rows = [line.split() for line in capsys.readouterr().out.splitlines() if line.startswith(("ds1", "Total"))]
        assert rows == [["ds1", "none", "2/2"], ["ds1", "uniform", "0.1", "0/2"], ["Total", "2/4"]]

    def test_progress_listed_job_without_checkpoint(self, tmp_path, monkeypatch, capsys):
        """A listed job whose checkpoint is gone (e.g. it just finished) gets no details. (regression)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()], num_experiments=1)
        monkeypatch.setattr(ExperimentJob, "status", property(lambda job: "running"))
        grid.progress()
        assert capsys.readouterr().out.splitlines()[-1] == "running  ds1  scripted  seed 7"

    def test_progress_unreadable_checkpoint_shows_no_details(self, tmp_path, monkeypatch, capsys):
        """A listed job with an unreadable checkpoint gets no details. (detail)"""
        grid, lock = _unreadable_checkpoint(tmp_path, monkeypatch)
        with held_lock(lock):
            capsys.readouterr()
            grid.progress(state="crashed")
        assert capsys.readouterr().out.splitlines()[-2:] == ["", "crashed  ds1  scripted  seed 8"]

    @pytest.mark.parametrize(
        "seconds, shown",
        [(59, "59s"), (60, "1m00s"), (3599, "59m59s"), (3600, "1h00m")],
        ids=["seconds", "one-minute", "under-an-hour", "one-hour"],
    )
    def test_progress_wall_time_formats(self, tmp_path, capsys, seconds, shown):
        """Wall time shows as Ns under a minute, MmSSs, then HhMMm. (detail)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach(raise_seed=7)], num_experiments=1)
        with pytest.raises(RuntimeError, match="boom"):
            grid.build_job("ds1", "scripted", 7).run()
        store = ModelStore(str(tmp_path / "run" / "ds1" / "scripted" / "exp_7.sqlite"), "resume")
        store.set_header("wall_time", seconds)
        store.commit()
        store.close()
        capsys.readouterr()
        grid.progress(state="crashed")
        best = _best_after_three_calls(make_dataset())
        assert capsys.readouterr().out.splitlines()[-1] == (
            f"crashed  ds1  scripted  seed 7  3 evaluations · best {best} · {shown}"
        )

    @pytest.mark.parametrize(
        "names, shown",
        [
            (["a_0123abcd", "b_89ef4567"], ["a", "b"]),
            (["a_0123abcd", "a_89ef4567", "b_0123abcd"], ["a_0123abcd", "a_89ef4567", "b"]),
            (["a", "a_0123abcd"], ["a", "a_0123abcd"]),
            (["a_0123abc", "b_0123abcg", "c_0123abcd_x"], ["a_0123abc", "b_0123abcg", "c_0123abcd_x"]),
        ],
        ids=["hashes", "same-base", "base-in-grid", "no-hash"],
    )
    def test_progress_shortens_dataset_names(self, tmp_path, monkeypatch, capsys, names, shown):
        """The data hash is left out in table and list, unless names would collide, whatever the filter. (clause)"""
        monkeypatch.setenv("COLUMNS", "200")
        grid = make_grid(
            str(tmp_path / "run"), datasets=[make_dataset(name) for name in names], approaches=[ScriptedApproach()],
            num_experiments=1,
        )  # fmt: skip
        capsys.readouterr()
        grid.progress(state=None)
        lines = [line.split() for line in capsys.readouterr().out.splitlines()]
        assert [words[0] for words in lines if words[1:] == ["0/1"] and words[0] != "Total"] == shown
        assert [words[2] for words in lines if words[:2] == ["not", "started"]] == shown
        grid.progress(state=None, dataset=names[0])
        assert capsys.readouterr().out.splitlines()[-1].split()[2] == shown[0]

    def test_jobs_takes_short_dataset_names(self, tmp_path):
        """The dataset filter takes a name as progress shows it or whole, and an ambiguous one raises. (clause)"""
        names = ["a_0123abcd", "a_89ef4567", "b_0123abcd"]
        grid = make_grid(
            str(tmp_path / "run"), datasets=[make_dataset(name) for name in names], approaches=[ScriptedApproach()],
            num_experiments=1,
        )  # fmt: skip
        for chosen in ("b", "b_0123abcd", ["b", "b_0123abcd"]):
            assert [job.dataset_name for job in grid.jobs(dataset=chosen)] == ["b_0123abcd"]
        with pytest.raises(ValueError, match="dataset"):
            grid.jobs(dataset="a")

    @pytest.mark.parametrize(
        "by, columns, long",
        [(None, "200", True), ("approach", "17", True), ("approach", "18", False)],
        ids=["by-none", "too-wide", "fits"],
    )
    def test_progress_long_table(self, tmp_path, monkeypatch, capsys, by, columns, long):
        """by=None, or a table wider than the terminal: one row per combination. (clause)"""
        grid, lock = _grid_with_statuses(tmp_path, monkeypatch)  # the wide table is 18 characters wide
        monkeypatch.setenv("COLUMNS", columns)
        with held_lock(lock):
            capsys.readouterr()
            grid.progress(state=[], by=by)
        table = capsys.readouterr().out.splitlines()[3:]
        if long:
            assert table == ["Dataset  Approach   Progress", "-" * 28, "ds1      scripted  1/5 ▸1 ✗2"]
        else:
            assert table == ["Dataset   scripted", "-" * 18, "ds1      1/5 ▸1 ✗2"]

    @pytest.mark.parametrize("done", [(7, 9), ()], ids=["two-of-three-done", "none-done"])
    def test_load_results_merges_done_experiments(self, tmp_path, done):
        """load_results merges the done results; empty if none. (clause)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()], num_experiments=3)
        for seed in done:
            grid.build_job("ds1", "scripted", seed).run()
        expected = [result_dict(Results.load(grid.build_job("ds1", "scripted", s).result_path)[0]) for s in done]
        assert [result_dict(r) for r in grid.load_results("ds1", "scripted")] == expected

    def test_load_results_warns_on_different_test_data(self, tmp_path, monkeypatch):
        """Runs scored on different test splits load with a warning. (clause)"""
        approaches = [ScriptedApproach(), ScriptedApproach(name="other")]
        for seed, n_test in [(7, 8), (8, 9)]:  # the test split changes between the runs
            isolate_cache(monkeypatch, tmp_path / str(seed))
            dataset = Dataset.from_samplers(
                ground_truth=["X_0", "*", "X_0"], samplers=[UniformSampling(0.5, 5.0)], n_samples=16, n_test=n_test,
                seed=1, dataset_name="ds1", benchmark="unit_test", version="1.0.0",
                settings=Settings(refit={"enabled": False}),
            )  # fmt: skip
            grid = make_grid(str(tmp_path / "run"), datasets=[dataset], approaches=approaches)
            for approach in approaches:
                grid.build_job("ds1", approach.name, seed).run()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")  # shows a repeated warning of one line once
            results = [grid.load_results("ds1", approach.name) for approach in approaches]
        assert [len(r) for r in results] == [2, 2]
        messages = [str(w.message) for w in caught if w.category is UserWarning]
        assert len(messages) == 2  # one per approach
        for message, name in zip(messages, ["'scripted'", "'other'"]):
            assert name in message and "'test_rmse' of 'ds1'" in message

    def test_load_results_of_other_ranking_raises(self, tmp_path):
        """Results of the same dataset name scored by another ranking are refused; without a record, not. (regression)"""
        # Regression: a grid of a BED copy, which keeps the name, loaded the RMSE grid's results as its own.
        rmse = make_dataset()
        for job in ExperimentGrid(rmse, ScriptedApproach(), 1, str(tmp_path)).jobs():
            job.run()
        grid = ExperimentGrid(rmse.replace(ranking_function="bed"), ScriptedApproach(), 1, str(tmp_path))
        (job,) = grid.jobs()
        path = job.result_path
        for read in (lambda: grid.load_results("ds1", "scripted"), job.run):  # a done job is not skipped silently
            with pytest.raises(ValueError, match="'rmse'.*'bed'"):
                read()
        results = Results.load(path)
        assert results[0].ranking == "rmse"
        results[0].ranking = None  # as in results of 2.0
        results.save(path)
        assert len(grid.load_results("ds1", "scripted")) == 1
        job.run()
        job.run(rerun=True)
        assert Results.load(path)[0].ranking == "bed"

    def test_load_results_without_the_ranking_class(self, tmp_path):
        """Results of a custom ranking load where its class cannot be imported. (regression)"""
        # Regression: comparing the rankings' names imported the class.
        grid = ExperimentGrid(make_dataset(), ScriptedApproach(), 1, str(tmp_path))
        grid.jobs()[0].run()
        grid.datasets["ds1"]["ranking_function"] = "not_installed.Ranking"
        assert len(grid.load_results("ds1", "scripted")) == 1

    @pytest.mark.parametrize("dataset, approach", [("zz", "scripted"), ("ds1", "zz")], ids=["dataset", "approach"])
    def test_load_results_unknown_name_raises(self, tmp_path, dataset, approach):
        """An unknown dataset or approach name raises KeyError. (clause)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()])
        with pytest.raises(KeyError, match="zz"):
            grid.load_results(dataset, approach)

    def test_save_commands_skipping_done_jobs_never_reruns(self, tmp_path, monkeypatch):
        """A job finished while writing gets no --rerun line without rerun. (regression)"""
        grid = make_grid(str(tmp_path / "run"), num_experiments=1)
        reads = iter(["not started", "done"])  # finished between the two reads
        monkeypatch.setattr(ExperimentJob, "status", property(lambda job: next(reads, "done")))
        commands = tmp_path / "commands.sh"
        grid.save_commands(str(commands), materialize_data=False)
        assert command_seeds(commands) == ["7"]


class TestGridRecipe:
    def test_recipe_round_trip_rebuilds_same_jobs(self, tmp_path):
        """The JSON recipe has no local paths and rebuilds the same jobs. (clause)"""
        run, states = str(tmp_path / "run"), [AdaptedState(str(tmp_path / "s.json"), dataset="ds1", seed=[7, 8])]
        grid = make_grid(
            run, approaches=[ScriptedApproach(), _OnceProGED(name="OnceAp")], adapted_states=states,
            callbacks=EventLog(), top_k=1, keep_all_models=False, keep_checkpoint=True, snapshot_interval=0.5,
        )  # fmt: skip
        text = json.dumps(grid.to_dict())
        assert str(tmp_path) not in text
        rebuilt = ExperimentGrid.from_dict(json.loads(text), results_dir=run, adapted_states=states)
        assert [j.info for j in rebuilt.jobs(state="remaining")] == [j.info for j in grid.jobs(state="remaining")]
        _clear_log()
        rebuilt.build_job("ds1", "scripted", 7).run()
        assert len(EventLog.events) == len(SCRIPTED_CALLS)  # the callbacks travel with the recipe

    def test_save_writes_grid_json_for_from_dict(self, tmp_path):
        """save writes results_dir/grid.json, replacing it. (clause)"""
        run = tmp_path / "run"
        grid = make_grid(
            str(run),
            approaches=[_OnceProGED(name="OnceAp")],
            adapted_states=[AdaptedState(str(tmp_path / "s"), seed=np.arange(7, 9))],
        )
        grid.save()
        grid.add_approach(ScriptedApproach())
        grid.save()
        loaded = ExperimentGrid.from_dict(str(run / "grid.json"))
        assert [j.info for j in loaded.jobs(state="remaining")] == [j.info for j in grid.jobs(state="remaining")]

    def test_from_dict_reads_adapted_states_of_2_0(self, tmp_path):
        """The {approach: {dataset: path}} form loads only from grid.json. (regression)"""
        a, b = str(tmp_path / "a"), str(tmp_path / "b")
        datasets = [make_dataset(name) for name in ("ds1", "ds2", "ds3")]
        make_grid(str(tmp_path), datasets=datasets, approaches=[_OnceProGED(name="OnceAp")], num_experiments=1).save()
        config = json.loads((tmp_path / "grid.json").read_text())
        config["adapted_states"] = {"OnceAp": {"ds1": a, "ds2": b, "ds3": a}}
        (tmp_path / "grid.json").write_text(json.dumps(config))
        jobs = ExperimentGrid.from_dict(str(tmp_path / "grid.json")).jobs()
        assert [job.info.adapted_state_path for job in jobs] == [a, b, a]
        with pytest.raises(TypeError, match="AdaptedState"):
            ExperimentGrid.from_dict(str(tmp_path / "grid.json"), adapted_states=config["adapted_states"])

    def test_old_states_for_other_names_are_dropped(self, tmp_path):
        """A grid.json of 2.0 may name others in its states; they are dropped. (regression)"""
        path = str(tmp_path / "a")
        config = make_grid(str(tmp_path), approaches=[_OnceProGED(name="OnceAp")], num_experiments=1).to_dict()
        config |= {"format_version": 2, "adapted_states": {"OnceAp": {"ds1": path, "x": path}, "Other": {"ds1": path}}}
        (tmp_path / "grid.json").write_text(json.dumps(config))
        prepare = ExperimentGrid.from_dict(str(tmp_path / "grid.json")).save_commands(
            str(tmp_path / "c.txt"), materialize_data=False
        )
        assert "--dataset ds1 --approach OnceAp" in Path(prepare).read_text()

    def test_failed_save_keeps_the_old_grid_json(self, tmp_path):
        """A grid that cannot be saved leaves the earlier grid.json as it was. (regression)"""
        grid = make_grid(str(tmp_path))
        grid.save()
        before = (tmp_path / "grid.json").read_text()
        grid.top_k = object()
        with pytest.raises(TypeError):
            grid.save()
        assert (tmp_path / "grid.json").read_text() == before

    def test_grid_format_is_refused_by_2_0(self, tmp_path):
        """New recipes have format 3, since 2.0 cannot read their states. (regression)"""
        assert make_grid(str(tmp_path)).to_dict()["format_version"] == 3

    def test_from_dict_path_defaults_and_overrides(self, tmp_path, monkeypatch):
        """A grid.json gives results_dir and states unless they are given. (clause)"""
        monkeypatch.chdir(tmp_path)
        run = tmp_path / "run"
        grid = make_grid(
            str(run),
            approaches=[_OnceProGED(name="OnceAp")],
            adapted_states=[AdaptedState(str(tmp_path / "s"), seed=7)],
        )
        grid.save_commands(str(tmp_path / "cmds.txt"), materialize_data=False)
        default = ExperimentGrid.from_dict(str(run / "grid.json")).build_job("ds1", "OnceAp", 7)
        given = ExperimentGrid.from_dict(
            str(run / "grid.json"),
            results_dir="other",  # relative paths are made absolute
            adapted_states=AdaptedState("t"),
        ).build_job("ds1", "OnceAp", 7)
        assert (os.fspath(default.result_path), default.info.adapted_state_path) == (
            str(run / "ds1" / "OnceAp" / "exp_7.json"),
            str(tmp_path / "s"),
        )
        assert (os.fspath(given.result_path), given.info.adapted_state_path) == (
            str(tmp_path / "other" / "ds1" / "OnceAp" / "exp_7.json"),
            str(tmp_path / "t"),
        )

    @pytest.mark.parametrize(
        "config, with_dir, match",
        [
            pytest.param(lambda d: d, False, "results_dir", id="dict-without-results_dir"),
            pytest.param(lambda d: "run.zip", False, "share.load", id="zip-path"),
            pytest.param(lambda d: d | {"type": "Other"}, True, "ExperimentGrid", id="not-a-recipe"),
            pytest.param(lambda d: d | {"format_version": 999}, True, "format_version", id="bad-format_version"),
            pytest.param(lambda d: d | {"keep_all_models": False, "top_k": 0}, True, "top_k", id="compact-top_k-0"),
            pytest.param(lambda d: d | {"snapshot_interval": 0}, True, "snapshot_interval", id="snapshot-0"),
            pytest.param(
                lambda d: d | {"num_experiments": 0}, True, "num_experiments", id="num_experiments-0",
            ),
            pytest.param(  # regression: a bare KeyError('top_k')
                lambda d: {k: v for k, v in d.items() if k != "top_k"}, True, "'top_k'", id="missing-key",
            ),
        ],
    )  # fmt: skip
    def test_from_dict_invalid_raises(self, tmp_path, config, with_dir, match):
        """Invalid configs raise ValueError naming the problem. (clause)"""
        run = str(tmp_path / "run")
        d = make_grid(run, approaches=[ScriptedApproach()]).to_dict()
        with pytest.raises(ValueError, match=match):
            ExperimentGrid.from_dict(config(d), results_dir=run if with_dir else None)

    def test_from_dict_old_recipe_defaults(self, tmp_path):
        """A recipe without the newer flags loads their defaults. (detail)"""
        # Decided: missing keep_all_models / keep_checkpoint / snapshot_interval mean True / False / 300.0.
        run = str(tmp_path / "run")
        grid = make_grid(run, approaches=[ScriptedApproach()], top_k=1, keep_all_models=False,
                          keep_checkpoint=True, snapshot_interval=None)  # fmt: skip
        new_keys = ("keep_all_models", "keep_checkpoint", "snapshot_interval")
        old = {k: v for k, v in grid.to_dict().items() if k not in new_keys}
        info = ExperimentGrid.from_dict(old, results_dir=run).build_job("ds1", "scripted", 7).info
        assert (info.keep_all_models, info.keep_checkpoint, info.snapshot_interval) == (True, False, 300.0)

    @pytest.mark.parametrize(
        "change, match",
        [
            (
                lambda d, mp: d["approaches"][0].update(approach_class="nonexistent_module.NotAClass"),
                "nonexistent_module",
            ),
            (lambda d, mp: mp.setattr(SRToolkit, "__version__", "0.0.1"), SRToolkit.__version__),
            (lambda d, mp: d["approaches"][0].update(_bundle="missing-bundle"), "Could not bind"),
        ],
        ids=["unimportable-class", "newer-srtk_version", "unresolvable-bundle"],
    )
    def test_from_dict_warns_but_loads(self, tmp_path, monkeypatch, change, match):
        """An unimportable class, bundle or newer version warns; grid loads. (detail)"""
        # Decided: a recipe written by a newer SRToolkit loads with a warning.
        run = str(tmp_path / "run")
        d = make_grid(run, approaches=[ScriptedApproach()]).to_dict()
        change(d, monkeypatch)  # newer-srtk_version: the recipe's version is now above the installed one
        with pytest.warns(UserWarning, match=re.escape(match)):
            grid = ExperimentGrid.from_dict(d, results_dir=run)
        assert len(grid.jobs(state="remaining")) == 2

    def test_from_dict_builtin_alias_not_warned(self, tmp_path):
        """A dotless *_class alias is not reported as unimportable. (implied)"""
        run = str(tmp_path / "run")
        d = make_grid(run, approaches=[ScriptedApproach()]).to_dict()
        d["datasets"]["ds1"]["dataset_metadata"] = {"ranking_class": "rmse"}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            grid = ExperimentGrid.from_dict(d, results_dir=run)
        assert len(grid.jobs(state="remaining")) == 2

    def test_from_dict_converts_time_limit_callback(self, tmp_path):
        """A grid of 2.0 with a TimeLimitCallback loads without a warning. (regression)"""
        # The class is gone, so loading warned that the jobs would fail, though they ran.
        run = str(tmp_path / "run")
        d = make_grid(run, approaches=[ScriptedApproach()]).to_dict()
        d["callbacks"] = [{"callback_class": "SRToolkit.evaluation.callbacks.TimeLimitCallback", "time_limit": 60.0}]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            grid = ExperimentGrid.from_dict(d, results_dir=run)
        assert grid.to_dict()["callbacks"] == [EarlyStoppingCallback(budget=Budget(time=60)).to_dict()]

    def test_from_dict_warning_lists_each_missing_class_once(self, tmp_path):
        """One warning lists every unimportable class, each once. (detail)"""
        # Decided: duplicates are listed once; dotless built-in aliases are never listed.
        run = str(tmp_path / "run")
        d = make_grid(run, approaches=[ScriptedApproach(), ScriptedApproach(name="s2")]).to_dict()
        d["approaches"][0]["approach_class"] = "missing_mod.A"
        d["approaches"][1]["approach_class"] = "missing_mod.A"
        d["approaches"][1]["extra"] = {"ranking_class": "rmse", "sampler_class": "missing_mod.B"}
        with pytest.warns(UserWarning, match="could not be imported") as record:
            ExperimentGrid.from_dict(d, results_dir=run)
        message = str(record.pop(UserWarning).message)  # not a ResourceWarning of another test
        assert re.findall(r"^  - (\S+)$", message, re.MULTILINE) == ["missing_mod.A", "missing_mod.B"]


def _bed_dataset():
    """A dataset ranked by BED, which does not use ``y``."""
    return Dataset.from_samplers(
        ["X_0"], [(0, 1)], n_samples=4, seed=0, ranking_function="bed", dataset_name="b",
        benchmark="unit_test", version="1.0.0",
    )  # fmt: skip


def _noisy_dataset():
    """A dataset that already has noise (``dataset_metadata["noise"]``)."""
    return make_dataset().with_noise(0.01, seed=0)


def _folder(job, run):
    """The condition folder of ``job``'s result under the results directory ``run``."""
    return os.path.relpath(job.result_path, run).split(os.sep)[0]


def _noise_grid(run, **kwargs):
    return make_grid(str(run), **{"approaches": [ScriptedApproach()], "num_experiments": 1, **kwargs})


class TestGridNoise:
    def test_noise_conditions_jobs_and_paths(self, tmp_path):
        """Level 0 once, then every kind with every other level. (clause)"""
        run = tmp_path / "run"
        grid = _noise_grid(run, noise_levels=[0, 0.01, 0.1, 0.01], noise_kinds=["laplace", "gaussian", "laplace"])
        jobs = grid.jobs(state="remaining")
        assert sorted(_folder(job, run) for job in jobs) == [
            "ds1", "ds1_gaussian0.01", "ds1_gaussian0.1", "ds1_laplace0.01", "ds1_laplace0.1",
        ]  # fmt: skip
        assert {(job.info.noise_level, job.info.noise_kind) for job in jobs} == {
            (0.0, "gaussian"), (0.01, "laplace"), (0.1, "laplace"), (0.01, "gaussian"), (0.1, "gaussian"),
        }  # fmt: skip
        assert (grid.noise_levels, grid.noise_kinds) == ([0.0, 0.01, 0.1], ["laplace", "gaussian"])
        no_clean = _noise_grid(tmp_path / "run2", noise_levels=[0.1])  # noise_kinds=None: gaussian
        assert [_folder(job, tmp_path / "run2") for job in no_clean.jobs(state="remaining")] == ["ds1_gaussian0.1"]

    def test_noisy_job_data_and_results(self, tmp_path):
        """A job adds noise to y seeded by its seed; its result records it. (clause)"""
        grid = make_grid(str(tmp_path / "run"), approaches=[ScriptedApproach()], noise_levels=[0, 0.1])
        for seed in (7, 8):
            grid.build_job("ds1", "scripted", seed, 0.1).run()
        seven, eight = grid.load_results("ds1", "scripted", 0.1)
        clean = make_dataset()
        three_x = 3 * clean.X[:, 0]  # SCRIPTED_CALLS evaluates X_0 + X_0 + X_0, which has no constant
        errors = [
            {tuple(m.expr): m.error for m in r.top_models(-1)}[("X_0", "+", "X_0", "+", "X_0")] for r in (seven, eight)
        ]
        expected = [np.sqrt(np.mean((three_x - clean.with_noise(0.1, seed=s).y) ** 2)) for s in (7, 8)]
        np.testing.assert_allclose(errors, expected, rtol=1e-10)
        assert expected[0] != pytest.approx(expected[1])  # each seed sees another draw
        assert seven.dataset_name == "ds1"
        assert seven.metadata["dataset_metadata"]["noise"] == {
            "base": "ds1",
            "level": 0.1,
            "kind": "gaussian",
            "seed": 7,
        }
        assert len(grid.load_results("ds1", "scripted")) == 0  # the clean condition is separate

    def test_noise_round_trips_grid_json(self, tmp_path):
        """grid.json keeps the noise axes; a recipe without them has no noise. (clause)"""
        run = tmp_path / "run"
        grid = make_grid(str(run), approaches=[ScriptedApproach()], noise_levels=[0, 0.01], noise_kinds=["uniform"])
        grid.save()
        loaded = ExperimentGrid.from_dict(str(run / "grid.json"))
        assert (loaded.noise_levels, loaded.noise_kinds) == ([0.0, 0.01], ["uniform"])
        assert [job.result_path for job in loaded.jobs(state="remaining")] == [
            job.result_path for job in grid.jobs(state="remaining")
        ]
        old = {k: v for k, v in grid.to_dict().items() if not k.startswith("noise")}
        assert ExperimentGrid.from_dict(old, results_dir=str(run)).noise_levels == [0.0]

    def test_noise_commands_and_progress(self, tmp_path, capsys):
        """Commands carry --noise/--noise-kind; progress has a noise axis. (clause)"""
        run = tmp_path / "run"
        grid = make_grid(str(run), approaches=[ScriptedApproach(raise_seed=8)], noise_levels=[0, 0.01])
        commands = tmp_path / "cmds.txt"
        grid.save_commands(str(commands), materialize_data=False)
        lines = [line for line in commands.read_text().splitlines() if not line.startswith("#")]
        assert {line.split("--seed ")[1] for line in lines} == {
            "7", "8", "7 --noise 0.01 --noise-kind gaussian", "8 --noise 0.01 --noise-kind gaussian",
        }  # fmt: skip
        grid.build_job("ds1", "scripted", 7, 0.01).run()
        with pytest.raises(RuntimeError, match="boom"):
            grid.build_job("ds1", "scripted", 8, 0.01).run()
        capsys.readouterr()
        grid.progress()
        out = re.sub(r"\d+s$", "Ns", capsys.readouterr().out, flags=re.M).splitlines()
        best = _best_after_three_calls(make_dataset().with_noise(0.01, seed=8))
        assert out == [
            "4 jobs: 1 dataset × 2 noise conditions × 1 approach × 2 seeds",
            "done 1 (25%) · crashed 1 · not started 2",
            "",
            "Dataset  Noise          scripted",
            "--------------------------------",
            "ds1      none                0/2",
            "ds1      gaussian 0.01    1/2 ✗1",
            "--------------------------------",
            "Total                     1/4 ✗1",
            "",
            f"crashed  ds1  gaussian 0.01  scripted  seed 8  3 evaluations · best {best} · Ns",
        ]
        grid.progress(by="noise", state=[])
        assert capsys.readouterr().out.splitlines()[3:] == [
            "Dataset  Approach  none  gaussian 0.01",
            "--------------------------------------",
            "ds1      scripted   0/2         1/2 ✗1",
        ]
        grid.progress(noise=0.01, state=[])  # the grid decides the noise column, the selection the count
        assert capsys.readouterr().out.splitlines() == [
            "2 jobs: 1 dataset × 1 noise condition × 1 approach × 2 seeds",
            "done 1 (50%) · crashed 1",
            "",
            "Dataset  Noise          scripted",
            "--------------------------------",
            "ds1      gaussian 0.01    1/2 ✗1",
        ]

    def test_noise_conditions_share_adapted_state(self, tmp_path):
        """All conditions of a dataset share its adapted state. (clause)"""
        state = str(tmp_path / "s.json")
        grid = _noise_grid(
            tmp_path / "run", approaches=[OnceApproach()], adapted_states=AdaptedState(state),
            noise_levels=[0, 0.1],
        )  # fmt: skip
        assert [job.info.adapted_state_path for job in grid.jobs(state="remaining")] == [state, state]
        prepare = grid.save_commands(str(tmp_path / "cmds.txt"), materialize_data=False)
        lines = [line.split() for line in open(prepare).read().splitlines() if line and not line.startswith("#")]
        assert [line[3:] for line in lines] == [
            [
                "adapt",
                "--grid",
                str(tmp_path / "run" / "grid.json"),
                "--dataset",
                "ds1",
                "--approach",
                "once",
                "--seed",
                "7",
            ]
        ]

    def test_adding_noise_levels_keeps_finished_results(self, tmp_path):
        """A noise axis added to a clean grid keeps its done results. (clause)"""
        run = tmp_path / "run"
        _noise_grid(run).build_job("ds1", "scripted", 7).run()
        grid = _noise_grid(run, noise_levels=[0, 0.1])
        assert [_folder(job, run) for job in grid.jobs(state="remaining")] == ["ds1_gaussian0.1"]
        assert len(grid.load_results("ds1", "scripted")) == 1

    def test_level_zero_accepts_any_dataset(self, tmp_path):
        """Only a level above 0 checks that a dataset can get noise. (boundary)"""
        run = tmp_path / "run"
        noisy = _noisy_dataset()
        grid = _noise_grid(run, datasets=[_bed_dataset(), noisy], noise_levels=[0])
        assert sorted(_folder(job, run) for job in grid.jobs(state="remaining")) == sorted(["b", noisy.dataset_name])

    @pytest.mark.parametrize(
        "dataset, match", [(_bed_dataset, "does not use y"), (_noisy_dataset, "already")], ids=["bed", "noise-on-noise"]
    )
    def test_add_dataset_to_noisy_grid_checks_noise(self, tmp_path, dataset, match):
        """A dataset that cannot get noise raises; nothing is added. (clause)"""
        grid = _noise_grid(tmp_path / "run", noise_levels=[0, 0.1])
        before = _triples(grid)
        with pytest.raises(ValueError, match=match):
            grid.add_dataset(dataset())
        assert _triples(grid) == before

    @pytest.mark.parametrize("method", ["build_job", "load_results"], ids=["build_job", "load_results"])
    @pytest.mark.parametrize(
        "levels, level, kind",
        [([0, 0.01], 0.05, "gaussian"), ([0, 0.01], 0.01, "uniform"), ([0.01], 0, "gaussian")],
        ids=["level", "kind", "no-clean-level"],
    )
    def test_noise_outside_grid_raises(self, tmp_path, method, levels, level, kind):
        """A noise condition the grid does not have raises. (clause)"""
        grid = _noise_grid(tmp_path / "run", noise_levels=levels)
        calls = {
            "build_job": lambda: grid.build_job("ds1", "scripted", 7, level, kind),
            "load_results": lambda: grid.load_results("ds1", "scripted", level, kind),
        }
        with pytest.raises(ValueError, match="noise"):
            calls[method]()

    @pytest.mark.parametrize(
        "build, error, match",
        [
            (lambda run: _noise_grid(run, noise_levels=[]), ValueError, "empty"),
            (lambda run: _noise_grid(run, noise_levels=[-0.1]), ValueError, "level"),
            (lambda run: _noise_grid(run, noise_levels=[float("inf")]), ValueError, "level"),
            (lambda run: _noise_grid(run, noise_levels=["0.1"]), TypeError, "level"),
            (lambda run: _noise_grid(run, noise_levels=[True]), TypeError, "level"),  # bool: decided not a number
            (lambda run: _noise_grid(run, noise_levels=[0.1], noise_kinds=["cauchy"]), ValueError, "kind"),
            (lambda run: _noise_grid(run, noise_levels=[0], noise_kinds=["cauchy"]), ValueError, "kind"),
            (lambda run: _noise_grid(run, noise_levels=[0.1], noise_kinds=[]), ValueError, "kind"),
            (lambda run: _noise_grid(run, noise_levels=[0.1], datasets=[_bed_dataset()]), ValueError, "does not use y"),
            (lambda run: _noise_grid(run, noise_levels=[0.1], datasets=[_noisy_dataset()]), ValueError, "already"),
            (
                lambda run: ExperimentGrid.from_dict({**_noise_grid(run).to_dict(), "noise_levels": ["0.1"]}, str(run)),
                TypeError, "level",
            ),
            (
                lambda run: ExperimentGrid.from_dict({**_noise_grid(run).to_dict(), "noise_kinds": []}, str(run)),
                ValueError, "kind",
            ),
        ],
        ids=[
            "empty", "negative", "inf", "string-level", "bool", "kind", "unused-invalid-kind", "kinds-empty", "bed",
            "noise-on-noise", "recipe-string-level", "recipe-empty-kinds",
        ],
    )  # fmt: skip
    def test_noise_invalid_raises(self, tmp_path, build, error, match):
        """Bad noise axes, or a dataset that cannot take noise, raise. (clause)"""
        with pytest.raises(error, match=match):
            build(tmp_path / "run")

    @pytest.mark.parametrize(
        "level", [1, 1.0, np.float64(1.0), np.int64(1)], ids=["int", "float", "np.float64", "np.int64"]
    )
    def test_noise_level_type_does_not_change_folder(self, tmp_path, level):
        """A level equal to a grid level finds that level's folder. (regression)"""
        run = tmp_path / "run"
        grid = _noise_grid(run, noise_levels=[0, 1])
        job = grid.build_job("ds1", "scripted", 7, level)
        assert _folder(job, run) == "ds1_gaussian1.0"
        job.run()
        assert len(grid.load_results("ds1", "scripted", level)) == 1

    def test_level_zero_ignores_the_kind(self, tmp_path):
        """At level 0 any kind is accepted and the job is clean. (detail)"""
        run = tmp_path / "run"
        job = _noise_grid(run, noise_levels=[0, 0.1], noise_kinds=["laplace"]).build_job(
            "ds1", "scripted", 7, 0, "uniform"
        )
        assert (_folder(job, run), job.info.noise_level, job.info.noise_kind) == ("ds1", 0.0, "gaussian")
