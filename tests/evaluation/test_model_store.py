import gc
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import threading

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from strategies import STORE_POOL, result_answers, store_rows

from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.evaluation import model_store
from SRToolkit.evaluation.evaluator import Evaluator
from SRToolkit.evaluation.model_store import ModelStore, Snapshot
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.types import COUNTS, EvalResult, ModelResult, RunHistory, RunSummary


def _model(expr: str, error: float = 1.0, **kwargs) -> ModelResult:
    return ModelResult(expr=expr.split(), error=error, **kwargs)


def _filled(n: int, path=None) -> ModelStore:
    # A store with models "X_0" .. "X_{n-1}" with errors 0 .. n-1, each called once.
    store = ModelStore(path)
    for i in range(n):
        store.add([f"X_{i}"], "", _model(f"X_{i}", float(i)))
    return store


def _write_text(path):
    path.write_text("keep")


def _write_other_sqlite(path):
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE t (x)")


class _FailingCommits:
    # A connection whose commits fail while fail[0] is set (a full disk); everything else is delegated.
    def __init__(self, con, fail):
        object.__setattr__(self, "_con", con)
        object.__setattr__(self, "_fail", fail)

    def execute(self, sql, *args):
        if self._fail[0] and sql.strip().upper().startswith(("COMMIT", "END")):
            raise sqlite3.OperationalError("database or disk is full")
        return self._con.execute(sql, *args)

    def commit(self):
        if self._fail[0]:
            raise sqlite3.OperationalError("database or disk is full")
        return self._con.commit()

    def __getattr__(self, name):
        return getattr(self._con, name)

    def __setattr__(self, name, value):
        setattr(self._con, name, value)

    def __enter__(self):
        return self._con.__enter__()

    def __exit__(self, *exc):
        return self._con.__exit__(*exc)


class _InterruptAfterCommit:
    # A connection that raises KeyboardInterrupt right after its next COMMIT, as a signal there would.
    def __init__(self, con):
        object.__setattr__(self, "_con", con)
        object.__setattr__(self, "armed", False)

    def execute(self, sql, *args):
        result = self._con.execute(sql, *args)
        if self.armed and sql == "COMMIT":
            object.__setattr__(self, "armed", False)
            raise KeyboardInterrupt
        return result

    def __getattr__(self, name):
        return getattr(self._con, name)


def _fill(store, rows):
    # One row per (pool_index, error): a call, or a skip if error is None; a repeated expression is a
    # cache hit. Every 4th row starts a step of 3 rows, so some rows are outside a step.
    for k, (pool_index, error) in enumerate(rows):
        if k % 4 == 1:
            store.begin_step()
        tokens = STORE_POOL[pool_index]
        found = store.lookup(tokens, "")
        if error is None:
            store.add_skip("odd" if pool_index % 2 else "even", None if found is None else found[0])
        elif found is not None:
            store.add_call(found[0])
        else:
            ok = error < np.inf
            store.add(tokens, "", ModelResult(list(tokens), error, status="ok" if ok else "invalid", scored=ok))
        if k % 4 == 3:
            store.end_step(float(k))
    return store


def _m(tokens, error=1.0, scored=True, **kwargs) -> ModelResult:
    return ModelResult(expr=list(tokens), error=error, scored=scored, **kwargs)


_A, _B, _C = _m(["X_0"], 0.5), _m(["X_1"], 0.7), _m(["C", "*", "X_0"], 0.2)


def _abc(path=None) -> ModelStore:
    # Calls: A (i0) | B (i1) | hit i0 | C (i2); trace [0, 1, 0, 2].
    store = ModelStore(path)
    store.add(_A.expr, "", _A)
    store.add(_B.expr, "", _B)
    store.add_call(0)
    store.add(_C.expr, "", _C)
    return store


def _clock(monkeypatch, start=0.0) -> list[float]:
    # A fake monotonic clock: set now[0] to move time.
    now = [start]
    monkeypatch.setattr(model_store.time, "monotonic", lambda: now[0])
    return now


def _snapshot_file(path, with_snapshot=True) -> None:
    # A closed checkpoint: step 1 (A, skip x, B), [snapshot], step 2 (hit A, skip y, C); trace [0, 1, 0, 2].
    store = ModelStore(path)
    store.begin_step()
    store.add(_A.expr, "", _A)
    store.add_skip("x")
    store.add(_B.expr, "", _B)
    store.end_step(1.0)
    if with_snapshot:
        store.save_snapshot(b"s", b"r", [])
    store.begin_step()
    store.add_call(0)
    store.add_skip("y")
    store.add(_C.expr, "", _C)
    store.end_step(2.0)
    store.close()


def _version(version):
    def write(path):
        # The format version lives in the header (no public way to write another one).
        store = ModelStore(path)
        store.set_header("format_version", version)
        store.close()

    return write


class _FailFirstInsert:
    # A connection whose first INSERT fails (a full disk); records the directory at that moment.
    def __init__(self, con, seen, directory):
        self._con, self._seen, self._dir = con, seen, directory

    def execute(self, sql, *args):
        if sql.lstrip().upper().startswith("INSERT"):
            self._seen.extend(sorted(os.listdir(self._dir)))
            raise sqlite3.OperationalError("database or disk is full")
        return self._con.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._con, name)


class TestStoreOpen:
    # Reason: implied (the store does not tie the evaluator to the thread that created it, as the
    # old lists did not; e.g. an approach evaluating from a worker thread).
    @pytest.mark.parametrize("resume", [False, True], ids=["created", "resumed"])
    def test_evaluator_works_from_another_thread(self, tmp_path, resume):
        """An evaluator on a checkpoint works from another thread. (implied)"""
        path = tmp_path / "run.sqlite"
        if resume:
            Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]), checkpoint=path).close()
        se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]), checkpoint=path, resume=resume)
        worker = threading.Thread(target=se.evaluate_expr, args=(["X_0"],))
        worker.start()
        worker.join()
        assert (len(se.models), se.trace(), se.models[0].expr) == (1, [0], ["X_0"])

    def test_dropped_memory_store_closes_its_database(self):
        """A database in memory is closed with its store, not before its models are dropped. (regression)"""
        # Regression: every evaluator not closed by hand gave a ResourceWarning on Python 3.13 and newer.
        store = _filled(1)
        connection, models = store._con, store.models
        del store
        gc.collect()
        assert len(list(models)) == 1
        del models
        gc.collect()
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")

    def test_memory_store_is_readable_at_exit(self):
        """An atexit handler can still read a store in memory. (regression)"""
        # Regression: the finalizer that closes a dropped store also ran at exit, before older handlers.
        code = (
            "import atexit\n"
            "atexit.register(lambda: print(list(store.models)))\n"
            "from SRToolkit.evaluation.model_store import ModelStore\n"
            "store = ModelStore()\n"
        )
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert (run.stdout, run.stderr) == ("[]\n", "")

    def test_memory_store_touches_no_disk(self, tmp_path, monkeypatch):
        """In memory: no file appears; commit keeps the models. (clause)"""
        monkeypatch.chdir(tmp_path)
        store = ModelStore()
        store.add(_A.expr, "", _A)
        store.add(_B.expr, "", _B)
        store.commit()
        assert store.models == [_A, _B]
        assert store.add(_C.expr, "", _C) == 2
        store.close()
        assert os.listdir(tmp_path) == []

    @pytest.mark.parametrize(
        "make_file, use_path, mode, error, match",
        [
            (None, False, "resume", ValueError, "path"),
            (None, False, "read", ValueError, "path"),
            (_write_text, True, "resume", ValueError, "checkpoint"),
            (_write_other_sqlite, True, "read", ValueError, "checkpoint"),
            (_version(999), True, "resume", ValueError, "version 999"),
            (_version(3), True, "resume", ValueError, r"version 4 \(format version 3\)"),  # SRToolkit 2.0
            (_write_text, True, "create", FileExistsError, "run.sqlite"),
            (None, True, "resume", FileNotFoundError, "run.sqlite"),
            (None, True, "read", FileNotFoundError, "run.sqlite"),
            (None, "missing-dir", "create", sqlite3.OperationalError, None),
            (None, "", "create", ValueError, "path"),
            (_snapshot_file, True, "append", ValueError, "mode"),
        ],
        ids=[
            "memory-resume",
            "memory-read",
            "text-file",
            "other-sqlite",
            "other-version",
            "version-3",
            "create-existing",
            "resume-missing",
            "read-missing",
            "missing-dir",
            "empty-path",
            "unknown-mode",
        ],
    )
    def test_open_errors(self, tmp_path, make_file, use_path, mode, error, match):
        """Bad paths or modes raise and leave any file unchanged. (clause)"""
        path = tmp_path / "run.sqlite"
        if make_file is not None:
            make_file(path)
        before = path.read_bytes() if path.exists() else None
        arg = {True: path, False: None, "missing-dir": tmp_path / "missing" / "run.sqlite", "": ""}[use_path]
        with pytest.raises(error, match=match):
            ModelStore(arg, mode)
        assert (path.read_bytes() if path.exists() else None) == before

    def test_read_mode_sees_each_commit(self, tmp_path):
        """A reader sees each commit, never the uncommitted part. (clause)"""
        path = tmp_path / "run.sqlite"
        writer = ModelStore(path)
        writer.add(_A.expr, "", _A)
        writer.add(_B.expr, "", _B)
        writer.commit()
        writer.add(_C.expr, "", _C)
        reader = ModelStore(path, "read")
        assert (len(reader.models), len(reader.trace())) == (2, 2)
        writer.commit()
        assert (reader.models, reader.trace()) == ([_A, _B, _C], [0, 1, 2])
        reader.close()
        writer.close()

    def test_read_before_first_commit_is_empty(self, tmp_path):
        """A new checkpoint read before any commit is an empty store. (detail)"""
        # Decided: the format version is written before the first transaction, so this is no error.
        path = tmp_path / "run.sqlite"
        writer = ModelStore(path)
        writer.add(_A.expr, "", _A)
        reader = ModelStore(path, "read")
        assert (reader.models, reader.trace(), reader.snapshot) == ([], [], None)
        writer.commit()
        assert reader.models == [_A]
        reader.close()
        writer.close()

    @pytest.mark.parametrize(
        "write",
        [
            lambda s: s.add(["X_9"], "", _m(["X_9"])),
            lambda s: s.add_call(0),
            lambda s: s.add_skip("x"),
            lambda s: s.begin_step(),
            lambda s: s.end_step(1.0),
            lambda s: s.set_header("k", 1),
            lambda s: s.save_snapshot(b"s", b"r", []),
            lambda s: s.rewind(),
        ],
        ids=["add", "add_call", "add_skip", "begin_step", "end_step", "set_header", "save_snapshot", "rewind"],
    )
    def test_read_mode_write_methods_raise(self, tmp_path, write):
        """In read mode the writing methods raise OperationalError. (detail)"""
        path = tmp_path / "run.sqlite"
        _snapshot_file(path)
        reader = ModelStore(path, "read")
        with pytest.raises(sqlite3.OperationalError, match="read-only"):
            write(reader)
        reader.close()

    def test_read_mode_commit_and_close_change_nothing(self, tmp_path):
        """In read mode commit and close work and change nothing. (detail)"""
        path = tmp_path / "run.sqlite"
        _snapshot_file(path)
        before = path.read_bytes()
        reader = ModelStore(path, "read")
        reader.commit()
        reader.close()
        assert path.read_bytes() == before
        again = ModelStore(path, "read")
        assert (again.models, again.trace()) == ([_A, _B, _C], [0, 1, 0, 2])
        again.close()

    def test_read_mode_leaves_no_sidecar_files(self, tmp_path):
        """Reading a closed checkpoint leaves no -wal / -shm files. (regression)"""
        path = tmp_path / "run.sqlite"
        _snapshot_file(path)
        reader = ModelStore(path, "read")
        assert reader.models == [_A, _B, _C]
        reader.close()
        assert os.listdir(tmp_path) == ["run.sqlite"]

    def test_read_mode_reads_a_read_only_file(self, tmp_path):
        """A checkpoint without write access still opens in read mode. (detail)"""
        path = tmp_path / "run.sqlite"
        _snapshot_file(path)
        path.chmod(0o444)
        reader = ModelStore(path, "read")
        assert reader.models == [_A, _B, _C]
        reader.close()

    def test_failed_create_removes_file_and_sidecars(self, tmp_path, monkeypatch):
        """A failed create removes its file and -wal/-shm. (detail)"""
        seen = []
        connect = sqlite3.connect
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: _FailFirstInsert(connect(*a, **kw), seen, tmp_path))
        with pytest.raises(sqlite3.OperationalError):
            ModelStore(tmp_path / "run.sqlite")
        assert "run.sqlite" in seen  # the file had been begun
        assert os.listdir(tmp_path) == []


class TestStoreViews:
    def test_models_read_like_a_list(self):
        """models supports len, indexing, slicing to a list, iteration. (clause)"""
        view, expected = _abc().models, [_A, _B, _C]
        assert (len(view), view[0], view[-1], list(view)) == (3, _A, _C, expected)
        assert type(view[1:]) is list and view[1:] == expected[1:]
        assert view[np.int64(1)] == _B  # numpy integers, e.g. from np.argmin
        assert view[::-1] == expected[::-1]
        with pytest.raises(IndexError):
            view[3]

    def test_models_see_later_additions(self):
        """models is live: models added later appear. (clause)"""
        store = ModelStore()
        models = store.models
        store.add(_A.expr, "", _A)
        assert (len(models), models[0]) == (1, _A)

    @pytest.mark.parametrize(
        "other, expected",
        [
            ([_m(["X_0"], 0.5, parameters=np.array([1.0, 2.0])), _B], True),
            ((_m(["X_0"], 0.5, parameters=np.array([1.0, 2.0])), _B), True),
            ([_m(["X_0"], 0.6, parameters=np.array([1.0, 2.0])), _B], False),
            ([_m(["X_0"], 0.5, parameters=np.array([1.0, 2.0]))], False),
            (5, False),
            ("ab", False),
        ],
        ids=["list", "tuple", "other-error", "shorter", "int", "str"],
    )
    def test_models_equal_sequences(self, other, expected):
        """models equals a list or tuple of equal items in order. (clause)"""
        store = ModelStore()
        store.add(["X_0"], "", _m(["X_0"], 0.5, parameters=np.array([1.0, 2.0])))
        store.add(_B.expr, "", _B)
        assert (store.models == other) is expected

    def test_model_reads_back_as_saved(self):
        """A model reads back as its to_dict JSON; numpy scalars as Python. (clause)"""
        spec = Constant(label="C_0", prior=UniformSampling(0, 1), bounds=(0.0, 1.0))
        model = _m(
            ["X_0"],
            0.5,
            parameters=np.array([1.5]),
            status="undefined",
            status_detail="nan",
            ranking_data={"x": np.float64(1.5), "n": np.int64(2)},
            free_constants=(spec,),
        )
        store = ModelStore()
        store.add(model.expr, "", model)
        got = store.models[0]
        assert got == ModelResult.from_dict(json.loads(json.dumps(model.to_dict())))
        assert (type(got.ranking_data["x"]), type(got.ranking_data["n"])) == (float, int)

    def test_changing_a_read_model_saves_nothing(self):
        """Read models are new objects; changing one saves nothing. (clause)"""
        store = _abc()
        first = store.models[0]
        assert first is not store.models[0]
        first.error = 99.0
        first.expr.append("+")
        assert store.models[0] == _A


class TestStoreHistory:
    def test_rows_are_recorded_in_order(self):
        """add, add_call and add_skip add rows in order, with index and reason. (clause)"""
        store = ModelStore()
        store.add(_A.expr, "", _A)
        store.add_skip("rejected")
        store.add_skip("evaluated", 0)
        store.add_call(0)
        store.add_skip("rejected")
        history = store.history
        assert history.idx.tolist() == [0, -1, 0, 0, -1]
        assert history.skip.tolist() == [-1, 0, 1, -1, 0]
        assert history.reasons == ["rejected", "evaluated"]
        assert store.skips == history.skips == {"rejected": 2, "evaluated": 1}

    def test_steps_number_their_rows(self):
        """Rows get the step in progress, counted from 1; end_step saves the time, None if cut short. (clause)"""
        store = ModelStore()
        store.add_skip("x")
        store.begin_step()
        store.add_skip("x")
        store.add_skip("x")
        store.end_step(1.5)
        store.add_skip("x")
        store.begin_step()
        store.end_step(None)
        store.begin_step()
        store.add_skip("x")
        history = store.history
        assert history.step.tolist() == [-1, 1, 1, -1, 3]
        np.testing.assert_equal(history.step_times, [1.5, np.nan, np.nan])  # step 2 cut short, 3 not ended

    def test_nested_step_raises(self):
        """begin_step inside a step raises RuntimeError. (clause)"""
        store = ModelStore()
        store.begin_step()
        with pytest.raises(RuntimeError, match="nested"):
            store.begin_step()
        assert store.counts["steps"] == 1

    def test_end_step_without_step_raises(self):
        """end_step without a step in progress raises RuntimeError. (clause)"""
        with pytest.raises(RuntimeError, match="no step is in progress"):
            ModelStore().end_step(1.0)

    @given(store_rows())
    def test_store_traces_match_result(self, rows):
        """trace, counts and skips are those of the result built from the store. (implied)"""
        store = _fill(ModelStore(), rows)
        result = EvalResult(list(store.models), store.history, "")
        assert [store.trace(count) for count in COUNTS] == [result.trace(count) for count in COUNTS]
        assert (store.counts, store.skips) == (result.counts, result.skips)

    def test_counts_after_reopening(self, tmp_path):
        """counts and skips are right after reopening with resume and read. (implied)"""
        path = tmp_path / "run.sqlite"
        _snapshot_file(path)
        for mode in ("resume", "read"):
            store = ModelStore(path, mode)
            assert store.counts == {"generated": 6, "proposed": 4, "unique": 3, "scored": 3, "steps": 2}
            assert store.skips == {"x": 1, "y": 1}
            store.close()

    def test_unknown_count_raises(self):
        """trace raises ValueError for an unknown count. (clause)"""
        with pytest.raises(ValueError, match="count"):
            ModelStore().trace("steps")


class TestStoreLookupAdd:
    def test_add_and_add_call_fill_the_trace(self):
        """add returns the model index; add and add_call record calls. (clause)"""
        store = ModelStore()
        assert (store.add(_A.expr, "", _A), store.add(_B.expr, "", _B)) == (0, 1)
        store.add_call(0)
        assert store.add(_C.expr, "", _C) == 2
        assert (store.models, store.trace()) == ([_A, _B, _C], [0, 1, 0, 2])

    def test_lookup_finds_stored_models(self):
        """lookup gives (index, error, status), or None if not stored. (clause)"""
        store = ModelStore()
        store.add(_A.expr, "", _A)
        store.add(["X_0", "+"], "", _m(["X_0", "+"], np.inf, status="invalid"))
        assert store.lookup(["X_0"], "") == (0, 0.5, "ok")
        assert store.lookup(["X_0", "+"], "") == (1, np.inf, "invalid")
        assert store.lookup(["C"], "") is None

    def test_same_tokens_other_spec_key_is_another_model(self):
        """The same tokens under another spec_key are another model. (clause)"""
        store = ModelStore()
        assert store.add(_A.expr, "", _A) == 0
        assert store.lookup(_A.expr, "k") is None
        assert store.add(_A.expr, "k", _m(["X_0"], 0.1)) == 1
        assert (store.lookup(_A.expr, ""), store.lookup(_A.expr, "k")) == ((0, 0.5, "ok"), (1, 0.1, "ok"))

    def test_unsaveable_model_stores_nothing(self):
        """add raises TypeError for an unsaveable model; nothing stored. (clause)"""
        store = ModelStore()
        with pytest.raises(TypeError, match=r"ranking_data\['o'\]"):
            store.add(["X_0"], "", _m(["X_0"], ranking_data={"o": object()}))
        assert (store.models, store.trace(), store.lookup(["X_0"], "")) == ([], [], None)
        assert store.add(_A.expr, "", _A) == 0

    def test_add_existing_model_raises_integrity_error(self):
        """Re-adding a stored model raises IntegrityError, stores nothing. (detail)"""
        # Decided: misuse (the evaluator always calls lookup first), left out of the docstring.
        store = ModelStore()
        store.add(_A.expr, "", _A)
        with pytest.raises(sqlite3.IntegrityError):
            store.add(_A.expr, "", _m(["X_0"], 0.1))
        assert (store.models, store.trace()) == ([_A], [0])

    def test_lookup_of_nan_model_gives_nan(self):
        """lookup of a model with error NaN gives error NaN, not None. (detail)"""
        store = ModelStore()
        store.add(["X_0"], "", _m(["X_0"], np.nan))
        index, error, status = store.lookup(["X_0"], "")
        assert (index, status) == (0, "ok") and np.isnan(error)


def _add_new(store):
    store.add(["X_9"], "", _m(["X_9"]))


class TestStoreDue:
    @pytest.mark.parametrize("commit_first", [False, True], ids=["since-open", "since-commit"])
    def test_commit_due_after_1000_new_models(self, tmp_path, monkeypatch, commit_first):
        """commit_due is true once 1000 models were added since commit. (clause)"""
        _clock(monkeypatch)
        store = ModelStore(tmp_path / "run.sqlite")
        if commit_first:
            store.add(["C"], "", _m(["C"]))
            store.commit()
        for i in range(999):
            store.add([f"X_{i}"], "", _m([f"X_{i}"]))
        store.add_call(0)  # cache hits do not count toward the 1000
        assert not store.commit_due
        store.add(["X_999"], "", _m(["X_999"]))
        assert store.commit_due
        store.commit()
        assert not store.commit_due
        store.close()

    @pytest.mark.parametrize(
        "change, seconds, expected",
        [
            (_add_new, 31.0, True),
            (lambda s: s.add_call(0), 31.0, True),
            (lambda s: s.add_skip("x"), 31.0, True),
            (lambda s: None, 31.0, False),
            (_add_new, 29.0, False),
        ],
        ids=["new-model", "new-call", "new-skip", "nothing-new", "too-early"],
    )
    def test_commit_due_after_30_seconds_with_something_new(self, tmp_path, monkeypatch, change, seconds, expected):
        """commit_due is true 30 s after a commit with something new. (clause)"""
        now = _clock(monkeypatch, 1000.0)
        store = ModelStore(tmp_path / "run.sqlite")
        store.add(_A.expr, "", _A)
        store.commit()
        change(store)
        now[0] = 1000.0 + seconds
        assert store.commit_due is expected
        store.close()

    def test_header_and_snapshot_do_not_make_commit_due(self, tmp_path, monkeypatch):
        """Header values and snapshots do not make a commit due. (detail)"""
        # Decided: only new models, calls and skips count toward a commit.
        now = _clock(monkeypatch)
        store = ModelStore(tmp_path / "run.sqlite")
        now[0] = 31.0
        store.set_header("k", 1)
        assert not store.commit_due
        store.save_snapshot(b"s", b"r", [])
        now[0] = 62.0
        assert not store.commit_due
        store.close()

    @pytest.mark.parametrize(
        "change, seconds, expected",
        [
            (_add_new, 299.0, False),
            (lambda s: None, 301.0, False),
            (_add_new, 301.0, True),
            (_add_new, 300.0, True),
            (lambda s: s.add_skip("x"), 301.0, True),
            (lambda s: (_add_new(s), s.save_snapshot(b"s", b"r", [])), 301.0, False),
        ],
        ids=["too-early", "nothing-new", "due", "exactly-interval", "new-skip", "nothing-since-snapshot"],
    )
    def test_snapshot_due(self, tmp_path, monkeypatch, change, seconds, expected):
        """snapshot_due: at least interval s passed and something new. (clause)"""
        now = _clock(monkeypatch, 1000.0)
        store = ModelStore(tmp_path / "run.sqlite")
        change(store)
        now[0] = 1000.0 + seconds
        assert store.snapshot_due(300) is expected
        store.close()

    def test_snapshot_due_counts_from_last_snapshot(self, tmp_path, monkeypatch):
        """snapshot_due counts the interval from the last snapshot. (clause)"""
        now = _clock(monkeypatch, 1000.0)
        store = ModelStore(tmp_path / "run.sqlite")
        _add_new(store)
        now[0] = 1200.0
        store.save_snapshot(b"s", b"r", [])
        store.add_call(0)
        now[0] = 1301.0  # 301 s since opening, 101 s since the snapshot
        assert not store.snapshot_due(300)
        now[0] = 1500.0
        assert store.snapshot_due(300)
        store.close()


class TestStoreSnapshot:
    def test_save_snapshot_replaces_and_commits(self, tmp_path):
        """save_snapshot records the counts, replaces, commits with headers. (clause)"""
        path = tmp_path / "run.sqlite"
        store = ModelStore(path)
        assert store.snapshot is None
        store.add(_A.expr, "", _A)
        store.add(_B.expr, "", _B)
        store.add_call(0)
        store.begin_step()
        store.add_skip("x")
        store.end_step(1.0)
        store.save_snapshot(b"s1", b"r1", [{"a": 1}], {"k": 1})
        assert store.snapshot == Snapshot(b"s1", b"r1", [{"a": 1}], 3, 2, 4, 1)
        store.add(_C.expr, "", _C)
        store.save_snapshot(b"s2", b"r2", [])
        expected = Snapshot(b"s2", b"r2", [], 4, 3, 5, 1)
        reader = ModelStore(path, "read")
        assert (store.snapshot, reader.snapshot) == (expected, expected)
        assert (len(reader.models), len(reader.trace()), reader.get_header("k")) == (3, 4, 1)
        reader.close()
        store.close()

    @pytest.mark.parametrize(
        "callbacks, headers",
        [([{"s": object()}], {"k": 2, "j": 2}), ([], {"j": 2, "k": object()})],
        ids=["callbacks", "header"],
    )
    def test_save_snapshot_unsaveable_records_nothing(self, tmp_path, callbacks, headers):
        """Unsaveable callbacks or headers: TypeError, nothing recorded. (clause)"""
        path = tmp_path / "run.sqlite"
        store = ModelStore(path)
        store.add(_A.expr, "", _A)
        store.save_snapshot(b"a", b"r", [], {"k": 1})
        with pytest.raises(TypeError):
            store.save_snapshot(b"b", b"r", callbacks, headers)
        store.commit()
        reader = ModelStore(path, "read")
        expected = (Snapshot(b"a", b"r", [], 1, 1, 1, 0), 1, None)
        assert (store.snapshot, store.get_header("k"), store.get_header("j")) == expected
        assert (reader.snapshot, reader.get_header("k"), reader.get_header("j")) == expected
        reader.close()
        store.close()

    def test_save_snapshot_none_header_deletes_key(self, tmp_path):
        """A None header value in save_snapshot deletes its key. (clause)"""
        path = tmp_path / "run.sqlite"
        store = ModelStore(path)
        store.set_header("k", 1)
        store.commit()
        store.save_snapshot(b"s", b"r", [], {"k": None})
        reader = ModelStore(path, "read")
        assert (store.get_header("k", "missing"), reader.get_header("k", "missing")) == ("missing", "missing")


class TestStoreMinError:
    @pytest.mark.parametrize(
        "errors, expected",
        [([], np.inf), ([3.0, 1.0, 2.0], 1.0), ([np.inf, 2.0], 2.0)],
        ids=["empty", "three", "with-inf"],
    )
    def test_min_error(self, errors, expected):
        """min_error is the smallest stored error, inf if none. (clause)"""
        store = ModelStore()
        for i, error in enumerate(errors):
            store.add([f"X_{i}"], "", _m([f"X_{i}"], error, status="ok" if error < np.inf else "invalid"))
        assert store.min_error == expected


class TestStoreSummary:
    # Reason: clause (the summary equals what the full result derives, so a compact result answers
    # like the full one: ties, failed models, fewer finite models than top_k, empty run).
    @given(store_rows(), st.integers(1, 8))
    @example([], 3)
    def test_summary_result_answers_like_full_result(self, rows, top_k):
        """A compact result answers like the full result. (clause)"""
        store = _fill(ModelStore(), rows)
        summary = store.summary(top_k)
        full = EvalResult(list(store.models), store.history, "", top_k=top_k, success_threshold=0.3)
        compact = EvalResult([], RunHistory(), "", top_k=top_k, success_threshold=0.3, summary=summary)
        assert summary.top_models == full.top_models(top_k)
        assert compact.top_models(-1) == full.top_models(top_k)
        budgets = range(-1, len(rows) + 3)
        counted = (*COUNTS, "steps") if full.counts["steps"] else COUNTS
        np.testing.assert_equal(
            result_answers(compact, top_k, budgets, counted=counted),
            result_answers(full, top_k, budgets, counted=counted),
        )

    def test_summary_fields_hand_computed(self):
        """summary ranks top_k and fills every RunSummary field. (clause)"""
        # Calls: X_0 .4 (i0) | X_0+ inf invalid (i1) | step 1: skip, C*X_0 .1 (i2) | hit i0 | C .1 (i3) |
        # step 2: X_0*X_0 .05 (i4).
        m = [
            _m(["X_0"], 0.4),
            _m(["X_0", "+"], np.inf, status="invalid", scored=False),
            _m(["C", "*", "X_0"], 0.1),
            _m(["C"], 0.1),
            _m(["X_0", "*", "X_0"], 0.05),
        ]
        store = ModelStore()
        for model in m[:2]:
            store.add(model.expr, "", model)
        store.begin_step()
        store.add_skip("evaluated", 0)
        store.add(m[2].expr, "", m[2])
        store.end_step(1.0)
        store.add_call(0)
        store.add(m[3].expr, "", m[3])
        store.begin_step()
        store.add(m[4].expr, "", m[4])
        store.end_step(2.0)
        summary = store.summary(3)

        def at(*positions):  # generated, proposed, unique, scored, steps
            return dict(zip((*COUNTS, "steps"), positions))

        ok = {"ok": 4, "invalid": 0, "rejected": 0, "undefined": 0, "error": 0}
        assert summary == RunSummary(
            counts=at(7, 6, 5, 4, 2),
            skips={"evaluated": 1},
            # Strict improvements only: .4 at call 1, .1 at call 3 (C's .1 at call 5 ties), .05 at 6.
            incumbents=[(at(1, 1, 1, 1, 0), 0, m[0]), (at(4, 3, 3, 2, 1), 2, m[2]), (at(7, 6, 5, 4, 2), 4, m[4])],
            status_counts={"proposed": {**ok, "ok": 5, "invalid": 1}, "unique": {**ok, "invalid": 1}, "scored": ok},
            # By error; the 0.1 tie goes to the shorter C.
            top_models=[m[4], m[3], m[2]],
            # Length 1: C (.1) beats X_0; length 2: only inf; length 3: X_0*X_0 (.05 < .1).
            pareto_front=[m[3], m[4]],
        )

    @pytest.mark.parametrize("top_k", [0, -1], ids=["zero", "negative"])
    def test_summary_rejects_top_k_below_one(self, top_k):
        """summary raises ValueError naming top_k if top_k < 1. (clause)"""
        with pytest.raises(ValueError, match="top_k"):
            _abc().summary(top_k)


class TestStoreRewind:
    @pytest.mark.parametrize(
        "with_snapshot, models, trace, next_index, skips, steps",
        [(True, [_A, _B], [0, 1], 2, {"x": 1}, 1), (False, [], [], 0, {}, 0)],
        ids=["with-snapshot", "no-snapshot"],
    )
    def test_rewind_cuts_back_to_snapshot(self, tmp_path, with_snapshot, models, trace, next_index, skips, steps):
        """Resume shows the whole run; rewind cuts models and history back to the snapshot. (clause)"""
        path = tmp_path / "run.sqlite"
        _snapshot_file(path, with_snapshot)
        resumed = ModelStore(path, "resume")
        assert (resumed.models, resumed.trace()) == ([_A, _B, _C], [0, 1, 0, 2])
        resumed.rewind()
        assert (resumed.models, resumed.trace(), resumed.lookup(_C.expr, "")) == (models, trace, None)
        n = len(trace)
        counts = {"generated": n + len(skips), "proposed": n, "unique": n, "scored": n, "steps": steps}
        reader = ModelStore(path, "read")
        for store in (resumed, reader):
            assert (store.counts, store.skips, len(store.history.step_times)) == (counts, skips, steps)
        assert (reader.models, reader.trace()) == (models, trace)
        assert resumed.add(["X_9"], "", _m(["X_9"])) == next_index
        resumed.add_call(next_index)
        assert resumed.trace() == trace + [next_index, next_index]
        resumed.begin_step()
        resumed.add_skip("z")
        assert (resumed.history.step[-1], resumed.skips) == (steps + 1, {**skips, "z": 1})
        reader.close()
        resumed.close()

    def test_rewind_twice_changes_nothing(self, tmp_path):
        """A second rewind right after the first changes nothing. (detail)"""
        # Decided: the second call does nothing.
        path = tmp_path / "run.sqlite"
        _snapshot_file(path)
        resumed = ModelStore(path, "resume")
        resumed.rewind()
        resumed.rewind()
        assert (resumed.models, resumed.trace(), resumed.snapshot.num_calls) == ([_A, _B], [0, 1], 2)
        resumed.close()


class TestStoreConsistentRead:
    def test_consistent_read_sees_one_state(self, tmp_path):
        """In read mode all reads in the block see one state. (clause)"""
        path = tmp_path / "run.sqlite"
        writer = ModelStore(path)
        writer.add(_A.expr, "", _A)
        writer.add(_B.expr, "", _B)
        writer.commit()
        reader = ModelStore(path, "read")
        with reader.consistent_read():
            assert len(reader.models) == 2
            assert reader.summary(1).counts["unique"] == 2
            writer.add(_C.expr, "", _C)
            writer.add_call(0)
            writer.commit()
            assert (reader.models, reader.trace()) == ([_A, _B], [0, 1])
            assert reader.summary(1).counts["unique"] == 2
        assert (reader.models, reader.trace()) == ([_A, _B, _C], [0, 1, 2, 0])
        reader.close()
        writer.close()

    def test_consistent_read_in_write_mode_does_nothing(self, tmp_path):
        """Outside read mode consistent_read changes nothing. (clause)"""
        path = tmp_path / "run.sqlite"
        store = ModelStore(path)
        with store.consistent_read():
            store.add(_A.expr, "", _A)
            assert len(store.models) == 1
            store.commit()
            reader = ModelStore(path, "read")
            assert reader.models == [_A]
        reader.close()
        store.close()


class TestStoreHeader:
    def test_header_round_trips_through_commit(self, tmp_path):
        """get_header sees uncommitted values as json.loads; commit saves. (clause)"""
        path = tmp_path / "run.sqlite"
        store = ModelStore(path)
        reader = ModelStore(path, "read")
        store.set_header("a", (1, 2))
        store.set_header("b", {1: "x"})
        assert (store.get_header("a"), store.get_header("b"), store.get_header("c", 7)) == ([1, 2], {"1": "x"}, 7)
        assert reader.get_header("a", "d") == "d"
        store.commit()
        assert (reader.get_header("a"), reader.get_header("b"), reader.get_header("c")) == ([1, 2], {"1": "x"}, None)
        reader.close()
        store.close()

    def test_set_header_none_deletes_key(self, tmp_path):
        """set_header(key, None) deletes the key, saved at commit. (clause)"""
        path = tmp_path / "run.sqlite"
        store = ModelStore(path)
        store.set_header("k", 1)
        store.commit()
        store.set_header("k", None)
        reader = ModelStore(path, "read")
        assert (store.get_header("k", "missing"), reader.get_header("k", "missing")) == ("missing", 1)
        store.commit()
        assert reader.get_header("k", "missing") == "missing"
        reader.close()
        store.close()

    def test_set_header_rejects_unsaveable_value(self):
        """A non-JSON header value raises TypeError; the old value stays. (clause)"""
        store = ModelStore()
        store.set_header("k", 1)
        with pytest.raises(TypeError, match="JSON"):
            store.set_header("k", object())
        assert store.get_header("k") == 1


class TestStoreCommitClose:
    def test_close_after_interrupt_between_commit_and_begin(self, tmp_path, monkeypatch):
        """close works after an interrupt between COMMIT and BEGIN. (detail)"""
        connect = sqlite3.connect
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: _InterruptAfterCommit(connect(*a, **kw)))
        path = tmp_path / "run.sqlite"
        store = _filled(2, path)
        store._con.armed = True
        with pytest.raises(KeyboardInterrupt):
            store.commit()  # committed, but no new transaction was begun
        store.close()
        assert len(ModelStore(path, "read").models) == 2

    @pytest.mark.parametrize(
        "fail_with",
        [lambda s: s.commit(), lambda s: s.save_snapshot(b"s", b"r", []), lambda s: s.close()],
        ids=["commit", "save_snapshot", "close"],
    )
    def test_failed_commit_rolls_back_and_closes(self, tmp_path, monkeypatch, fail_with):
        """A failed commit rolls back, closes; later calls raise RuntimeError. (clause)"""
        fail = [False]
        connect = sqlite3.connect
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: _FailingCommits(connect(*a, **kw), fail))
        path = tmp_path / "run.sqlite"
        store = ModelStore(path)
        store.add(_A.expr, "", _A)
        store.commit()
        store.add(_B.expr, "", _B)
        fail[0] = True
        with pytest.raises(sqlite3.Error):
            fail_with(store)
        assert store.closed
        fail[0] = False
        with pytest.raises(RuntimeError, match="commit failed"):
            len(store.models)
        with pytest.raises(RuntimeError, match="commit failed"):
            store.commit()
        reader = ModelStore(path, "read")
        assert (reader.models, reader.trace(), reader.snapshot) == ([_A], [0], None)
        reader.close()
        resumed = ModelStore(path, "resume")  # the checkpoint stays resumable
        assert resumed.models == [_A]
        resumed.close()

    def test_close_completes_the_file(self, tmp_path):
        """After close the main file alone holds the whole run. (clause)"""
        path = tmp_path / "run.sqlite"
        store = _abc(path)
        store.set_header("k", 1)
        probe = sqlite3.connect(path)
        assert probe.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        probe.close()  # a lingering connection would keep the -wal file alive
        store.close()
        assert sorted(os.listdir(tmp_path)) == ["run.sqlite"]
        (tmp_path / "copy").mkdir()
        shutil.copy(path, tmp_path / "copy" / "run.sqlite")
        reader = ModelStore(tmp_path / "copy" / "run.sqlite", "read")
        assert (reader.models, reader.trace(), reader.get_header("k")) == ([_A, _B, _C], [0, 1, 0, 2], 1)
        reader.close()

    @pytest.mark.parametrize(
        "use",
        [
            lambda s, v: s.lookup(["X_0"], ""),
            lambda s, v: s.add(["X_9"], "", _m(["X_9"])),
            lambda s, v: s.add_call(0),
            lambda s, v: len(s.models),
            lambda s, v: s.trace(),
            lambda s, v: len(v),
            lambda s, v: s.get_header("k"),
            lambda s, v: s.summary(1),
            lambda s, v: s.min_error,
        ],
        ids=["lookup", "add", "add_call", "models-len", "trace-iter", "old-view", "get_header", "summary", "min_error"],
    )
    def test_closed_store_raises(self, use):
        """After close, methods and views raise ProgrammingError. (detail)"""
        # Decided: the docstring says only "can no longer be used"; the type is pinned here.
        store = _abc()
        view = store.models
        store.close()
        with pytest.raises(sqlite3.ProgrammingError):
            use(store, view)

    def test_close_twice_and_due_checks_after_close(self):
        """Closing again does nothing; the due checks still answer. (clause)"""
        store = _abc()
        assert not store.closed
        store.close()
        assert store.closed
        assert store.close() is None
        assert (store.commit_due, store.snapshot_due(1e9)) == (False, False)

    def test_resume_closed_without_changes_leaves_compacted_file_unchanged(self, tmp_path):
        """A refused resume leaves a compacted checkpoint as it was. (detail)"""
        # Decided: closing a resumed store with no changes writes nothing, so a compacted
        # checkpoint stays byte-identical and in journal mode "delete".
        path = tmp_path / "run.sqlite"
        _abc(path).close()
        model_store._compact_checkpoint(path)  # setup: as a finished run leaves it
        before = path.read_bytes()
        ModelStore(path, "resume").close()
        assert path.read_bytes() == before
        with sqlite3.connect(path) as con:
            assert con.execute("PRAGMA journal_mode").fetchone()[0] == "delete"

    def test_compacting_waits_for_a_reader(self, tmp_path):
        """A checkpoint that is being read is compacted once its reader closes it. (detail)"""
        path = tmp_path / "run.sqlite"
        _abc(path).close()
        reader = ModelStore(path, "read")
        closing = threading.Timer(0.3, reader.close)
        closing.start()
        model_store._compact_checkpoint(path)  # a warning would fail the test
        closing.join()
        assert os.listdir(tmp_path) == ["run.sqlite"]
        with sqlite3.connect(path) as con:
            assert con.execute("PRAGMA journal_mode").fetchone()[0] == "delete"

    def test_compacting_gives_up_with_a_warning(self, tmp_path, monkeypatch):
        """A checkpoint that stays open elsewhere is left complete, with a warning. (detail)"""
        monkeypatch.setattr(model_store, "_COMPACT_SECONDS", 0.2)
        path = tmp_path / "run.sqlite"
        _abc(path).close()
        reader = ModelStore(path, "read")
        with pytest.warns(UserWarning, match="not compacted"):
            model_store._compact_checkpoint(path)
        reader.close()
        store = ModelStore(path, "read")
        assert len(store.models) == 3
        store.close()


@pytest.mark.parametrize(
    "draw",
    [
        lambda: random.random(),
        lambda: float(np.random.random()),
        lambda: float(pytest.importorskip("torch").rand(1)),
    ],
    ids=["random", "numpy", "torch"],
)
def test_rng_round_trip(draw):
    """The capture/restore helpers replay the RNG streams. (detail)"""
    # Private helpers, tested directly: the torch state is not reachable without a torch approach.
    draw()
    saved = model_store._capture_rngs()
    first = draw()
    model_store._restore_rngs(saved)
    assert draw() == first
