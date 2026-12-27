"""Storage of an evaluator's models and history in SQLite.

[Evaluator][SRToolkit.evaluation.evaluator.Evaluator] keeps every evaluated model and the run's
[history][SRToolkit.utils.types.RunHistory] (calls, skips and steps) in a
[ModelStore][SRToolkit.evaluation.model_store.ModelStore]. It exposes the models as the read-only
view [ModelsView][SRToolkit.evaluation.model_store.ModelsView] (``se.models``).

Without a checkpoint the database is in memory, so nothing touches the disk and memory grows with
the number of models (about 1 KB each). With a checkpoint path it is a file, and memory stays constant
during the run: only the best error so far and a small page cache stay in RAM.
Collecting the results copies every model into RAM, unless only a summary is collected
([summary][SRToolkit.evaluation.model_store.ModelStore.summary], used by
``get_results(keep_all_models=False)``).

A model is saved as the JSON of [ModelResult.to_dict][SRToolkit.utils.types.ModelResult.to_dict].
Models come back as new objects (numpy scalars in ``ranking_data`` as Python scalars), so changing
one saves nothing.

Only the evaluator writes to the store. Do not change the database or the file yourself: a cache hit
returns the stored model and the history refers to models by position, so a changed or removed row
makes later results wrong.

## Checkpoint file

The file layout is internal; read a checkpoint with ``mode="read"`` or
[Results.from_checkpoint][SRToolkit.evaluation.results.Results.from_checkpoint]. Besides the
models and history it holds a header of JSON values the evaluator uses to check a resume (see
[Checkpoints][SRToolkit.evaluation.evaluator]) and at most one
[Snapshot][SRToolkit.evaluation.model_store.Snapshot]. Resuming unpickles the snapshot, so resume
only checkpoints you trust; reading one is safe.

The store never commits on its own: the evaluator commits when
[commit_due][SRToolkit.evaluation.model_store.ModelStore.commit_due] says so (about every 1000 new
models or 30 s), when evaluation stops, when results are collected, with each snapshot and on
[close][SRToolkit.evaluation.model_store.ModelStore.close]. A crash therefore loses at most about
1000 models or 30 s of work; after a failed commit (see [commit][SRToolkit.evaluation.model_store.ModelStore.commit])
the committed part stays and can be resumed. The file is in WAL mode, so another process can read
it during the run; keep the ``-wal`` and ``-shm`` files with it until the store is closed.

## Snapshots

[save_snapshot][SRToolkit.evaluation.model_store.ModelStore.save_snapshot] records the approach's
state between two steps and how far the run had come, replacing the previous snapshot. A resumed
store shows the whole saved run until
[rewind][SRToolkit.evaluation.model_store.ModelStore.rewind] deletes what came after the snapshot,
so the file never mixes two runs.
"""

import hashlib
import json
import math
import operator
import os
import pickle
import random
import sqlite3
import sys
import time
import warnings
import weakref
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from typing import Any, Literal, cast, overload

import numpy as np

from SRToolkit.utils.types import COUNTS, STATUSES, Count, ModelResult, RunHistory, RunSummary, Status

# Version of the file layout, written to the header table.
_FORMAT_VERSION = 4
# A checkpoint is committed after this many new models or seconds, whichever comes first.
_COMMIT_MODELS = 1000
_COMMIT_SECONDS = 30.0
# How long compacting a finished checkpoint waits for its readers.
_COMPACT_SECONDS = 10.0

_SCHEMA = """
CREATE TABLE header (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE models (idx INTEGER PRIMARY KEY, key BLOB UNIQUE NOT NULL, error REAL, status TEXT, length INTEGER,
                     scored INTEGER, record TEXT);
CREATE TABLE history (k INTEGER PRIMARY KEY, step INTEGER, idx INTEGER, skip INTEGER);
CREATE TABLE skip_reasons (code INTEGER PRIMARY KEY, reason TEXT UNIQUE NOT NULL);
CREATE TABLE steps (step INTEGER PRIMARY KEY, time REAL);
CREATE TABLE snapshot (id INTEGER PRIMARY KEY CHECK (id = 0), num_calls INTEGER, num_models INTEGER,
                       num_rows INTEGER, num_steps INTEGER, state BLOB, rngs BLOB, callbacks TEXT);
"""


@dataclass(frozen=True)
class Snapshot:
    """The point of a run that a resumed run continues from.

    Attributes:
        state: The approach's search state, as returned by its
            [dump_search_state][SRToolkit.approaches.approach.Approach.dump_search_state].
        rngs: The global random states (Python, NumPy and, if imported, PyTorch), as pickled bytes.
        callbacks: The callbacks' states (see
            [CallbackDispatcher.get_state][SRToolkit.evaluation.callbacks.CallbackDispatcher.get_state]),
            as ``json.loads`` gives them back (tuples as lists, dict keys as strings).
        num_calls: The number of calls (``"proposed"``) at the snapshot.
        num_models: The number of models (``"unique"``).
        num_rows: The number of calls and skips (``"generated"``).
        num_steps: The number of steps.
    """

    state: bytes
    rngs: bytes
    callbacks: list[dict]
    num_calls: int
    num_models: int
    num_rows: int
    num_steps: int


def _run_finished(path: str | os.PathLike) -> bool:
    # Whether a checkpoint holds a finished run: one stopped for any reason but an interrupt.
    store = ModelStore(path, "read")
    try:
        return store.get_header("stop_reason") not in (None, "interrupted")
    finally:
        store.close()


# The fingerprint parts a run extension may change (see Dataset.extend_run).
_LIMIT_KEYS = frozenset({"budget", "success_threshold"})


def _fingerprint_changes(
    saved: dict[str, str], current: dict[str, str], ignore: frozenset[str] = frozenset()
) -> list[str]:
    # The sorted names of the fingerprint parts that differ between two runs, leaving out ignore.
    return sorted(k for k in saved.keys() | current.keys() if k not in ignore and saved.get(k) != current.get(k))


def _checkpoint_reference(store: "ModelStore", path: str | os.PathLike) -> dict[str, Any]:
    # The reference to the checkpoint at path that EvalResult.checkpoint holds.
    return {"path": os.path.abspath(path), "fingerprint": store.get_header("fingerprint", {})}


def _remove_checkpoint(path: str | os.PathLike) -> None:
    # Delete a checkpoint file with its -wal and -shm files, those that exist.
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(os.fspath(path) + suffix):
            os.remove(os.fspath(path) + suffix)


def _compact_checkpoint(path: str | os.PathLike) -> None:
    # Turn a closed checkpoint into one self-contained, minimal file (no -wal / -shm needed). While another
    # process reads it (e.g. ExperimentGrid.progress), SQLite refuses at once, so this tries again for a while.
    # The run is complete either way, so in the end it only warns.
    deadline = time.monotonic() + _COMPACT_SECONDS
    con = sqlite3.connect(path, isolation_level=None)
    try:
        while True:
            try:
                con.execute("PRAGMA journal_mode=DELETE")
                con.execute("VACUUM")
                return
            except sqlite3.OperationalError as e:
                if e.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                    raise
                if time.monotonic() >= deadline:
                    break
            time.sleep(0.1)
    finally:
        con.close()
    warnings.warn(
        f"[ModelStore] The checkpoint {os.fspath(path)} was not compacted, because another process has it open. "
        "It is complete; keep its -wal and -shm files with it, if there are any.",
        UserWarning,
        stacklevel=2,
    )


def _capture_rngs() -> bytes:
    # The global random states: Python's random, NumPy's and, if PyTorch is imported, its CPU and
    # CUDA states, pickled. PyTorch is never imported here, so a run without it stays light.
    states: dict[str, Any] = {"random": random.getstate(), "numpy": np.random.get_state()}
    torch = sys.modules.get("torch")
    if torch is not None:
        states["torch"] = torch.get_rng_state()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            states["cuda"] = torch.cuda.get_rng_state_all()
    return pickle.dumps(states)


def _restore_rngs(rngs: bytes) -> None:
    # Restore the states returned by _capture_rngs.
    states = pickle.loads(rngs)
    random.setstate(states["random"])
    np.random.set_state(states["numpy"])
    if "torch" in states:
        import torch

        torch.set_rng_state(states["torch"])
        if "cuda" in states and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(states["cuda"])


def _model_key(tokens: Sequence[str], spec_key: str) -> bytes:
    # 128-bit hash of the model's identity; collisions are negligible for any realistic run.
    return hashlib.blake2b(("\x1f".join(tokens) + "\x1e" + spec_key).encode(), digest_size=16).digest()


class ModelStore:
    """SQLite database of one run: its models, history, header and snapshot.

    To inspect a run, use [models][SRToolkit.evaluation.model_store.ModelStore.models],
    [history][SRToolkit.evaluation.model_store.ModelStore.history],
    [trace][SRToolkit.evaluation.model_store.ModelStore.trace],
    [counts][SRToolkit.evaluation.model_store.ModelStore.counts],
    [skips][SRToolkit.evaluation.model_store.ModelStore.skips],
    [summary][SRToolkit.evaluation.model_store.ModelStore.summary],
    [get_header][SRToolkit.evaluation.model_store.ModelStore.get_header] and
    [snapshot][SRToolkit.evaluation.model_store.ModelStore.snapshot], then
    [close][SRToolkit.evaluation.model_store.ModelStore.close] the store. The other methods are
    for the evaluator.

    Args:
        path: The checkpoint file, or ``None`` (default) for a database in memory, which only
            ``mode="create"`` accepts.
        mode: ``"create"`` (default): create the file. ``"resume"``: open a checkpoint to continue
            its run; it shows the whole saved run until
            [rewind][SRToolkit.evaluation.model_store.ModelStore.rewind]. ``"read"``: open a
            checkpoint read-only, also while its run goes on; each read sees what was committed
            before it, and the writing methods raise ``sqlite3.OperationalError``.

    Raises:
        ValueError: If ``path`` is ``None`` with a mode other than ``"create"``, or the file is not
            a checkpoint, or is a checkpoint of another format version.
        FileExistsError: If ``mode="create"`` and a file exists at ``path``.
        FileNotFoundError: If ``mode`` is ``"resume"`` or ``"read"`` and no file exists at ``path``.
        sqlite3.OperationalError: If the file cannot be created or opened (e.g. its directory does
            not exist or is not writable).

    See Also:
        - [EvalResult.open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint]: open a
          run's checkpoint read-only.
        - [Results.from_checkpoint][SRToolkit.evaluation.results.Results.from_checkpoint]: load a
          checkpoint as results.
    """

    def __init__(self, path: str | os.PathLike | None = None, mode: Literal["create", "resume", "read"] = "create"):
        if mode not in ("create", "resume", "read"):
            raise ValueError(f"[ModelStore] mode must be 'create', 'resume' or 'read', got {mode!r}.")
        if path is None and mode != "create":
            raise ValueError(f"[ModelStore] mode={mode!r} needs a path; only mode='create' accepts None.")
        if path is not None and not os.fspath(path):
            raise ValueError("[ModelStore] path must not be empty; pass None for a database in memory.")
        self._read = mode == "read"
        self._closed = False
        if mode == "create":
            if path is not None and os.path.exists(path):
                raise FileExistsError(f"[ModelStore] {os.fspath(path)!r} already exists.")
            con = None
            try:
                # Transactions are managed explicitly (isolation_level=None); one is always open.
                con = sqlite3.connect(
                    ":memory:" if path is None else path, isolation_level=None, check_same_thread=False
                )
                if path is not None:
                    con.execute("PRAGMA journal_mode=WAL")
                    con.execute("PRAGMA synchronous=NORMAL")
                con.executescript(_SCHEMA)
                con.execute("INSERT INTO header VALUES ('format_version', ?)", (json.dumps(_FORMAT_VERSION),))
            except BaseException:
                if con is not None:
                    con.close()
                if path is not None:
                    _remove_checkpoint(path)
                raise
            self._con = con
            if path is None:
                # Nothing is lost with a database in memory, so it need not be closed by hand; without
                # this, Python 3.13 and newer warn (ResourceWarning) when it is garbage-collected.
                # Not at interpreter exit, where atexit handlers may still read the results.
                weakref.finalize(self, con.close).atexit = False
        else:
            assert path is not None  # checked above: only mode "create" accepts None
            if not os.path.exists(path):
                raise FileNotFoundError(f"[ModelStore] {os.fspath(path)!r} does not exist.")
            # Read mode is not a mode=ro connection: that creates -wal and -shm files next to a WAL
            # database and cannot remove them when it closes. query_only guards against raw SQL writes.
            self._con = sqlite3.connect(os.fspath(path), isolation_level=None, check_same_thread=False)
            if self._read:
                self._con.execute("PRAGMA query_only=ON")
            try:
                row = self._con.execute("SELECT value FROM header WHERE key = 'format_version'").fetchone()
            except sqlite3.DatabaseError:
                row = None
            if row is None or json.loads(row[0]) != _FORMAT_VERSION:
                self._con.close()
                found = "no format version" if row is None else f"format version {json.loads(row[0])!r}"
                raise ValueError(
                    f"[ModelStore] {os.fspath(path)!r} is not a checkpoint of format version "
                    f"{_FORMAT_VERSION} ({found})."
                )
            if not self._read:
                self._con.execute("PRAGMA synchronous=NORMAL")
        self._step: int | None = None  # the step in progress
        self._load_counts()
        self._pending = 0
        self._dirty = False
        self._last_commit = time.monotonic()
        self._snapshot_dirty = False  # a new model, call or skip since the last snapshot
        self._last_snapshot = self._last_commit
        if not self._read:
            self._con.execute("BEGIN")

    def _load_counts(self) -> None:
        # Kept in memory while writing; in mode="read", counts and skips query the file.
        self._counts = self._query_counts()
        self._skips = self._query_skips()

    def _query_counts(self) -> dict[str, int]:
        # unique equals the number of models, since a model is stored at its first call.
        row = self._con.execute(
            "SELECT (SELECT COUNT(*) FROM history), (SELECT COUNT(*) FROM history WHERE skip IS NULL), "
            "(SELECT COUNT(*) FROM models), (SELECT COUNT(*) FROM models WHERE scored), (SELECT COUNT(*) FROM steps)"
        ).fetchone()
        return dict(zip((*COUNTS, "steps"), row))

    def _query_skips(self) -> dict[str, int]:
        rows = self._con.execute(
            "SELECT reason, COUNT(*) FROM history JOIN skip_reasons ON skip = code GROUP BY code ORDER BY code"
        )
        return dict(rows.fetchall())

    @property
    def counts(self) -> dict[str, int]:
        """The length of the run so far, as [EvalResult.counts][SRToolkit.utils.types.EvalResult.counts]."""
        return self._query_counts() if self._read else dict(self._counts)

    @property
    def skips(self) -> dict[str, int]:
        """How many expressions the approach skipped, by reason, in the order the reasons first appeared."""
        return self._query_skips() if self._read else dict(self._skips)

    @property
    def _model_count(self) -> int:
        # Number of models; read from the file in mode="read", where another process may add some.
        if self._closed:
            self._con.execute("SELECT 1")  # raises: ProgrammingError if closed, RuntimeError if a commit failed
        if self._read:
            # An index lookup, unlike COUNT(*).
            return self._con.execute("SELECT COALESCE(MAX(idx) + 1, 0) FROM models").fetchone()[0]
        return self._counts["unique"]

    def _check_writable(self) -> None:
        # Raise if the store was opened with mode="read".
        if self._read:
            raise sqlite3.OperationalError("[ModelStore] the store was opened read-only (mode='read').")

    # Created on access, not stored: a stored view would form a reference cycle with the store and
    # keep a dropped evaluator's database open until the garbage collector runs.
    @property
    def models(self) -> "ModelsView":
        """[View][SRToolkit.evaluation.model_store.ModelsView] of the models, in the order added."""
        return ModelsView(self)

    @property
    def history(self) -> RunHistory:
        """The [history][SRToolkit.utils.types.RunHistory] of the run so far: every call, skip and step.

        Loads all rows; ``counts`` and ``skips`` are cheaper for totals.
        """
        rows = self._con.execute(
            "SELECT COALESCE(step, -1), COALESCE(idx, -1), COALESCE(skip, -1) FROM history ORDER BY k"
        )
        # Read row by row: a list of all rows would take many times the memory of the array.
        step, idx, skip = np.fromiter(chain.from_iterable(rows), dtype=np.int32).reshape(-1, 3).T
        times = self._con.execute("SELECT time FROM steps ORDER BY step").fetchall()
        return RunHistory(
            step=step,
            idx=idx,
            skip=skip,
            reasons=[reason for (reason,) in self._con.execute("SELECT reason FROM skip_reasons ORDER BY code")],
            step_times=np.array([math.nan if t is None else t for (t,) in times]),
        )

    def trace(self, count: Count = "proposed") -> list[int | None]:
        """Return which model each call was for, in order.

        Args:
            count: What to list instead of the calls: one of [COUNTS][SRToolkit.utils.types.COUNTS].

        Returns:
            Indices into ``models``. A repeated call repeats its index. With ``"generated"``, a skip gives
            the index of the model it repeats, or ``None`` if the expression was never evaluated.

        Raises:
            ValueError: If ``count`` is unknown.
        """
        queries = {
            "generated": "SELECT idx FROM history ORDER BY k",
            "proposed": "SELECT idx FROM history WHERE skip IS NULL ORDER BY k",
            "unique": "SELECT idx FROM models ORDER BY idx",
            "scored": "SELECT idx FROM models WHERE scored ORDER BY idx",
        }
        if count not in queries:
            raise ValueError(f"[ModelStore.trace] count must be one of {', '.join(COUNTS)}; got {count!r}.")
        return [index for (index,) in self._con.execute(queries[count])]

    def lookup(self, tokens: Sequence[str], spec_key: str) -> tuple[int, float, Status] | None:
        """Find a stored model.

        Args:
            tokens: The model's expression tokens.
            spec_key: The key of its free-constant specs, as computed by the evaluator (``""``
                without specs). The same tokens with different specs are different models.

        Returns:
            ``(index, error, status)`` of the model, or ``None`` if it is not stored.
        """
        row = self._con.execute(
            "SELECT idx, error, status FROM models WHERE key = ?", (_model_key(tokens, spec_key),)
        ).fetchone()
        return None if row is None else (row[0], math.nan if row[1] is None else row[1], cast(Status, row[2]))

    def add(self, tokens: Sequence[str], spec_key: str, model: ModelResult) -> int:
        """Store a new model and record the call that evaluated it, without committing.

        Args:
            tokens: The model's expression tokens.
            spec_key: The key of its free-constant specs, as in
                [lookup][SRToolkit.evaluation.model_store.ModelStore.lookup].
            model: The model; saved through [to_dict][SRToolkit.utils.types.ModelResult.to_dict].

        Returns:
            The model's index in ``models``.

        Raises:
            TypeError: If ``model`` cannot be saved (see
                [to_dict][SRToolkit.utils.types.ModelResult.to_dict]). Nothing is then stored.
        """
        self._check_writable()
        record = json.dumps(model.to_dict())
        index = self._counts["unique"]
        self._con.execute("SAVEPOINT add_model")
        try:
            self._con.execute(
                "INSERT INTO models VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    index,
                    _model_key(tokens, spec_key),
                    float(model.error),
                    model.status,
                    len(model.expr),
                    model.scored,
                    record,
                ),
            )
            self._add_row(index, None)
        except BaseException:
            self._con.execute("ROLLBACK TO add_model")
            raise
        finally:
            self._con.execute("RELEASE add_model")
        self._counts["proposed"] += 1
        self._counts["unique"] += 1
        self._counts["scored"] += bool(model.scored)
        self._pending += 1
        return index

    def _add_row(self, index: int | None, skip: int | None) -> None:
        # Append a history row to the step in progress.
        self._con.execute(
            "INSERT INTO history VALUES (?, ?, ?, ?)", (self._counts["generated"], self._step, index, skip)
        )
        self._counts["generated"] += 1
        self._dirty = self._snapshot_dirty = True

    def add_call(self, index: int) -> None:
        """Record a repeated call to a stored model (a cache hit), without committing.

        Args:
            index: The model's index, as returned by
                [lookup][SRToolkit.evaluation.model_store.ModelStore.lookup].
        """
        self._check_writable()
        self._add_row(index, None)
        self._counts["proposed"] += 1

    def add_skip(self, reason: str, index: int | None = None) -> None:
        """Record a skip, without committing: an expression the approach discarded without evaluating it.

        Args:
            reason: Why it was skipped, e.g. ``"evaluated"``.
            index: The index of its model, if it was evaluated before.
        """
        self._check_writable()
        if reason not in self._skips:
            self._con.execute("INSERT INTO skip_reasons VALUES (?, ?)", (len(self._skips), reason))
            self._skips[reason] = 0
        self._add_row(index, list(self._skips).index(reason))
        self._skips[reason] += 1

    def begin_step(self) -> None:
        """Start the next step of the approach.

        The calls and skips recorded until ``end_step`` belong to it. Steps are counted from 1.

        Raises:
            RuntimeError: If a step is in progress.
        """
        self._check_writable()
        if self._step is not None:
            raise RuntimeError(f"[ModelStore.begin_step] step {self._step} has not ended; steps cannot be nested.")
        step = self._counts["steps"] + 1
        self._con.execute("INSERT INTO steps VALUES (?, NULL)", (step,))
        self._step = self._counts["steps"] = step

    def end_step(self, time: float | None) -> None:
        """End the step in progress.

        Args:
            time: The run's wall time so far, in seconds; ``None`` if the step was cut short (``nan`` in
                [step_times][SRToolkit.utils.types.RunHistory]).

        Raises:
            RuntimeError: If no step is in progress.
        """
        self._check_writable()
        if self._step is None:
            raise RuntimeError("[ModelStore.end_step] no step is in progress; call begin_step first.")
        self._con.execute("UPDATE steps SET time = ? WHERE step = ?", (time, self._step))
        self._step = None

    @property
    def commit_due(self) -> bool:
        """Whether it is time to commit.

        ``True`` once 1000 models were added since the last commit, or 30 s passed and anything was
        added.
        """
        return self._pending >= _COMMIT_MODELS or (
            self._dirty and time.monotonic() - self._last_commit >= _COMMIT_SECONDS
        )

    def snapshot_due(self, interval: float) -> bool:
        """Return whether it is time for a snapshot.

        Args:
            interval: The minimum number of seconds between two snapshots.

        Returns:
            ``True`` if a model, call or skip was added since the last snapshot (or since opening the
            store) and at least ``interval`` seconds have passed.
        """
        return self._snapshot_dirty and time.monotonic() - self._last_snapshot >= interval

    def save_snapshot(
        self, state: bytes, rngs: bytes, callbacks: list[dict], headers: dict[str, Any] | None = None
    ) -> None:
        """Save the point the run has reached as its snapshot, and commit.

        Replaces the previous snapshot. Call it between two steps.

        Args:
            state: The approach's state, as returned by
                [dump_search_state][SRToolkit.approaches.approach.Approach.dump_search_state].
            rngs: The pickled global random states, as captured by the evaluator.
            callbacks: The callbacks' states; must be accepted by ``json.dumps``.
            headers: Header values saved in the same commit as the snapshot (both are saved or
                neither); a ``None`` value deletes its key, as in
                [set_header][SRToolkit.evaluation.model_store.ModelStore.set_header].

        Raises:
            TypeError: If ``callbacks`` or a header value cannot be saved as JSON. Nothing is then
                recorded.
            sqlite3.Error: If the commit fails (see
                [commit][SRToolkit.evaluation.model_store.ModelStore.commit]).

        See Also:
            - [rewind][SRToolkit.evaluation.model_store.ModelStore.rewind]: return to the snapshot
              on resume.
        """
        self._check_writable()
        saved_callbacks = json.dumps(callbacks)
        headers = headers or {}
        saved_headers = [(key, json.dumps(value)) for key, value in headers.items() if value is not None]
        self._con.executemany(
            "DELETE FROM header WHERE key = ?", [(key,) for key, value in headers.items() if value is None]
        )
        self._con.executemany("INSERT OR REPLACE INTO header VALUES (?, ?)", saved_headers)
        self._con.execute(
            "INSERT OR REPLACE INTO snapshot VALUES (0, ?, ?, ?, ?, ?, ?, ?)",
            (
                self._counts["proposed"],
                self._counts["unique"],
                self._counts["generated"],
                self._counts["steps"],
                state,
                rngs,
                saved_callbacks,
            ),
        )
        self.commit()
        self._snapshot_dirty = False
        self._last_snapshot = time.monotonic()

    @property
    def snapshot(self) -> Snapshot | None:
        """The last [Snapshot][SRToolkit.evaluation.model_store.Snapshot] saved, or ``None``."""
        row = self._con.execute(
            "SELECT state, rngs, callbacks, num_calls, num_models, num_rows, num_steps FROM snapshot WHERE id = 0"
        ).fetchone()
        if row is None:
            return None
        state, rngs, callbacks, *numbers = row
        return Snapshot(bytes(state), bytes(rngs), json.loads(callbacks), *numbers)

    @property
    def min_error(self) -> float:
        """The smallest error of the stored models, ``inf`` if there are none."""
        (error,) = self._con.execute("SELECT MIN(error) FROM models").fetchone()
        return float("inf") if error is None else error

    def summary(self, top_k: int) -> tuple[list[ModelResult], RunSummary]:
        """Return the best models and a summary of the run, without loading every model.

        The result is what [EvalResult][SRToolkit.utils.types.EvalResult] would give from all models and
        the history: the ``top_k`` best models, ranked as by
        [top_models][SRToolkit.utils.types.EvalResult.top_models], and a
        [RunSummary][SRToolkit.utils.types.RunSummary]. Memory grows with ``top_k``, not with the run.

        Args:
            top_k: The number of best models to return, at least 1.

        Returns:
            ``(top_models, summary)``: the best ``min(top_k, number of models)`` models, best first,
            and the summary.

        Raises:
            ValueError: If ``top_k < 1``.

        See Also:
            - [EvalResult.top_models][SRToolkit.utils.types.EvalResult.top_models]: the same ranking
              on a full result.
        """
        if top_k < 1:
            raise ValueError(f"[ModelStore.summary] top_k must be at least 1, got {top_k}.")

        def model(index: int) -> ModelResult:
            (record,) = self._con.execute("SELECT record FROM models WHERE idx = ?", (index,)).fetchone()
            return ModelResult.from_dict(json.loads(record))

        # NaN is stored as NULL; a failed model sorts after every finite one, then by length (_ranking_key).
        failed = "(error IS NULL OR abs(error) = :inf)"
        inf = {"inf": float("inf")}
        top = self._con.execute(
            f"SELECT record FROM models ORDER BY {failed}, CASE WHEN {failed} THEN 0 ELSE error END, length, idx "
            "LIMIT :k",
            {**inf, "k": top_k},
        )
        top_models = [ModelResult.from_dict(json.loads(record)) for (record,) in top]

        incumbents: list[tuple[dict[str, int], int, ModelResult]] = []
        best = None
        positions = dict.fromkeys((*COUNTS, "steps"), 0)
        rows = self._con.execute(
            "SELECT step, history.idx, skip, error, scored FROM history LEFT JOIN models USING (idx) ORDER BY k"
        )
        for step, index, skip, error, scored in rows:
            positions["generated"] += 1
            positions["steps"] = step or positions["steps"]
            if skip is not None:
                continue
            positions["proposed"] += 1
            if index < positions["unique"]:
                continue  # a cache hit: models are numbered by their first call
            positions["unique"] += 1
            positions["scored"] += bool(scored)
            if error is not None and math.isfinite(error) and (best is None or error < best):
                best = error
                incumbents.append((dict(positions), index, model(index)))

        def by_status(query: str) -> dict[str, int]:
            found = dict(self._con.execute(query).fetchall())
            return {status: found.get(status, 0) for status in STATUSES}

        # Per length, the lowest finite error and the first model with it; then keep strict improvements.
        front: list[ModelResult] = []
        rows = self._con.execute(
            f"SELECT error, MIN(idx) FROM models JOIN (SELECT length, MIN(error) AS best FROM models WHERE NOT "
            f"{failed} GROUP BY length) USING (length) WHERE error = best GROUP BY length ORDER BY length",
            inf,
        )
        for error, index in rows.fetchall():
            if not front or error < front[-1].error:
                front.append(model(index))

        return top_models, RunSummary(
            counts=dict(self.counts),
            skips=self.skips,
            incumbents=incumbents,
            status_counts={
                "proposed": by_status(
                    "SELECT status, COUNT(*) FROM history JOIN models USING (idx) WHERE skip IS NULL GROUP BY status"
                ),
                "unique": by_status("SELECT status, COUNT(*) FROM models GROUP BY status"),
                "scored": by_status("SELECT status, COUNT(*) FROM models WHERE scored GROUP BY status"),
            },
            pareto_front=front,
        )

    def rewind(self) -> None:
        """Return to the last snapshot: delete every model, call, skip and step after it, and commit.

        The evaluator calls it right after opening the store with ``mode="resume"``, so the run
        continues from the snapshot. Without a snapshot everything is deleted.

        See Also:
            - [save_snapshot][SRToolkit.evaluation.model_store.ModelStore.save_snapshot]: record
              the point to return to.
        """
        self._check_writable()
        snapshot = self.snapshot
        num_models, num_rows, num_steps = (
            (0, 0, 0) if snapshot is None else (snapshot.num_models, snapshot.num_rows, snapshot.num_steps)
        )
        self._con.execute("DELETE FROM history WHERE k >= ?", (num_rows,))
        self._con.execute("DELETE FROM models WHERE idx >= ?", (num_models,))
        self._con.execute("DELETE FROM steps WHERE step > ?", (num_steps,))
        self._con.execute(
            "DELETE FROM skip_reasons WHERE code NOT IN (SELECT skip FROM history WHERE skip IS NOT NULL)"
        )
        self._load_counts()
        self.commit()

    @contextmanager
    def consistent_read(self) -> Generator[None, None, None]:
        """Make every read inside the ``with`` block see the file as it was at its first read.

        For a store opened with ``mode="read"`` while its run goes on; without it, the models and
        the history could come from different commits. In other modes it does nothing.
        """
        if not self._read:
            yield
            return
        self._con.execute("BEGIN")
        try:
            yield
        finally:
            self._con.execute("COMMIT")

    def get_header(self, key: str, default: Any = None) -> Any:
        """Return the value stored under ``key`` in the header.

        Includes values set and not yet committed.

        Args:
            key: The header key (e.g. ``"fingerprint"``, ``"stop_reason"``).
            default: The value to return if ``key`` is not stored.

        Returns:
            The value as ``json.loads`` gives it (tuples as lists, dict keys as strings), or
            ``default``.
        """
        row = self._con.execute("SELECT value FROM header WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row[0])

    def set_header(self, key: str, value: Any) -> None:
        """Store ``value`` under ``key`` in the header, saved with the next commit.

        Args:
            key: The header key.
            value: Any value ``json.dumps`` accepts; ``None`` deletes the key.

        Raises:
            TypeError: If ``value`` cannot be saved as JSON (``json.dumps``).
        """
        self._check_writable()
        if value is None:
            self._con.execute("DELETE FROM header WHERE key = ?", (key,))
        else:
            self._con.execute("INSERT OR REPLACE INTO header VALUES (?, ?)", (key, json.dumps(value)))

    def commit(self) -> None:
        """Commit the pending models, history and header values to the checkpoint file.

        In memory or in ``mode="read"`` it does nothing.

        Raises:
            sqlite3.Error: If the commit fails (e.g. the disk is full). The uncommitted changes are
                rolled back and the connection is closed; every later call raises
                ``RuntimeError``.
            RuntimeError: If an earlier commit failed.
        """
        self._commit(begin=True)

    def _commit(self, begin: bool) -> None:
        # Commit and, with begin, open the next transaction. A failed commit rolls back and closes.
        if self._read:
            self._con.execute("SELECT 1")  # raises if closed
            return
        try:
            # No transaction is open if a KeyboardInterrupt came between the last COMMIT and BEGIN.
            if self._con.in_transaction:
                self._con.execute("COMMIT")
        except sqlite3.Error as e:
            try:
                self._con.execute("ROLLBACK")
            except sqlite3.Error:
                pass  # the failed COMMIT may have ended the transaction already
            self._con.close()
            self._con = cast(sqlite3.Connection, _FailedConnection(e))  # raises on any use
            self._closed = True
            raise
        if begin:
            # A compacted checkpoint is switched back to WAL here, outside a transaction and only
            # once the run goes on, so a refused resume (closed without changes) leaves it untouched.
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.execute("BEGIN")
        self._pending = 0
        self._dirty = False
        self._last_commit = time.monotonic()

    @property
    def closed(self) -> bool:
        """Whether the store is closed, by [close][SRToolkit.evaluation.model_store.ModelStore.close] or a failed commit."""
        return self._closed

    def close(self) -> None:
        """Commit and close the database.

        A checkpoint file is then complete without its ``-wal`` and ``-shm`` files (unless a reader
        still has it open); a database in memory is lost. Afterwards the store and its models can
        no longer be used. Closing again does nothing.

        Raises:
            sqlite3.Error: If the final commit fails; the store is closed anyway, and later calls
                raise ``RuntimeError``.
        """
        if self._closed:
            return
        try:
            self._commit(begin=False)
        finally:
            if not self._closed:
                self._con.close()
                self._closed = True


class _FailedConnection:
    # Stands in for the connection of a store whose commit failed, so every later use says so.
    def __init__(self, error: sqlite3.Error):
        self._error = error

    def execute(self, *args: Any) -> Any:
        raise RuntimeError(
            f"[ModelStore] a commit failed earlier ({self._error}); the store is closed. The checkpoint "
            "keeps what was committed before and can be resumed."
        )

    def __getattr__(self, name: str) -> Any:  # e.g. in_transaction
        self.execute()


class ModelsView(Sequence[ModelResult]):
    """Read-only sequence of the models in a [ModelStore][SRToolkit.evaluation.model_store.ModelStore].

    It is live: models added later appear in it. Supports ``len``, indexing (negative too), slicing (giving a
    list) and iteration. Equal to any list or tuple with equal models in the same order.

    Examples:
        >>> import numpy as np
        >>> from SRToolkit.evaluation import Evaluator
        >>> se = Evaluator(np.array([[1.0], [2.0]]), np.array([1.0, 2.0]))
        >>> _ = se.evaluate_expr(["X_0"])
        >>> len(se.models), se.models[-1].expr
        (1, ['X_0'])
    """

    def __init__(self, store: ModelStore):
        self._store = store

    def __len__(self) -> int:
        return self._store._model_count

    @overload
    def __getitem__(self, index: int) -> ModelResult: ...

    @overload
    def __getitem__(self, index: slice) -> list[ModelResult]: ...

    def __getitem__(self, index: int | slice) -> ModelResult | list[ModelResult]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = operator.index(index)  # numpy integers too
        position = index + len(self) if index < 0 else index
        if not 0 <= position < len(self):
            raise IndexError(f"index {index} out of range")
        (record,) = self._store._con.execute("SELECT record FROM models WHERE idx = ?", (position,)).fetchone()
        return ModelResult.from_dict(json.loads(record))

    def __iter__(self) -> Iterator[ModelResult]:
        for (record,) in self._store._con.execute("SELECT record FROM models ORDER BY idx"):
            yield ModelResult.from_dict(json.loads(record))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or isinstance(other, str):
            return NotImplemented
        return len(self) == len(other) and all(a == b for a, b in zip(self, other))
