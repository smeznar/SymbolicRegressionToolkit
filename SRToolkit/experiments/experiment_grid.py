"""Run grids of symbolic regression experiments, locally or on a cluster.

- [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]: datasets × noise
  conditions × approaches × seeds. Saves itself as ``grid.json``, turns into jobs or command
  files, tracks progress and merges results.
- [ExperimentJob][SRToolkit.experiments.experiment_grid.ExperimentJob]: one dataset × approach ×
  seed run that can be resumed and is saved to one result file.
- [ExperimentInfo][SRToolkit.experiments.experiment_grid.ExperimentInfo]: a job's settings that
  are not part of the dataset or the approach (seed, result path, ...).

**Typical workflow.** Locally::

    grid = ExperimentGrid(Nguyen(), [ProGED(), EDHiE()], num_experiments=5, results_dir="runs")
    grid.adapt_if_missing()
    for job in grid.create_jobs():
        job.run()
    results = grid.load_results("NG-1", "ProGED")

On a cluster, ``grid.save_commands("commands.txt")`` writes one command per job (and a
``prepare_commands.txt`` to run first if some approaches must adapt); run the lines with any
scheduler, then check ``grid.progress()`` and load the results as above. The same steps are
available from the [command line][SRToolkit.experiments.__main__]:
``python -m SRToolkit.experiments run_job|adapt|commands|progress``.

**Noise.** ``noise_levels`` and ``noise_kinds`` add noise to the targets ``y`` the search runs on
(see [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]), so the grid compares
approaches across noise. Each job adds its noise when it starts, seeded by the job's seed, so
every seed sees another draw; ``grid.json`` and the data cache hold only the clean data. The test
split stays clean, and all noise conditions of a dataset share its adapted state. Adding noise
levels to a grid keeps the results it already has.

**Job files.** Each job keeps its files in one directory (in a grid,
``results_dir/{dataset}/{approach}/``, or ``results_dir/{dataset}_{kind}{level}/{approach}/`` with
noise, e.g. ``NG-1_gaussian0.01``):

- ``exp_{seed}.json``: its result, which marks it done;
- ``exp_{seed}.sqlite``: its checkpoint (see [Checkpoints][SRToolkit.evaluation.evaluator]), while
  it is unfinished. Once the result is saved it is deleted or, with ``keep_checkpoint=True``,
  compacted into one self-contained file that the result refers to;
- ``exp_{seed}.lock``: locked while the job runs, so it never runs in two processes at once, and
  deleted once its result is saved. Where files cannot be locked (Windows, or a filesystem without
  ``flock``), jobs warn and run unlocked.

[ExperimentJob.status][SRToolkit.experiments.experiment_grid.ExperimentJob.status] reads the job's
state from these files, and running an unfinished job again resumes it from its checkpoint.
[ExperimentJob.extend][SRToolkit.experiments.experiment_grid.ExperimentJob.extend] continues a
job's run with new limits (a larger budget, a longer time limit); a done job can be extended only
if its checkpoint was kept, and stays done with its old result until the extension finishes. The
grid and ``grid.json`` keep the limits the grid was created with. Reading a running job's
checkpoint from another node over a network filesystem is not guaranteed to work.

**Shared adapted states.** In ``adapted_states``, datasets may share a state path when the
approach's adaptation depends only on what they share (e.g. EDHiE with one symbol library): it is
adapted on the first dataset listed for that path and reused by the others, with a warning.
"""

import contextlib
import dataclasses
import json
import os
import shlex
import sqlite3
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

try:
    import fcntl
except ImportError:  # e.g. Windows: jobs are not locked
    fcntl = None  # type: ignore[assignment]

from SRToolkit.approaches.approach import Approach, _check_adaptation_scope
from SRToolkit.bundle._relocate import _auto_bind, _class_refs, _import_class
from SRToolkit.dataset.benchmark import Benchmark
from SRToolkit.dataset.data_source import _check_noise
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.evaluation.callbacks import Callback, CallbackDispatcher, ExperimentEvent
from SRToolkit.evaluation.model_store import (
    ModelStore,
    _checkpoint_reference,
    _compact_checkpoint,
    _remove_checkpoint,
    _run_finished,
)
from SRToolkit.evaluation.ranking import build_ranking
from SRToolkit.evaluation.results import Results

# Lock files this process holds. status() must not open them: on NFS, flock is emulated by fcntl
# locks, and closing any descriptor of a file drops all of this process's locks on it.
_held_locks: set[str] = set()


def _warn_missing_class_deps(configs: list[dict]) -> None:
    # One warning listing the *_class paths in configs that cannot be imported; loading stays lazy,
    # so the job fails when it runs. Call after binding, so bundle paths are already rewritten.
    missing: list[str] = []
    seen: set[str] = set()
    for cfg in configs:
        for class_path, _ in _class_refs(cfg):
            if class_path in seen:
                continue
            seen.add(class_path)
            if "." not in class_path:  # a built-in alias such as ranking_class "rmse"
                continue
            try:
                _import_class(class_path, "referenced")
            except ImportError:
                missing.append(class_path)
    if missing:
        warnings.warn(
            "[ExperimentGrid] These classes referenced by the grid could not be imported "
            "on this machine:\n  - " + "\n  - ".join(missing) + "\n"
            "Install the providing .srtk bundle(s) before running jobs, or the grid will "
            "fail at run time. If a config has no '_bundle' key, call bind_config(config) first.",
            stacklevel=3,
        )


def _check_grid_settings(
    where: str, num_experiments: int, top_k: int, keep_all_models: bool, snapshot_interval: float | None
) -> None:
    # The checks ExperimentGrid and ExperimentGrid.from_dict share.
    if num_experiments < 1:
        raise ValueError(f"[{where}] num_experiments must be at least 1, got {num_experiments}.")
    if not keep_all_models and top_k <= 0:
        raise ValueError(f"[{where}] keep_all_models=False needs top_k >= 1, got {top_k}.")
    if snapshot_interval is not None and not snapshot_interval > 0:
        raise ValueError(f"[{where}] snapshot_interval must be positive or None, got {snapshot_interval!r}.")


def _check_noise_axes(where: str, levels: Sequence[float], kinds: Sequence[str]) -> tuple[list[float], list[str]]:
    # The noise levels and kinds checked, as lists without duplicates in the given order.
    if len(levels) == 0 or len(kinds) == 0:
        raise ValueError(f"[{where}] noise_levels and noise_kinds must not be empty.")
    for level in levels:
        _check_noise(level, kinds[0], where)
    for kind in kinds:
        _check_noise(0.0, kind, where)
    return list(dict.fromkeys(float(level) for level in levels)), list(dict.fromkeys(kinds))


def _condition_name(dataset_name: str, noise_level: float, noise_kind: str) -> str:
    # The dataset's name under a noise condition: its result folder and its label in progress().
    return dataset_name if noise_level == 0 else f"{dataset_name}_{noise_kind}{noise_level!r}"


def _bind_or_warn(config: dict) -> dict:
    # _auto_bind, but a bundle that cannot be resolved only warns: the config stays unbound and the
    # job fails when it runs, instead of from_dict.
    try:
        return _auto_bind(config)
    except Exception as exc:  # noqa: BLE001 - missing/!resolvable bundle shouldn't break load
        warnings.warn(
            f"[ExperimentGrid] Could not bind a config to its bundle ({exc}). "
            "Install the providing .srtk bundle before running jobs.",
            stacklevel=3,
        )
        return config


@dataclass
class ExperimentInfo:
    """The settings of one experiment run that are not part of its dataset or approach.

    [ExperimentGrid.build_job][SRToolkit.experiments.experiment_grid.ExperimentGrid.build_job]
    builds these; you need one only to run an
    [ExperimentJob][SRToolkit.experiments.experiment_grid.ExperimentJob] yourself.

    Attributes:
        seed: Random seed for the evaluator and the approach's search.
        result_path: Path of the result file, ending in ``.json``, or a directory (an existing
            one, or a path ending in a separator), in which case the result is
            ``exp_{seed}.json`` there.
        top_k: Number of top-ranked expressions kept in the result. Default ``20``.
        adapted_state_path: Path of the adapted state of a ``"once"``-scoped approach: loaded if
            it exists, else created. ``None``: adapt on every run without saving.
        keep_checkpoint: Keep the job's checkpoint after its result is saved, e.g. to inspect all
            its models later. Default ``False``: it is deleted.
        snapshot_interval: Seconds between the job's snapshots (see
            [Checkpoints][SRToolkit.evaluation.evaluator]); ``None``: only when the approach's
            step loop ends. Default ``300.0``.
        keep_all_models: As for
            [get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]: ``False``
            saves only the ``top_k`` models and a summary of the run. Default ``True``.
        noise_level: Level of the noise added to the dataset's ``y`` before the run, seeded by
            ``seed`` (see [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]).
            Default ``0.0``: none.
        noise_kind: Kind of the noise, as for ``with_noise``; unused when ``noise_level`` is
            ``0``. Default ``"gaussian"``.

    Examples:
        >>> info = ExperimentInfo(seed=42, result_path="/results/exp_42.json")
        >>> info.top_k
        20
    """

    seed: int
    result_path: str
    top_k: int = 20
    adapted_state_path: str | None = None
    keep_checkpoint: bool = False
    snapshot_interval: float | None = 300.0
    keep_all_models: bool = True
    noise_level: float = 0.0
    noise_kind: str = "gaussian"

    def to_dict(self) -> dict:
        """Return the fields as a JSON-safe dict.

        Returns:
            The fields by name, for
            [from_dict][SRToolkit.experiments.experiment_grid.ExperimentInfo.from_dict].
        """
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentInfo":
        """Rebuild an ExperimentInfo from its dict.

        Args:
            d: The output of
                [to_dict][SRToolkit.experiments.experiment_grid.ExperimentInfo.to_dict]; fields
                with a default may be left out.

        Returns:
            The rebuilt ExperimentInfo.
        """
        return cls(**d)


class ExperimentJob:
    """One experiment, one dataset × approach × seed run, that can be resumed and saves one result.

    In a grid, [build_job][SRToolkit.experiments.experiment_grid.ExperimentGrid.build_job] builds
    the jobs; build one yourself to run a single experiment with its own result file. For the
    files a job keeps, see [experiment_grid][SRToolkit.experiments.experiment_grid].

    Args:
        dataset: A [Dataset][SRToolkit.dataset.dataset.Dataset], or its ``to_dict()`` as a dict or
            the path of a JSON file.
        approach: An [Approach][SRToolkit.approaches.approach.Approach], or its ``to_dict()`` as a
            dict or the path of a JSON file.
        info: The job's [ExperimentInfo][SRToolkit.experiments.experiment_grid.ExperimentInfo], or
            its ``to_dict()`` as a dict or the path of a JSON file.
        callbacks: A [Callback][SRToolkit.evaluation.callbacks.Callback], a callback's
            ``to_dict()``, or a list of either, for
            [run][SRToolkit.experiments.experiment_grid.ExperimentJob.run]. Each run gets fresh
            callback instances. ``None`` for none.

    Attributes:
        dataset_name: Name of the dataset (without noise; the noise is in ``info``).
        approach_name: Name of the approach.
        seed: Random seed (from ``info``).
        info: The job's [ExperimentInfo][SRToolkit.experiments.experiment_grid.ExperimentInfo].
        result_path: Path of the job's result file.
        checkpoint_path: Path of the job's checkpoint: ``result_path`` with the extension
            ``.sqlite``.

    Raises:
        ValueError: If ``info.result_path`` is neither a directory nor a ``.json`` path.

    Examples:
        >>> job = ExperimentJob(dataset, approach, ExperimentInfo(seed=0, result_path="out/"))  # doctest: +SKIP
        >>> job.run()  # doctest: +SKIP
    """

    def __init__(
        self,
        dataset: Dataset | str | dict,
        approach: Approach | str | dict,
        info: ExperimentInfo | str | dict,
        callbacks: Callback | list[Callback] | dict | list[dict] | None = None,
    ) -> None:
        if isinstance(info, ExperimentInfo):
            self.info = info
        elif isinstance(info, str):
            with open(info) as f:
                self.info = ExperimentInfo.from_dict(json.load(f))
        else:
            self.info = ExperimentInfo.from_dict(dict(info))

        if isinstance(dataset, Dataset):
            self._dataset_instance: Dataset | None = dataset
            self._dataset_dict: dict | None = None
            self.dataset_name: str = dataset.dataset_name
        elif isinstance(dataset, str):
            with open(dataset) as f:
                self._dataset_dict = json.load(f)
            self._dataset_instance = None
            self.dataset_name = self._dataset_dict["dataset_name"]
        else:
            self._dataset_dict = dict(dataset)
            self._dataset_instance = None
            self.dataset_name = self._dataset_dict["dataset_name"]

        if isinstance(approach, Approach):
            self._approach_instance: Approach | None = approach
            self._approach_dict: dict | None = None
            self.approach_name: str = approach.name
        elif isinstance(approach, str):
            with open(approach) as f:
                self._approach_dict = json.load(f)
            self._approach_instance = None
            self.approach_name = self._approach_dict["name"]
        else:
            self._approach_dict = dict(approach)
            self._approach_instance = None
            self.approach_name = self._approach_dict["name"]

        self.seed = self.info.seed

        if callbacks is None:
            self._callback_configs: list[dict] | None = None
        elif isinstance(callbacks, list):
            self._callback_configs = [cb if isinstance(cb, dict) else cb.to_dict() for cb in callbacks]
        else:
            self._callback_configs = [callbacks if isinstance(callbacks, dict) else callbacks.to_dict()]

        path = self.info.result_path
        if os.path.isdir(path) or path.endswith(("/", os.sep)):
            self.result_path = os.path.join(path, f"exp_{self.seed}.json")
        elif os.path.splitext(path)[1].lower() == ".json":
            self.result_path = path
        else:
            raise ValueError(
                "[ExperimentJob] result_path must be a .json path or a directory (an existing one, or ending "
                f"in a separator), got {path!r}."
            )
        self.checkpoint_path = os.path.splitext(self.result_path)[0] + ".sqlite"
        self._lock_path = os.path.splitext(self.result_path)[0] + ".lock"

    def _is_done(self) -> bool:
        return os.path.exists(self.result_path)

    @property
    def status(self) -> Literal["done", "running", "not started", "interrupted", "crashed"]:
        """The job's state, read from its files: the state of its latest attempt.

        The first that applies (for the files, see
        [experiment_grid][SRToolkit.experiments.experiment_grid]):

        - ``"done"``: its result exists;
        - ``"running"``: a process holds its lock;
        - ``"not started"``: it has no checkpoint;
        - ``"interrupted"``: its latest attempt was stopped by Ctrl-C or SIGTERM;
        - ``"crashed"``: it has any other checkpoint: the process was killed or the search raised
          before the result was saved, or the checkpoint cannot be read.

        Running an interrupted or crashed job resumes it. A done job whose
        [extension][SRToolkit.experiments.experiment_grid.ExperimentJob.extend] did not finish
        stays ``"done"``. Where files cannot be locked, a running job is never ``"running"``.

        See Also:
            - [progress][SRToolkit.experiments.experiment_grid.ExperimentGrid.progress]: the
              statuses of a whole grid.
        """
        if self._is_done():
            return "done"
        if os.path.abspath(self._lock_path) in _held_locks:
            return "running"
        if fcntl is not None:
            try:
                with open(self._lock_path, "rb") as lock:
                    # Shared: on NFS (flock emulated by fcntl locks) an exclusive lock needs write access.
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)  # released when closed
            except BlockingIOError:
                return "running"
            except OSError:  # no lock file, or no locking
                pass
        if not os.path.exists(self.checkpoint_path):
            return "not started"
        try:
            store = ModelStore(self.checkpoint_path, "read")
            try:
                reason = store.get_header("stop_reason")
            finally:
                store.close()
        except (ValueError, sqlite3.Error):  # not a readable checkpoint
            return "crashed"
        return "interrupted" if reason == "interrupted" else "crashed"

    def run(self, rerun: bool = False) -> None:
        """Run the experiment and save its result to ``result_path``.

        A done job does nothing unless ``rerun``. With ``info.noise_level`` above ``0``, the run
        uses the dataset with that noise added, seeded by ``info.seed`` and keeping the dataset's
        name (see [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]). The approach
        adapts as its
        [adaptation_scope][SRToolkit.approaches.approach.Approach.adaptation_scope] says
        (``"once"``: with ``info.adapted_state_path``). An unfinished job resumes from its
        checkpoint; an approach whose runs cannot be resumed (see
        [supports_steps][SRToolkit.approaches.approach.Approach.supports_steps]) starts afresh
        instead, with a ``UserWarning``. If the dataset has a test split, a finished run (also one
        read from a finished checkpoint) is scored on it as the dataset's ``settings.holdout`` says,
        before its result is saved (see
        [Dataset.holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric]); a run the job
        ran is scored before the callbacks' ``on_experiment_end``. A run read from a finished
        checkpoint gets no callbacks.

        A job stopped by Ctrl-C or SIGTERM keeps its checkpoint, saves no result, calls the
        callbacks' ``on_experiment_end`` with its results so far and raises ``KeyboardInterrupt``.
        A job whose search raises keeps its checkpoint, and the exception propagates. Either can
        be resumed by running it again.

        Args:
            rerun: Run the job afresh, deleting its result and checkpoint once the dataset and
                approach are set up (a saved adapted state is kept). Default ``False``.

        Raises:
            KeyboardInterrupt: If the run was stopped by Ctrl-C or SIGTERM.
            RuntimeError: If another process is running the job.
            ValueError: If ``info.keep_all_models`` is ``False`` and ``info.top_k < 1``, or the
                job resumes a checkpoint whose run had other data, seed, limits or evaluator
                settings (see [checkpoints][SRToolkit.evaluation.evaluator]).

        See Also:
            - [extend][SRToolkit.experiments.experiment_grid.ExperimentJob.extend]: continue a
              run with new limits.
        """
        info = self.info
        if not info.keep_all_models and info.top_k <= 0:
            raise ValueError(f"[ExperimentJob] keep_all_models=False needs top_k >= 1, got {info.top_k}.")
        if self._is_done() and not rerun:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.result_path)), exist_ok=True)
        with self._locked() as valid:
            if not valid:
                if self._is_done() and not rerun:
                    return
                raise RuntimeError("[ExperimentJob] The job just finished in another process; run it again.")
            if not rerun and self._is_done():  # finished by another process in the meantime
                if os.path.exists(self._lock_path):
                    os.remove(self._lock_path)
                return

            if not rerun and os.path.exists(self.checkpoint_path) and _run_finished(self.checkpoint_path):
                results = Results.from_checkpoint(
                    self.checkpoint_path, self.approach_name, info.top_k, info.keep_all_models
                )
                self._dataset_and_approach()[0]._score_test(results, info.seed)
                self._save_result(results)
                return

            dataset, approach = self._dataset_and_approach()
            if approach.adaptation_scope == "once":
                dataset.adapt_or_load(approach, self.info.adapted_state_path)
            elif approach.adaptation_scope == "experiment":
                approach.adapt(dataset.X, dataset.background_knowledge, dataset.required_constraints)

            if rerun:  # only now that setup succeeded
                if os.path.exists(self.result_path):
                    os.remove(self.result_path)
                _remove_checkpoint(self.checkpoint_path)
            resume = os.path.exists(self.checkpoint_path)
            if resume and not approach.supports_steps:
                warnings.warn(
                    f"[ExperimentJob] {self.approach_name} cannot continue from a snapshot, so its checkpoint "
                    f"{self.checkpoint_path} cannot be resumed; the job starts afresh and replaces it.",
                    UserWarning,
                )
                _remove_checkpoint(self.checkpoint_path)
                resume = False
            evaluator = dataset.create_evaluator(
                seed=self.info.seed,
                checkpoint=self.checkpoint_path,
                resume=resume,
                snapshot_interval=self.info.snapshot_interval,
            )
            try:
                evaluator._experiment_id = f"{self._condition_name()}_{self.approach_name}_{self.info.seed}"
                dispatcher: CallbackDispatcher | None = None
                if self._callback_configs:
                    cbs = [Callback.from_config_dict(d) for d in self._callback_configs]
                    dispatcher = CallbackDispatcher(callbacks=cbs)
                    evaluator.register_callbacks(dispatcher)

                event = ExperimentEvent(
                    dataset_name=self.dataset_name,
                    approach_name=self.approach_name,
                    max_evaluations=evaluator.max_evaluations,
                    success_threshold=evaluator.success_threshold,
                    seed=self.info.seed,
                )
                if dispatcher is not None:
                    dispatcher.on_experiment_start(event)

                with evaluator.stop_on_signals():
                    approach.run(evaluator, self.info.seed)
                results = evaluator.get_results(self.approach_name, info.top_k, keep_all_models=info.keep_all_models)
                if info.keep_checkpoint or evaluator.stop_reason == "interrupted":  # the file remains
                    results.results[-1].checkpoint = _checkpoint_reference(evaluator._store, self.checkpoint_path)
            finally:
                evaluator.close()
            if evaluator.stop_reason != "interrupted":
                dataset._score_test(results, info.seed)
            if dispatcher is not None:
                dispatcher.on_experiment_end(event, results.results[-1])
            # An interrupted job saves no result: a result marks the job done.
            if evaluator.stop_reason == "interrupted":
                raise KeyboardInterrupt(f"The job was interrupted; its checkpoint is kept at {self.checkpoint_path}.")
            self._save_result(results)

    def extend(
        self,
        max_evaluations: int | None = None,
        success_threshold: float | None = None,
        callbacks: Callback | list[Callback] | None = None,
    ) -> None:
        """Continue the job's run with new limits and save the result.

        The run, done or not, continues from the job's checkpoint as in
        [extend_run][SRToolkit.dataset.dataset.Dataset.extend_run], on the dataset with the job's
        noise and after adapting, both as in
        [run][SRToolkit.experiments.experiment_grid.ExperimentJob.run]. The new result replaces
        the old one. A done job keeps its old result, and its status ``"done"``, until the
        extension finishes; ``run`` on such a job does nothing. An interrupt keeps the checkpoint and
        raises ``KeyboardInterrupt``.

        Args:
            max_evaluations: As for ``extend_run``.
            success_threshold: As for ``extend_run``.
            callbacks: As for ``extend_run``. The job's own callbacks are not used: give new ones,
                e.g. a ``TimeLimitCallback`` to keep a time limit.

        Raises:
            KeyboardInterrupt: If the run was stopped by Ctrl-C or SIGTERM.
            RuntimeError: If another process is running the job.
            ValueError: If the job has no checkpoint (it was never started, or it is done and its
                checkpoint was not kept, so rerun it instead), or as for ``extend_run``.

        See Also:
            - [extend_run][SRToolkit.dataset.dataset.Dataset.extend_run]: the same for a run
              outside a grid.
        """
        info = self.info
        if not os.path.exists(self.checkpoint_path):
            if self._is_done():
                raise ValueError(
                    f"[ExperimentJob] {self.result_path} has no checkpoint to extend (keep_checkpoint was off); "
                    "rerun the job instead."
                )
            raise ValueError("[ExperimentJob] The job was never started, so there is nothing to extend; run it.")
        with self._locked() as valid:
            if not valid:
                raise RuntimeError("[ExperimentJob] The job just finished in another process; extend it again.")
            dataset, approach = self._dataset_and_approach()
            results = dataset.extend_run(
                approach,
                self.checkpoint_path,
                max_evaluations=max_evaluations,
                success_threshold=success_threshold,
                callbacks=callbacks,
                top_k=info.top_k,
                keep_all_models=info.keep_all_models,
                snapshot_interval=info.snapshot_interval,
                adaptation_path=info.adapted_state_path,
            )
            if results.results[-1].stop_reason == "interrupted":
                raise KeyboardInterrupt(f"The job was interrupted; its checkpoint is kept at {self.checkpoint_path}.")
            self._save_result(results, already_compacted=True)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[bool]:
        # Hold the job's lock while the body runs. Yields False if a process that finished the job
        # deleted the lock file after this one opened it; warns and runs unlocked where files cannot
        # be locked.
        lock_path = os.path.abspath(self._lock_path)
        with open(lock_path, "a") if fcntl is not None else contextlib.nullcontext() as lock:
            try:
                if fcntl is None or lock is None:
                    raise OSError("no fcntl")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    f"[ExperimentJob] The job is running in another process (it holds {lock_path})."
                ) from None
            except OSError:
                warnings.warn(
                    "[ExperimentJob] Files cannot be locked here, so the same job could run in two processes at once.",
                    UserWarning,
                )
            else:
                if not os.path.exists(lock_path) or os.stat(lock_path).st_ino != os.fstat(lock.fileno()).st_ino:
                    yield False
                    return
                _held_locks.add(lock_path)
            try:
                yield True
            finally:
                _held_locks.discard(lock_path)

    def _condition_name(self) -> str:
        return _condition_name(self.dataset_name, self.info.noise_level, self.info.noise_kind)

    def _dataset_and_approach(self) -> tuple[Dataset, Approach]:
        # The job's dataset, with the info's noise, and approach; the constructor sets exactly one
        # of the instance and the dict of each.
        if self._dataset_instance is not None:
            dataset = self._dataset_instance
        else:
            assert self._dataset_dict is not None
            dataset = Dataset.from_dict(self._dataset_dict)
        if self.info.noise_level != 0:
            dataset = dataset.with_noise(
                self.info.noise_level, kind=self.info.noise_kind, seed=self.info.seed, dataset_name=self.dataset_name
            )
        if self._approach_instance is not None:
            approach = self._approach_instance
        else:
            assert self._approach_dict is not None
            approach = Approach.from_dict(self._approach_dict)
        return dataset, approach

    def _save_result(self, results: Results, already_compacted: bool = False) -> None:
        # Save the result, then delete (or compact, unless already compacted) the checkpoint and
        # delete the lock file: a result marks the job done. The lock file goes only once the result
        # exists, so a process that opened it just before sees the result after taking the lock and
        # does nothing.
        if not self.info.keep_checkpoint:
            results.results[-1].checkpoint = None
        results.save(self.result_path)
        if self.info.keep_checkpoint:
            if not already_compacted:
                _compact_checkpoint(self.checkpoint_path)
        else:
            _remove_checkpoint(self.checkpoint_path)
        if os.path.exists(self._lock_path):
            os.remove(self._lock_path)

    def __repr__(self) -> str:
        """Return the job's dataset, approach, seed, noise (if any) and status."""
        noise = "" if self.info.noise_level == 0 else f", noise=({self.info.noise_level!r}, {self.info.noise_kind!r})"
        return (
            f"ExperimentJob(dataset={self.dataset_name!r}, approach={self.approach_name!r}, "
            f"seed={self.seed}{noise}, status={self.status!r})"
        )


class ExperimentGrid:
    """A grid of symbolic regression experiments: datasets × noise conditions × approaches × seeds.

    Each experiment is an [ExperimentJob][SRToolkit.experiments.experiment_grid.ExperimentJob]
    that runs one approach on one dataset with one seed and saves its result to
    ``results_dir/{dataset}/{approach}/exp_{seed}.json`` (``{dataset}_{kind}{level}`` in place of
    ``{dataset}`` with noise). Run the jobs locally with
    [create_jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.create_jobs] or on a
    cluster with [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands]
    (see [experiment_grid][SRToolkit.experiments.experiment_grid] for the workflow). Every
    (dataset, approach) pair runs with the same seeds ``initial_seed``, ...,
    ``initial_seed + num_experiments - 1``, so approaches are compared on equal terms.

    With noise, each dataset runs under several noise conditions: once without noise (if
    ``noise_levels`` contains ``0``) and once for each pair of a kind from ``noise_kinds`` and a
    nonzero level. For example, ``noise_levels=[0, 0.01, 0.1]`` with
    ``noise_kinds=["gaussian", "laplace"]`` gives five conditions: no noise, gaussian 0.01,
    gaussian 0.1, laplace 0.01 and laplace 0.1. Each job draws its own noise, seeded by its seed
    (see [experiment_grid][SRToolkit.experiments.experiment_grid]).

    Args:
        datasets: A [Dataset][SRToolkit.dataset.dataset.Dataset], a
            [Benchmark][SRToolkit.dataset.benchmark.Benchmark] (all its datasets), or a list of
            either.
        approaches: An [Approach][SRToolkit.approaches.approach.Approach] or a list of them.
        num_experiments: Number of experiments (seeds) per (dataset, approach) pair.
        results_dir: Directory of the results and ``grid.json``; a relative path is made
            absolute.
        initial_seed: Seed of the first experiment of each pair. Default ``0``.
        top_k: Number of top-ranked expressions kept in each result. Default ``20``.
        adapted_states: ``{approach_name: {dataset_name: path}}`` of state files for
            ``"once"``-scoped approaches; relative paths are made absolute. A listed pair loads its
            state, or adapts and saves it; an unlisted pair adapts on every run without saving.
        callbacks: A [Callback][SRToolkit.evaluation.callbacks.Callback] or a list of them for
            every job; each job gets fresh instances. They are saved in ``grid.json``, so the
            ``run_job`` commands of ``save_commands`` use them too.
        keep_all_models: As in
            [ExperimentInfo][SRToolkit.experiments.experiment_grid.ExperimentInfo], for every job;
            ``False`` keeps result files small for long runs. Default ``True``.
        keep_checkpoint: As in ``ExperimentInfo``, for every job. Default ``False``.
        snapshot_interval: As in ``ExperimentInfo``, for every job; positive or ``None``. Default
            ``300.0``.
        noise_levels: Noise levels: the noise's standard deviation relative to that of ``y``
            (see [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]); finite and
            ``>= 0``, ``0`` for none. ``None``: ``[0]``, no noise.
        noise_kinds: Noise kinds used with the levels above ``0``: ``"gaussian"``,
            ``"uniform"``, ``"laplace"`` or ``"srbench"``. ``None``: ``["gaussian"]``.

    Raises:
        ValueError: If ``num_experiments < 1``, ``keep_all_models`` is ``False`` and
            ``top_k < 1``, ``snapshot_interval`` is neither positive nor ``None``, two datasets or
            two approaches share a name, a dataset has no ``benchmark`` or ``version``, the data
            cache holds other data under a dataset's name (see
            [Dataset.to_dict][SRToolkit.dataset.dataset.Dataset.to_dict]), a noise level or kind
            is invalid, or a level is above ``0`` and a dataset cannot get noise (see
            [add_dataset][SRToolkit.experiments.experiment_grid.ExperimentGrid.add_dataset]).
        TypeError: If an element of ``datasets`` is neither a ``Dataset`` nor a ``Benchmark``, or
            a noise level is not a real number.

    Attributes:
        noise_levels: The noise levels as floats, duplicates dropped, in the given order. In a
            result folder ``{dataset}_{kind}{level}`` a level is written as Python's ``repr`` of
            the float, e.g. ``NG-1_gaussian0.01``, ``NG-1_laplace1e-05``, ``NG-1_gaussian1.0``.
        noise_kinds: The noise kinds, duplicates dropped, in the given order.

    Examples:
        >>> from SRToolkit.approaches import ProGED
        >>> from SRToolkit.dataset import Nguyen
        >>> grid = ExperimentGrid(Nguyen(), ProGED(), num_experiments=3, results_dir="runs")  # doctest: +SKIP
        >>> for job in grid.create_jobs():  # doctest: +SKIP
        ...     job.run()
        >>> results = grid.load_results("NG-1", "ProGED")  # doctest: +SKIP
    """

    def __init__(
        self,
        datasets: Dataset | list[Dataset | Benchmark] | Benchmark,
        approaches: Approach | list[Approach],
        num_experiments: int,
        results_dir: str,
        initial_seed: int = 0,
        top_k: int = 20,
        adapted_states: dict[str, dict[str, str]] | None = None,
        callbacks: Callback | list[Callback] | None = None,
        keep_all_models: bool = True,
        keep_checkpoint: bool = False,
        snapshot_interval: float | None = 300.0,
        noise_levels: Sequence[float] | None = None,
        noise_kinds: Sequence[str] | None = None,
    ) -> None:
        _check_grid_settings("ExperimentGrid", num_experiments, top_k, keep_all_models, snapshot_interval)
        self.noise_levels, self.noise_kinds = _check_noise_axes(
            "ExperimentGrid",
            [0.0] if noise_levels is None else noise_levels,
            ["gaussian"] if noise_kinds is None else noise_kinds,
        )
        self.keep_all_models = keep_all_models
        self.keep_checkpoint = keep_checkpoint
        self.snapshot_interval = snapshot_interval
        self.num_experiments = num_experiments
        self.results_dir = os.path.abspath(results_dir)
        self.initial_seed = initial_seed
        self.top_k = top_k
        self._adapted_states: dict[str, dict[str, str]] = {
            approach: {dataset: os.path.abspath(path) for dataset, path in paths.items()}
            for approach, paths in (adapted_states or {}).items()
        }

        if callbacks is None:
            self.callback_configs: list[dict] | None = None
        elif isinstance(callbacks, list):
            self.callback_configs = [cb.to_dict() for cb in callbacks]
        else:
            self.callback_configs = [callbacks.to_dict()]

        # Build approach configs (plain serialisable dicts, no instance caching)
        self.approach_configs: list[dict] = []
        if isinstance(approaches, Approach):
            approaches = [approaches]
        for approach in approaches:
            self.add_approach(approach)

        # Serialise all datasets eagerly into config dicts (no arrays embedded)
        self.datasets: dict[str, dict] = dict()
        if isinstance(datasets, list):
            for ds in datasets:
                self.add_dataset(ds)
        else:
            self.add_dataset(datasets)

    def add_approach(self, approach: Approach) -> None:
        """Add an approach to the grid, e.g. to extend a loaded grid.

        ``grid.json`` is updated only by
        [save][SRToolkit.experiments.experiment_grid.ExperimentGrid.save] or
        [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands].

        Args:
            approach: The [Approach][SRToolkit.approaches.approach.Approach] to add.

        Raises:
            ValueError: If an approach with the same name is already in the grid, or its
                ``adaptation_scope`` is not ``"never"``, ``"once"`` or ``"experiment"``.
        """
        _check_adaptation_scope(approach)
        cfg = approach.to_dict()
        cfg["adaptation_scope"] = approach.adaptation_scope
        name = cfg["name"]
        if any(c["name"] == name for c in self.approach_configs):
            raise ValueError(
                f"[ExperimentGrid] Duplicate approach name '{name}'. "
                f"Rename one of the approaches before adding it (e.g. pass a different name to its constructor)."
            )
        self.approach_configs.append(cfg)

    def add_dataset(self, dataset: Dataset | Benchmark) -> None:
        """Add a dataset, or every dataset in a benchmark, to the grid, e.g. to extend a loaded grid.

        ``grid.json`` is updated only by
        [save][SRToolkit.experiments.experiment_grid.ExperimentGrid.save] or
        [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands].

        Args:
            dataset: A [Dataset][SRToolkit.dataset.dataset.Dataset] or a
                [Benchmark][SRToolkit.dataset.benchmark.Benchmark] (all its datasets).

        Raises:
            ValueError: If a dataset with the same name is already in the grid, a dataset has no
                ``benchmark`` or ``version``, the data cache holds other data under a dataset's
                name (see [Dataset.to_dict][SRToolkit.dataset.dataset.Dataset.to_dict]), or the grid
                has a noise level above ``0`` and a dataset's ranking does not use ``y`` (e.g.
                ``"bed"``) or the dataset already has noise (``dataset_metadata["noise"]``).
                Nothing is added then.
            TypeError: If ``dataset`` is neither a ``Dataset`` nor a ``Benchmark``.
        """
        if isinstance(dataset, Benchmark):
            named = [(name, dataset.create_dataset(name)) for name in dataset.list_datasets(verbose=False)]
        elif isinstance(dataset, Dataset):
            named = [(dataset.dataset_name, dataset)]
        else:
            raise TypeError(f"[ExperimentGrid] datasets must be a Dataset or Benchmark, got {type(dataset).__name__}.")
        noisy = any(level != 0 for level in self.noise_levels)
        for name, ds in named:
            if name in self.datasets:
                raise ValueError(
                    f"[ExperimentGrid] Duplicate dataset name '{name}'. "
                    f"Rename one of the datasets before passing it to ExperimentGrid "
                    f"(e.g. set ds.dataset_name = 'new_name')."
                )
            if noisy and not build_ranking(ds.ranking_function).needs_targets:
                raise ValueError(
                    f"[ExperimentGrid] Dataset '{name}' has ranking '{ds.ranking_function}', which does not use y, "
                    "so the grid's noise levels would change nothing for it."
                )
            if noisy and "noise" in (ds.dataset_metadata or {}):
                raise ValueError(
                    f"[ExperimentGrid] Dataset '{name}' already has noise, and the grid would add more; "
                    "add the clean dataset instead."
                )
        # Serialise all of them before adding any, so a failing dataset adds nothing.
        self.datasets.update({name: ds.to_dict() for name, ds in named})

    def materialize_data(self) -> None:
        """Fetch every dataset's data into the local cache, so parallel workers only read it.

        [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands] calls
        this by default.

        Raises:
            FileNotFoundError: If a dataset without a ``data_source`` has no data in the local
                cache.
        """
        for dataset_name in self.datasets:
            Dataset.from_dict(self.datasets[dataset_name])

    def _pairs_needing_adaptation(self) -> "list[tuple[str, str]]":
        # The (approach_name, dataset_name) pairs of "once" approaches whose state path is listed in
        # adapted_states but missing. Of pairs sharing a path only the first, with a warning.
        pairs: "list[tuple[str, str]]" = []
        seen_paths: dict[str, "tuple[str, str]"] = {}
        conflicts: "list[str]" = []
        for approach_config in self.approach_configs:
            if approach_config.get("adaptation_scope", "never") != "once":
                continue
            approach_name = approach_config["name"]
            for dataset_name, state_path in self._adapted_states.get(approach_name, {}).items():
                if os.path.exists(state_path):
                    continue
                if state_path in seen_paths:
                    kept_approach, kept_dataset = seen_paths[state_path]
                    conflicts.append(
                        f"  - {state_path!r}: ({approach_name!r}, {dataset_name!r}) reuses the "
                        f"state adapted for ({kept_approach!r}, {kept_dataset!r})"
                    )
                    continue
                seen_paths[state_path] = (approach_name, dataset_name)
                pairs.append((approach_name, dataset_name))
        if conflicts:
            warnings.warn(
                "[ExperimentGrid] Some datasets share an adapted-state path, so each such path is "
                "adapted only once — on the first dataset listed for it — and the rest reuse that "
                "state. This is the intended setup for approaches whose adaptation depends only on what "
                "those datasets share (e.g. EDHiE with the same symbol library, reference grammar and "
                "required constraints):\n" + "\n".join(conflicts) + "\n"
                "If adaptation should instead differ per dataset, give each dataset a distinct "
                "'state_path' in the 'adapted_states' mapping.",
                stacklevel=2,
            )
        return pairs

    def adapt_one(self, approach_name: str, dataset_name: str, force: bool = False) -> None:
        """Adapt one (approach, dataset) pair and save its state.

        The ``adapt`` commands of
        [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands] call it,
        one pair per line, so pairs can adapt in parallel. Does nothing if the approach is not
        ``"once"``-scoped, the pair has no state path in ``adapted_states``, or its state file
        exists (unless ``force``).

        Args:
            approach_name: Name of an approach in this grid.
            dataset_name: Name of a dataset in this grid.
            force: Adapt again and overwrite an existing state file. Default ``False``.

        Raises:
            KeyError: If ``approach_name`` or ``dataset_name`` is not in the grid.

        See Also:
            - [adapt_if_missing][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_if_missing]:
              every missing pair at once.
        """
        dataset_config, approach_config = self._configs(dataset_name, approach_name)
        if approach_config.get("adaptation_scope", "never") != "once":
            return
        state_path = self._adapted_states.get(approach_name, {}).get(dataset_name)
        if state_path is None or (os.path.exists(state_path) and not force):
            return
        dataset = Dataset.from_dict(dataset_config)
        approach = Approach.from_dict(approach_config)
        dataset.adapt_or_load(approach, state_path, force=True)

    def adapt_if_missing(self) -> None:
        """Adapt, in this process, every ``"once"``-scoped pair whose state file is missing.

        Call it before running the jobs of
        [create_jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.create_jobs] in
        parallel; [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands]
        writes the same work as parallel commands instead.

        See Also:
            - [adapt_one][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_one]: one
              pair, so pairs can adapt in parallel.
        """
        for approach_name, dataset_name in self._pairs_needing_adaptation():
            self.adapt_one(approach_name, dataset_name)

    def _configs(self, dataset_name: str, approach_name: str) -> tuple[dict, dict]:
        # The configs of a named dataset and approach; KeyError names the unknown one.
        if dataset_name not in self.datasets:
            raise KeyError(f"[ExperimentGrid] No dataset named {dataset_name!r} in this grid.")
        for config in self.approach_configs:
            if config["name"] == approach_name:
                return self.datasets[dataset_name], config
        raise KeyError(f"[ExperimentGrid] No approach named {approach_name!r} in this grid.")

    def _conditions(self) -> list[tuple[float, str]]:
        # The (level, kind) noise conditions: level 0 once (its kind is unused), then each kind
        # with each other level.
        zero = [(0.0, self.noise_kinds[0])] if 0 in self.noise_levels else []
        return zero + [(level, kind) for kind in self.noise_kinds for level in self.noise_levels if level != 0]

    def build_job(
        self,
        dataset_name: str,
        approach_name: str,
        seed: int,
        noise_level: float = 0.0,
        noise_kind: str = "gaussian",
    ) -> ExperimentJob:
        """Return the job of one (dataset, noise condition, approach, seed).

        This is how a ``run_job`` command rebuilds its job from ``grid.json``.

        Args:
            dataset_name: Name of a dataset in this grid.
            approach_name: Name of an approach in this grid.
            seed: Random seed of the run, one of the grid's seeds ``initial_seed``, ...,
                ``initial_seed + num_experiments - 1``.
            noise_level: One of the grid's ``noise_levels``. Default ``0.0``: no noise.
            noise_kind: One of the grid's ``noise_kinds``; ignored (and not checked) when
                ``noise_level`` is ``0``. Default ``"gaussian"``.

        Returns:
            The [ExperimentJob][SRToolkit.experiments.experiment_grid.ExperimentJob], with its
            result at ``results_dir/{dataset_name}/{approach_name}/exp_{seed}.json``, or under
            ``{dataset_name}_{noise_kind}{noise_level}`` with noise.

        Raises:
            KeyError: If ``dataset_name`` or ``approach_name`` is not in the grid.
            ValueError: If ``seed``, ``noise_level`` or ``noise_kind`` is not one of the grid's.
        """
        dataset_dict, approach_config = self._configs(dataset_name, approach_name)
        if not self.initial_seed <= seed < self.initial_seed + self.num_experiments:
            raise ValueError(
                f"[ExperimentGrid] seed {seed} is not one of the grid's seeds "
                f"{self.initial_seed}..{self.initial_seed + self.num_experiments - 1}."
            )
        if noise_level not in self.noise_levels or (noise_level != 0 and noise_kind not in self.noise_kinds):
            raise ValueError(
                f"[ExperimentGrid] noise ({noise_level!r}, {noise_kind!r}) is not one of the grid's: levels "
                f"{self.noise_levels}, kinds {self.noise_kinds}."
            )
        folder = _condition_name(dataset_name, float(noise_level), noise_kind)
        info = ExperimentInfo(
            seed=seed,
            result_path=os.path.join(self.results_dir, folder, approach_name, f"exp_{seed}.json"),
            top_k=self.top_k,
            adapted_state_path=self._adapted_states.get(approach_name, {}).get(dataset_name),
            keep_all_models=self.keep_all_models,
            keep_checkpoint=self.keep_checkpoint,
            snapshot_interval=self.snapshot_interval,
            noise_level=float(noise_level),
            noise_kind=noise_kind if noise_level != 0 else "gaussian",
        )
        return ExperimentJob(dataset=dataset_dict, approach=approach_config, info=info, callbacks=self.callback_configs)

    def create_jobs(self, skip_completed: bool = True) -> list[ExperimentJob]:
        """Return the grid's jobs, one per (dataset, noise condition, approach, seed).

        Neither adapts nor loads data: to run the jobs in parallel, call
        [adapt_if_missing][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_if_missing]
        and [materialize_data][SRToolkit.experiments.experiment_grid.ExperimentGrid.materialize_data]
        first.

        Args:
            skip_completed: If ``True`` (default), leave out done and running jobs (see
                [status][SRToolkit.experiments.experiment_grid.ExperimentJob.status]); running an
                interrupted or crashed job resumes it. ``False``: every job; running a done one
                does nothing unless ``rerun=True``.

        Returns:
            The [ExperimentJob][SRToolkit.experiments.experiment_grid.ExperimentJob]-s, grouped by
            approach, then by dataset, then by noise condition, in seed order.

        See Also:
            - [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands]:
              the same jobs as commands for a cluster.
        """
        jobs: list[ExperimentJob] = []
        for approach_config in self.approach_configs:
            for dataset_name in self.datasets:
                for level, kind in self._conditions():
                    for i in range(self.num_experiments):
                        job = self.build_job(dataset_name, approach_config["name"], self.initial_seed + i, level, kind)
                        if skip_completed and job.status in ("done", "running"):
                            continue
                        jobs.append(job)
        return jobs

    def save_commands(
        self,
        path: str,
        python_executable: str = "python",
        skip_completed: bool = True,
        materialize_data: bool = True,
    ) -> str | None:
        """Write the grid's jobs as shell commands for a cluster, one per line.

        Saves the grid to ``results_dir/grid.json`` first (see
        [save][SRToolkit.experiments.experiment_grid.ExperimentGrid.save]); the commands
        read it. The lines of a file are independent and can run in parallel. **If a prepare file
        is written, run it to completion before the commands file.**

        - ``path``: one ``run_job`` line per job that
          [create_jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.create_jobs] returns
          with the same ``skip_completed``::

              python -m SRToolkit.experiments run_job --grid /path/grid.json --dataset NG-1 --approach ProGED --seed 0

          with ``--noise LEVEL --noise-kind KIND`` added for a job with noise.

        - ``prepare_<name of path>`` next to it, only if some ``"once"``-scoped approaches still
          need their adapted state: one ``adapt`` line per (approach, dataset) pair::

              python -m SRToolkit.experiments adapt --grid /path/grid.json --dataset NG-1 --approach ProGED

        Args:
            path: Path of the commands file; missing parent directories are created.
            python_executable: Python executable used in the commands. Default ``"python"``.
            skip_completed: If ``True`` (default), leave out done and running jobs. ``False``:
                every job, with ``--rerun`` on the done ones, so running the file reruns them.
            materialize_data: If ``True`` (default), first fetch every dataset's data into the
                cache on this machine (see
                [materialize_data][SRToolkit.experiments.experiment_grid.ExperimentGrid.materialize_data]),
                so workers without network access only read it.

        Returns:
            The path of the prepare file if one was written, otherwise ``None``. If every job is
            skipped, the commands file holds only its comment header.

        See Also:
            - [create_jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.create_jobs]: run
              the jobs in this process.
        """
        self.save()
        if materialize_data:
            self.materialize_data()
        grid_path = shlex.quote(os.path.join(self.results_dir, "grid.json"))

        prepare_path: str | None = None
        prepare_pairs = self._pairs_needing_adaptation()
        if prepare_pairs:
            abs_path = os.path.abspath(path)
            prepare_path = os.path.join(os.path.dirname(abs_path), "prepare_" + os.path.basename(abs_path))
            prepare_lines = [
                "# Adaptation prerequisites — run ALL of these to completion before the experiment commands.",
                "# Lines are independent and may run in parallel.",
            ]
            prepare_lines += [
                f"{python_executable} -m SRToolkit.experiments adapt "
                f"--grid {grid_path} "
                f"--dataset {shlex.quote(dataset_name)} "
                f"--approach {shlex.quote(approach_name)}"
                for approach_name, dataset_name in prepare_pairs
            ]

        header = [f"# results_dir: {self.results_dir}"]
        if prepare_path is not None:
            header.append(f"# Run '{os.path.basename(prepare_path)}' to completion FIRST, then these commands.")
        lines = list(header)
        for job in self.create_jobs(skip_completed):
            lines.append(
                f"{python_executable} -m SRToolkit.experiments run_job "
                f"--grid {grid_path} "
                f"--dataset {shlex.quote(job.dataset_name)} "
                f"--approach {shlex.quote(job.approach_name)} "
                f"--seed {job.seed}"
                + (
                    f" --noise {job.info.noise_level!r} --noise-kind {job.info.noise_kind}"
                    if job.info.noise_level
                    else ""
                )
                + (" --rerun" if not skip_completed and job.status == "done" else "")
            )

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        if prepare_path is not None:
            with open(prepare_path, "w") as f:
                f.write("\n".join(prepare_lines) + "\n")
        return prepare_path

    def progress(self) -> None:
        """Print a dataset × approach progress table to stdout.

        A grid with noise has one row per dataset and noise condition, named as its result folder
        (e.g. ``NG-1_gaussian0.01``). Each cell shows ``done/total`` for that row and approach (see
        [status][SRToolkit.experiments.experiment_grid.ExperimentJob.status]). If any job is
        running, interrupted or crashed, a blank line follows, then their counts (zero counts left
        out) and one line per interrupted or crashed job, named by its row, in table order;
        running these again resumes them.

        Example output::

            Dataset              ProGED   EDHiE
            -----------------------------------
            NG-1                    5/5     3/5
            NG-1_gaussian0.01       2/5     0/5

            running 2, crashed 1
            crashed      NG-1_gaussian0.01 / ProGED / seed 3
        """
        approach_names = [cfg["name"] for cfg in self.approach_configs]
        statuses = {}
        for name in self.datasets:
            for level, kind in self._conditions():
                for approach_name in approach_names:
                    for seed in range(self.initial_seed, self.initial_seed + self.num_experiments):
                        job = self.build_job(name, approach_name, seed, level, kind)
                        statuses[_condition_name(name, level, kind), approach_name, seed] = job.status
        dataset_names = list(dict.fromkeys(row for row, _, _ in statuses))

        total_str = str(self.num_experiments)
        ds_w = max(len(n) for n in dataset_names + ["Dataset"]) + 2
        col_w = max(len(n) for n in approach_names + [f"{total_str}/{total_str}"]) + 2

        header = f"{'Dataset':<{ds_w}}" + "".join(f"{ap:>{col_w}}" for ap in approach_names)
        separator = "-" * ds_w + "".join("-" * col_w for _ in approach_names)
        print(header)
        print(separator)

        done = Counter((ds, ap) for (ds, ap, _), status in statuses.items() if status == "done")
        for dataset_name in dataset_names:
            row = f"{dataset_name:<{ds_w}}"
            for approach_name in approach_names:
                row += f"{done[dataset_name, approach_name]}/{self.num_experiments}".rjust(col_w)
            print(row)

        counts: Counter[str] = Counter(statuses.values())
        unfinished = [f"{name} {counts[name]}" for name in ("running", "interrupted", "crashed") if counts[name]]
        if unfinished:
            print()
            print(", ".join(unfinished))
            for (dataset_name, approach_name, seed), status in statuses.items():
                if status in ("interrupted", "crashed"):
                    print(f"{status:<13}{dataset_name} / {approach_name} / seed {seed}")

    def load_results(
        self, dataset_name: str, approach_name: str, noise_level: float = 0.0, noise_kind: str = "gaussian"
    ) -> Results:
        """Load and merge the done experiments of a (dataset, approach) pair under one noise condition.

        Args:
            dataset_name: Name of the dataset.
            approach_name: Name of the approach.
            noise_level: As for
                [build_job][SRToolkit.experiments.experiment_grid.ExperimentGrid.build_job].
            noise_kind: As for ``build_job``.

        Returns:
            [Results][SRToolkit.evaluation.results.Results] with one
            [EvalResult][SRToolkit.utils.types.EvalResult] per done experiment; empty if none.

        Raises:
            KeyError: If ``dataset_name`` or ``approach_name`` is not in the grid.
            ValueError: If the noise condition is not one of the grid's.

        See Also:
            - [Results][SRToolkit.evaluation.results.Results]: compare and summarise the runs.
        """
        merged = Results()
        for seed in range(self.initial_seed, self.initial_seed + self.num_experiments):
            job = self.build_job(dataset_name, approach_name, seed, noise_level, noise_kind)
            if job._is_done():
                merged += Results.load(job.result_path)
        return merged

    def to_dict(self) -> dict:
        """Return the grid as a portable, JSON-safe recipe.

        The recipe includes the grid's callbacks but leaves out the machine-local ``results_dir``
        and ``adapted_states``; they are given when loading it with
        [from_dict][SRToolkit.experiments.experiment_grid.ExperimentGrid.from_dict]. It holds no
        data: a dataset without a ``data_source`` must already be in the recipient's cache, or be
        shared with [share.save][SRToolkit.share.save].

        Returns:
            The recipe, for ``json.dump`` or ``from_dict``.

        See Also:
            - [share.save][SRToolkit.share.save]: share a grid with its data and results.
        """
        from SRToolkit import __version__

        return {
            "format_version": 2,
            "type": "ExperimentGrid",
            "srtk_version": __version__,
            "num_experiments": self.num_experiments,
            "initial_seed": self.initial_seed,
            "top_k": self.top_k,
            "keep_all_models": self.keep_all_models,
            "keep_checkpoint": self.keep_checkpoint,
            "snapshot_interval": self.snapshot_interval,
            "noise_levels": self.noise_levels,
            "noise_kinds": self.noise_kinds,
            "datasets": {name: dict(cfg) for name, cfg in self.datasets.items()},
            "approaches": [dict(cfg) for cfg in self.approach_configs],
            "callbacks": ([dict(cfg) for cfg in self.callback_configs] if self.callback_configs is not None else None),
        }

    @classmethod
    def from_dict(
        cls,
        config: dict | str | Path,
        results_dir: str | None = None,
        adapted_states: dict[str, dict[str, str]] | None = None,
    ) -> "ExperimentGrid":
        """Rebuild a grid from a recipe dict or a JSON file.

        ``*_class`` paths of an installed ``.srtk`` bundle resolve automatically; a class that
        cannot be imported gives a warning here, and its jobs fail when they run. Load ``.zip``
        archives with [share.load][SRToolkit.share.load].

        Args:
            config: The output of
                [to_dict][SRToolkit.experiments.experiment_grid.ExperimentGrid.to_dict], or the path
                of a JSON file holding it, such as the ``grid.json`` written by
                [save][SRToolkit.experiments.experiment_grid.ExperimentGrid.save].
            results_dir: Directory of the results. Default: the directory of the file ``config``;
                required when ``config`` is a dict.
            adapted_states: As for
                [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]. ``None``:
                the paths stored in ``grid.json``, if any.

        Returns:
            The grid.

        Raises:
            ValueError: If ``config`` is not an ExperimentGrid recipe or has an unsupported
                ``format_version``, ``results_dir`` is missing for a dict, or a setting in it is
                invalid (as for [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]).
            TypeError: If a noise level in it is not a real number.

        See Also:
            - [save][SRToolkit.experiments.experiment_grid.ExperimentGrid.save]: write the
              ``grid.json`` this loads.
            - [share.load][SRToolkit.share.load]: load a shared archive.
        """
        default_results_dir: str | None = None
        if isinstance(config, (str, Path)):
            if str(config).endswith(".zip"):
                raise ValueError(
                    "[ExperimentGrid.from_dict] Received a '.zip' path. Load archives with SRToolkit.share.load(path)."
                )
            file_path = os.path.abspath(str(config))
            with open(file_path) as f:
                d = json.load(f)
            default_results_dir = os.path.dirname(file_path)
        else:
            d = dict(config)

        if d.get("type") != "ExperimentGrid":
            raise ValueError(
                f"[ExperimentGrid.from_dict] Config is not an ExperimentGrid recipe (type={d.get('type')!r})."
            )
        fmt = d.get("format_version")
        if fmt != 2:
            raise ValueError(f"[ExperimentGrid.from_dict] Unsupported format_version: {fmt!r}. Expected 2.")
        writer_version = d.get("srtk_version")
        if writer_version:
            try:  # best effort: never block loading on the version check
                from packaging.version import Version

                from SRToolkit import __version__

                if Version(__version__) < Version(writer_version):
                    warnings.warn(
                        f"[ExperimentGrid] This grid was written with SRToolkit {writer_version}, "
                        f"but {__version__} is installed. Loading may fail or behave unexpectedly.",
                        stacklevel=2,
                    )
            except Exception:
                pass

        resolved_results_dir = results_dir if results_dir is not None else default_results_dir
        if resolved_results_dir is None:
            raise ValueError(
                "[ExperimentGrid.from_dict] results_dir is required when loading from a dict "
                "(there is no file location to anchor it to)."
            )

        missing = [k for k in ("num_experiments", "initial_seed", "top_k", "datasets", "approaches") if k not in d]
        if missing:
            raise ValueError(f"[ExperimentGrid.from_dict] The recipe has no {', '.join(map(repr, missing))}.")
        grid = cls.__new__(cls)
        grid.num_experiments = d["num_experiments"]
        grid.results_dir = os.path.abspath(resolved_results_dir)
        grid.initial_seed = d["initial_seed"]
        grid.top_k = d["top_k"]
        grid.keep_all_models = d.get("keep_all_models", True)
        grid.keep_checkpoint = d.get("keep_checkpoint", False)
        grid.snapshot_interval = d.get("snapshot_interval", 300.0)
        _check_grid_settings(
            "ExperimentGrid.from_dict", grid.num_experiments, grid.top_k, grid.keep_all_models, grid.snapshot_interval
        )
        grid.noise_levels, grid.noise_kinds = _check_noise_axes(
            "ExperimentGrid.from_dict", d.get("noise_levels", [0.0]), d.get("noise_kinds", ["gaussian"])
        )
        states = adapted_states if adapted_states is not None else d.get("adapted_states", {})
        grid._adapted_states = {
            approach: {dataset: os.path.abspath(path) for dataset, path in paths.items()}
            for approach, paths in states.items()
        }
        grid.datasets = {name: _bind_or_warn(cfg) for name, cfg in d["datasets"].items()}
        grid.approach_configs = [_bind_or_warn(cfg) for cfg in d["approaches"]]
        callbacks = d.get("callbacks")
        grid.callback_configs = [_bind_or_warn(cfg) for cfg in callbacks] if callbacks is not None else None

        _warn_missing_class_deps(list(grid.datasets.values()) + grid.approach_configs + (grid.callback_configs or []))
        return grid

    def save(self) -> None:
        """Write the grid to ``results_dir/grid.json``, replacing an existing one.

        The file is the [to_dict][SRToolkit.experiments.experiment_grid.ExperimentGrid.to_dict]
        recipe plus this machine's ``adapted_states`` paths. To share a grid, use
        [share.save][SRToolkit.share.save].

        See Also:
            - [from_dict][SRToolkit.experiments.experiment_grid.ExperimentGrid.from_dict]: load it
              again.
        """
        os.makedirs(self.results_dir, exist_ok=True)
        payload = self.to_dict()
        if self._adapted_states:
            payload["adapted_states"] = self._adapted_states
        with open(os.path.join(self.results_dir, "grid.json"), "w") as f:
            json.dump(payload, f, indent=2)

    def __repr__(self) -> str:
        """Return the grid's size and ``results_dir``."""
        ds_count = len(self.datasets)
        ap_count = len(self.approach_configs)
        noise_count = len(self._conditions())
        total = ds_count * noise_count * ap_count * self.num_experiments
        noise = f"{noise_count} noise conditions × " if noise_count > 1 else ""
        return (
            f"ExperimentGrid({ds_count} datasets × {noise}{ap_count} approaches × "
            f"{self.num_experiments} experiments = {total} jobs, "
            f"results_dir={self.results_dir!r})"
        )
