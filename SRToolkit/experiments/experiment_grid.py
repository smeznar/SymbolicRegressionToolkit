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
    for job in grid.jobs(state="remaining"):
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
split stays clean, and all noise conditions of a dataset share its adapted states. Adding noise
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
job's run with new limits (e.g. a larger budget); a done job can be extended only
if its checkpoint was kept, and stays done with its old result until the extension finishes. The
grid and ``grid.json`` keep the limits the grid was created with. Reading a running job's
checkpoint from another node over a network filesystem is not guaranteed to work.

**Adapted states.** ``adapted_states`` lists the state files of ``"once"``-scoped approaches (e.g.
trained models) and which runs use each, as
[AdaptedState][SRToolkit.experiments.experiment_grid.AdaptedState]s. Runs may share a state if what the
approach adapts to is the same for them, e.g. the symbol library for EDHiE. If all seeds share one, the
spread over the seeds does not include that of the adaptation. One HVAE for every two seeds::

    adapted_states=[
        AdaptedState(f"runs/hvae_{seed}.pt", approach="EDHiE", seed=[seed, seed + 1]) for seed in (0, 2, 4)
    ]
"""

import contextlib
import dataclasses
import itertools
import json
import numbers
import os
import re
import shlex
import shutil
import sqlite3
import warnings
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

try:
    import fcntl
except ImportError:  # e.g. Windows: jobs are not locked
    fcntl = None  # type: ignore[assignment]

from SRToolkit.approaches.approach import Approach, _check_adaptation_scope, _check_step_budget
from SRToolkit.bundle._relocate import _auto_bind, _class_refs, _import_class
from SRToolkit.dataset.benchmark import Benchmark
from SRToolkit.dataset.data_source import _check_noise
from SRToolkit.dataset.dataset import Dataset
from SRToolkit.evaluation.callbacks import (
    Callback,
    CallbackDispatcher,
    ExperimentEvent,
    _upgrade_callback_config,
)
from SRToolkit.evaluation.model_store import (
    ModelStore,
    _checkpoint_reference,
    _compact_checkpoint,
    _remove_checkpoint,
    _run_finished,
)
from SRToolkit.evaluation.ranking import build_ranking
from SRToolkit.evaluation.results import Results
from SRToolkit.utils.serialization import from_json_safe
from SRToolkit.utils.types import Budget

# Lock files this process holds. status() must not open them: on NFS, flock is emulated by fcntl
# locks, and closing any descriptor of a file drops all of this process's locks on it.
_held_locks: set[str] = set()

# The job states, and the groups of them, a state filter accepts.
_JOB_STATES: dict[str, tuple[str, ...]] = {
    **{s: (s,) for s in ("done", "running", "not started", "interrupted", "crashed")},
    "unfinished": ("interrupted", "crashed"),
    "remaining": ("not started", "interrupted", "crashed"),
}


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


def _check_scopes(where: str, dataset: Dataset, keep_all_models: bool) -> None:
    # After a run, a refit or test score of all its models needs them in the result.
    if keep_all_models:
        return
    refit, holdout = dataset.settings.refit, dataset.settings.holdout
    for name, used in (
        ("refit", refit.enabled and "all" in refit.scope and dataset.y is not None),
        ("holdout", holdout.enabled and "all" in holdout.scope and dataset.test is not None),
    ):
        if used:
            raise ValueError(
                f"[{where}] The settings of dataset '{dataset.dataset_name}' have {name}.scope 'all', which needs "
                "keep_all_models=True."
            )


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
    # The dataset's name under a noise condition: its result folder.
    return dataset_name if noise_level == 0 else f"{dataset_name}_{noise_kind}{noise_level!r}"


def _short_names(datasets: Iterable[str]) -> dict[str, str]:
    # Each dataset's name without the data hash at its end, or whole if another dataset's would be the same.
    short = {name: re.sub(r"(?<=.)_[0-9a-f]{8}$", "", name) for name in datasets}
    counts = Counter(short.values())
    return {name: s if counts[s] == 1 else name for name, s in short.items()}


def _job_states(state: str | Sequence[str] | None) -> set[str] | None:
    # The job states a state filter of ExperimentGrid.jobs names; None for no filter.
    if state is None:
        return None
    states: set[str] = set()
    for name in [state] if isinstance(state, str) else state:
        if name not in _JOB_STATES:
            raise ValueError(f"[ExperimentGrid] Unknown job state {name!r}; expected one of {list(_JOB_STATES)}.")
        states.update(_JOB_STATES[name])
    return states


def _duration(seconds: float) -> str:
    # E.g. "45s", "4m05s" or "2h07m".
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s" if minutes else f"{secs}s"


def _aligned(rows: list[list[str]], right_from: int) -> list[str]:
    # The rows as lines of columns two spaces apart; columns from index right_from on are right-aligned.
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return [
        "  ".join(text.rjust(w) if i >= right_from else text.ljust(w) for i, (text, w) in enumerate(zip(row, widths)))
        for row in rows
    ]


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
class AdaptedState:
    """The file of one adapted state and the runs of an ``ExperimentGrid`` that use it.

    ``approach``, ``dataset`` and ``seed`` each take one value or a list of them; ``None`` (default)
    selects all. Only runs of ``"once"``-scoped approaches (see
    [adaptation_scope][SRToolkit.approaches.approach.Approach.adaptation_scope]) use a state. The grid
    loads the file if it exists, whatever it was adapted for; otherwise it adapts and saves it, always
    with the first seed selected here, in the order given (or the grid's).
    [adapt_if_missing][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_if_missing] and the
    prepare file of [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands]
    adapt on the first dataset selected here, a job run without them on its own dataset.

    Noise cannot be selected, since approaches adapt without seeing ``y``.

    Attributes:
        path: Path of the state file.
        approach: Approaches that use the state, by name. Several can share it only if they can load
            each other's states.
        dataset: Datasets whose runs use the state, by their full names in the grid.
        seed: Seeds of the runs that use the state; seeds that are not in the grid are ignored.

    See Also:
        - [ExperimentGrid.adapt_if_missing][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_if_missing]:
          adapt the missing states before running the jobs.

    Examples:
        >>> AdaptedState("hvae.pt", approach="EDHiE", seed=[1, 2])
        AdaptedState(path='hvae.pt', approach=['EDHiE'], dataset=None, seed=[1, 2])
    """

    path: str
    approach: str | Sequence[str] | None = None
    dataset: str | Sequence[str] | None = None
    seed: int | Sequence[int] | None = None

    def __post_init__(self) -> None:
        self.path = os.fspath(self.path)
        for name in ("approach", "dataset", "seed"):
            value = getattr(self, name)
            if value is None:
                continue
            kind = numbers.Integral if name == "seed" else str
            values = list(value) if isinstance(value, Iterable) and not isinstance(value, str) else [value]
            if not all(isinstance(v, kind) for v in values):
                raise TypeError(
                    f"[AdaptedState] {name} must be {'an integer' if name == 'seed' else 'a name (str)'}, "
                    f"a list of them or None, got {value!r}."
                )
            setattr(self, name, values)
        if self.seed is not None:
            self.seed = [int(seed) for seed in cast(Sequence[int], self.seed)]  # grid.json cannot hold NumPy integers


def _check_adapted_states(where: str, states: Any) -> list[AdaptedState]:
    # The states (or dicts of their fields) as a list with absolute paths; TypeError for other objects,
    # ValueError if two select the same run.
    states = [] if states is None else [states] if isinstance(states, AdaptedState) else list(states)
    states = [AdaptedState(**state) if isinstance(state, dict) else state for state in states]
    if not all(isinstance(state, AdaptedState) for state in states):
        raise TypeError(
            f"[{where}] adapted_states must be a list of AdaptedState or of dicts with its fields, e.g. "
            "[AdaptedState(path, approach='EDHiE', dataset=['ds1', 'ds2'])]."
        )
    states = [dataclasses.replace(state, path=os.path.abspath(state.path)) for state in states]
    for state, other in itertools.combinations(states, 2):
        axes = ((state.approach, other.approach), (state.dataset, other.dataset), (state.seed, other.seed))
        if all(a is None or b is None or set(a) & set(b) for a, b in axes):
            raise ValueError(f"[{where}] adapted_states: {state} and {other} are both for the same runs.")
    return states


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
        top_k: Number of top-ranked expressions kept in the result. Default ``100``.
        adapted_state_path: Path of the adapted state of a ``"once"``-scoped approach: loaded if
            it exists, else created. ``None``: adapt on every run without saving.
        keep_checkpoint: Keep the job's checkpoint after its result is saved, e.g. to inspect all
            its models later. Default ``False``: it is deleted.
        snapshot_interval: Seconds between the job's snapshots (see
            [Checkpoints][SRToolkit.evaluation.evaluator]); ``None``: only when the approach's
            step loop ends. Default ``300.0``.
        keep_all_models: As for
            [get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results], but ``False`` by
            default: the result has only the ``top_k`` models and a summary of the run. The other
            models are then lost, unless ``keep_checkpoint`` is ``True``.
        noise_level: Level of the noise added to the dataset's ``y`` before the run, seeded by
            ``seed`` (see [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]).
            Default ``0.0``: none.
        noise_kind: Kind of the noise, as for ``with_noise``; unused when ``noise_level`` is
            ``0``. Default ``"gaussian"``.
        adaptation_seed: Seed a ``"once"``-scoped approach adapts with. ``None``: ``seed``; set it
            when jobs with other seeds share ``adapted_state_path``.

    Examples:
        >>> info = ExperimentInfo(seed=42, result_path="/results/exp_42.json")
        >>> info.top_k
        100
    """

    seed: int
    result_path: str
    top_k: int = 100
    adapted_state_path: str | None = None
    keep_checkpoint: bool = False
    snapshot_interval: float | None = 300.0
    keep_all_models: bool = False
    noise_level: float = 0.0
    noise_kind: str = "gaussian"
    adaptation_seed: int | None = None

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

        A done job does nothing unless ``rerun``, except check that its result is of the dataset's
        ranking. With ``info.noise_level`` above ``0``, the run
        uses the dataset with that noise added, seeded by ``info.seed`` and keeping the dataset's
        name (see [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]). The approach
        adapts as its [adaptation_scope][SRToolkit.approaches.approach.Approach.adaptation_scope] says
        (``"once"``: with ``info.adapted_state_path`` and ``info.adaptation_seed``). An unfinished job
        resumes from its checkpoint; an approach whose runs cannot be resumed (see
        [supports_steps][SRToolkit.approaches.approach.Approach.supports_steps]) starts afresh
        instead, with a ``UserWarning``.

        A finished run is refitted and scored on the test split as in
        [Dataset.evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach], before the
        callbacks' ``on_experiment_end`` and before its result is saved. A run read from a finished
        checkpoint is too, but gets no callbacks.

        A job stopped during its search by Ctrl-C or SIGTERM keeps its checkpoint, saves no result,
        calls the callbacks' ``on_experiment_end`` with its results so far and raises
        ``KeyboardInterrupt``.
        A job whose search raises keeps its checkpoint, and the exception propagates. Either can
        be resumed by running it again.

        Args:
            rerun: Run the job afresh, deleting its result and checkpoint once the dataset and
                approach are set up (a saved adapted state is kept). Default ``False``.

        Raises:
            KeyboardInterrupt: If the run was stopped by Ctrl-C or SIGTERM.
            RuntimeError: If another process is running the job.
            ValueError: If ``info.keep_all_models`` is ``False`` and ``info.top_k < 1`` or the dataset's
                settings refit or score all models (``scope="all"``); if the dataset's
                budget limits ``steps`` and the approach lacks the step interface; or if the job
                resumes a checkpoint whose run had other data, seed, limits or evaluator settings
                (see [checkpoints][SRToolkit.evaluation.evaluator]), or if its result or
                finished checkpoint was scored by another ranking.

        See Also:
            - [extend][SRToolkit.experiments.experiment_grid.ExperimentJob.extend]: continue a
              run with new limits.
        """
        info = self.info
        if not info.keep_all_models and info.top_k <= 0:
            raise ValueError(f"[ExperimentJob] keep_all_models=False needs top_k >= 1, got {info.top_k}.")
        if self._is_done() and not rerun:
            with open(self.result_path) as f:
                self._check_ranking([r.get("ranking") for r in json.load(f).get("results", [])])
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
                dataset = self._dataset_and_approach()[0]
                _check_scopes("ExperimentJob", dataset, info.keep_all_models)
                dataset._check_ranking_of(self.checkpoint_path, info.seed)
                results = Results.from_checkpoint(
                    self.checkpoint_path, self.approach_name, info.top_k, info.keep_all_models
                )
                dataset._refit_and_score(results, info.seed, None, self.checkpoint_path)
                self._save_result(results)
                return

            dataset, approach = self._dataset_and_approach()
            _check_step_budget(approach, dataset.budget)
            _check_scopes("ExperimentJob", dataset, info.keep_all_models)
            if approach.adaptation_scope == "once":
                adaptation_seed = info.seed if info.adaptation_seed is None else info.adaptation_seed
                dataset.adapt_or_load(approach, info.adapted_state_path, seed=adaptation_seed)
            elif approach.adaptation_scope == "experiment":
                approach.adapt(dataset.X, dataset.background_knowledge, dataset.required_constraints, seed=info.seed)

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
                    budget=evaluator.budget,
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
                if evaluator.stop_reason != "interrupted":
                    dataset._refit_and_score(results, info.seed, evaluator)
            finally:
                evaluator.close()
            if dispatcher is not None:
                dispatcher.on_experiment_end(event, results.results[-1])
            # An interrupted job saves no result: a result marks the job done.
            if evaluator.stop_reason == "interrupted":
                raise KeyboardInterrupt(f"The job was interrupted; its checkpoint is kept at {self.checkpoint_path}.")
            self._save_result(results)

    def extend(
        self,
        budget: Budget | int | None = None,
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
            budget: As for ``extend_run``.
            success_threshold: As for ``extend_run``.
            callbacks: As for ``extend_run``. The job's own callbacks are not used: give new ones.

        Raises:
            KeyboardInterrupt: If the run was stopped by Ctrl-C or SIGTERM.
            RuntimeError: If another process is running the job.
            ValueError: If the job has no checkpoint (it was never started, or it is done and its
                checkpoint was not kept, so rerun it instead), if the dataset's settings refit or
                score all models without ``info.keep_all_models``, or as for ``extend_run``.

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
            _check_scopes("ExperimentJob", dataset, info.keep_all_models)
            results = dataset.extend_run(
                approach,
                self.checkpoint_path,
                budget=budget,
                success_threshold=success_threshold,
                callbacks=callbacks,
                top_k=info.top_k,
                keep_all_models=info.keep_all_models,
                snapshot_interval=info.snapshot_interval,
                adaptation_path=info.adapted_state_path,
                adaptation_seed=info.adaptation_seed,
            )
            if results.results[-1].stop_reason == "interrupted":
                raise KeyboardInterrupt(f"The job was interrupted; its checkpoint is kept at {self.checkpoint_path}.")
            self._save_result(results, already_compacted=True)

    @contextlib.contextmanager
    def _locked(self) -> Generator[bool, None, None]:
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

    def _check_ranking(self, saved: list[str | None]) -> None:
        # Raise if the job's result, of the saved rankings (None: not recorded), was scored by another
        # ranking than the dataset's, e.g. by an earlier grid with the same results_dir.
        if self._dataset_instance is not None:
            spec = self._dataset_instance.ranking_function
        else:
            assert self._dataset_dict is not None
            spec = self._dataset_dict["ranking_function"]
        try:
            ranking = build_ranking(spec).name
        except ImportError:  # saved results stay readable where a custom ranking is not installed
            return
        other = next((name for name in saved if name not in (None, ranking)), None)
        if other is not None:
            raise ValueError(
                f"[ExperimentJob] The result {self.result_path!r} was scored by the ranking {other!r}, but dataset "
                f"{self.dataset_name!r} uses {ranking!r}; use another folder for the results."
            )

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
    [jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.jobs] or on a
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
        top_k: Number of top-ranked expressions kept in each result. Default ``100``.
        adapted_states: The state files of ``"once"``-scoped approaches: one
            [AdaptedState][SRToolkit.experiments.experiment_grid.AdaptedState] or a list of them or of
            dicts with their fields, e.g. ``[{"path": "hvae.pt", "approach": "EDHiE"}]``. Relative
            paths are made absolute. A run without one adapts itself, with its seed and without saving.
        callbacks: A [Callback][SRToolkit.evaluation.callbacks.Callback] or a list of them for
            every job; each job gets fresh instances. They are saved in ``grid.json``, so the
            ``run_job`` commands of ``save_commands`` use them too.
        keep_all_models: As in
            [ExperimentInfo][SRToolkit.experiments.experiment_grid.ExperimentInfo], for every job.
            Default ``False``: result files stay small, but have only the best models of a run.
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
            is invalid, two ``adapted_states`` are for the same run, or a dataset does not fit the
            grid's noise levels or ``keep_all_models`` (see
            [add_dataset][SRToolkit.experiments.experiment_grid.ExperimentGrid.add_dataset]).
        TypeError: If an element of ``datasets`` is neither a ``Dataset`` nor a ``Benchmark``, one of
            ``adapted_states`` is neither an ``AdaptedState`` nor a dict of its fields, or a noise
            level is not a real number.

    Attributes:
        noise_levels: The noise levels as floats, duplicates dropped, in the given order. In a
            result folder ``{dataset}_{kind}{level}`` a level is written as Python's ``repr`` of
            the float, e.g. ``NG-1_gaussian0.01``, ``NG-1_laplace1e-05``, ``NG-1_gaussian1.0``.
        noise_kinds: The noise kinds, duplicates dropped, in the given order.

    Examples:
        >>> from SRToolkit.approaches import ProGED
        >>> from SRToolkit.dataset import Nguyen
        >>> grid = ExperimentGrid(Nguyen(), ProGED(), num_experiments=3, results_dir="runs")  # doctest: +SKIP
        >>> for job in grid.jobs(state="remaining"):  # doctest: +SKIP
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
        top_k: int = 100,
        adapted_states: AdaptedState | Sequence[AdaptedState | dict[str, Any]] | None = None,
        callbacks: Callback | list[Callback] | None = None,
        keep_all_models: bool = False,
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
        self._adapted_states = _check_adapted_states("ExperimentGrid", adapted_states)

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
                ``"bed"``) or the dataset already has noise (``dataset_metadata["noise"]``), or its
                settings refit or score all models (``scope="all"``) and the grid has
                ``keep_all_models=False``. Nothing is added then.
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
            _check_scopes("ExperimentGrid", ds, self.keep_all_models)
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

    def _adapted_state(self, approach_name: str, dataset_name: str, seed: int) -> tuple[str | None, int | None]:
        # The adapted_state_path and adaptation_seed of a run; (None, None) if it has no state.
        if approach_name not in self._once_approaches():
            return None, None
        for state in self._adapted_states:
            run: list[tuple[Any, Any]] = [
                (state.approach, approach_name),
                (state.dataset, dataset_name),
                (state.seed, seed),
            ]
            if all(chosen is None or value in chosen for chosen, value in run):
                first = self._first_run(state.path)
                return state.path, None if first is None else first[2]
        return None, None

    def _once_approaches(self) -> list[str]:
        return [c["name"] for c in self.approach_configs if c.get("adaptation_scope", "never") == "once"]

    def _first_run(self, path: str) -> tuple[str, str, int] | None:
        # The (approach_name, dataset_name, seed) that the state at path is adapted for: the first ones of
        # its first entry with a run in this grid. None if there is no such entry.
        for state in self._adapted_states:
            if state.path != path:
                continue
            axes: list[tuple[Any, Any]] = [
                (state.approach, self._once_approaches()),
                (state.dataset, self.datasets),
                (state.seed, self._seeds()),
            ]
            first: list[Any] = [
                next((v for v in (allowed if chosen is None else chosen) if v in allowed), None)
                for chosen, allowed in axes
            ]
            if None not in first:
                return first[0], first[1], first[2]
        return None

    def _missing_states(self, needed: set[str | None] | None = None) -> list[tuple[str, str, int]]:
        # The first run of every missing state, or only of those whose path is in needed. Warns about
        # states shared by datasets with different symbol libraries, and if no run uses any state.
        approach_names = [config["name"] for config in self.approach_configs]
        for state in self._adapted_states:
            for axis, names, known in (
                ("approach", state.approach, approach_names),
                ("dataset", state.dataset, list(self.datasets)),
            ):
                unknown = [name for name in names or [] if name not in known]
                if unknown:
                    raise ValueError(
                        f"[ExperimentGrid] The adapted state {state.path!r} is for the {axis} {unknown}, "
                        f"not in the grid; it has {known}."
                    )
        # Datasets saved in formats before 4 have the library at the top level.
        libraries = {n: d.get("background_knowledge", d).get("symbol_library") for n, d in self.datasets.items()}
        missing: list[tuple[str, str, int]] = []
        mixed: list[str] = []
        for path in dict.fromkeys(state.path for state in self._adapted_states):
            first = self._first_run(path)
            if first is None or (needed is not None and path not in needed):
                continue
            users = dict.fromkeys(
                name
                for state in self._adapted_states
                if state.path == path
                for name in (self.datasets if state.dataset is None else state.dataset)
            )
            others = [name for name in users if libraries[name] != libraries[first[1]]]
            if others:
                mixed.append(f"  - {path!r}: adapted on {first[1]!r}, also used for {', '.join(map(repr, others))}")
            if not os.path.exists(path):
                missing.append(first)
        paths = {state.path for state in self._adapted_states}
        if paths and self._once_approaches() and all(self._first_run(path) is None for path in paths):
            warnings.warn(
                "[ExperimentGrid] No run of the grid uses any of its adapted_states, so every run adapts itself "
                f"without saving. The grid has the approaches {self._once_approaches()} that adapt once and the "
                f"seeds {self.initial_seed}..{self.initial_seed + self.num_experiments - 1}.",
                stacklevel=3,
            )
        if mixed:
            warnings.warn(
                "[ExperimentGrid] Some adapted states are shared by datasets with different symbol libraries. "
                "This is wrong for approaches that adapt to the symbols (e.g. EDHiE); give each group of datasets "
                "an AdaptedState of its own:\n" + "\n".join(mixed),
                stacklevel=3,
            )
        return missing

    def adapt_one(self, approach_name: str, dataset_name: str, force: bool = False, seed: int | None = None) -> None:
        """Adapt an approach to one dataset and save its adapted states.

        The ``adapt`` commands of
        [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands] call it,
        one state per line, so states can adapt in parallel. Does nothing if the approach is not
        ``"once"``-scoped, the pair has no state in ``adapted_states``, or its state file exists
        (unless ``force``).

        Args:
            approach_name: Name of an approach in this grid.
            dataset_name: Name of a dataset in this grid.
            force: Adapt again and overwrite an existing state file. Default ``False``.
            seed: One of the grid's seeds: adapt only the state its run uses. ``None`` (default):
                every state of the pair. A shared state is adapted on this dataset, but always with its
                first seed.

        Raises:
            KeyError: If ``approach_name`` or ``dataset_name`` is not in the grid.
            ValueError: If ``seed`` is not one of the grid's.

        See Also:
            - [adapt_if_missing][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_if_missing]:
              every missing state at once.
        """
        dataset_config, approach_config = self._configs(dataset_name, approach_name)
        if seed is not None:
            self._check_seed(seed)
        if approach_config.get("adaptation_scope", "never") != "once":
            return
        dataset = None
        seeds = self._seeds() if seed is None else [seed]
        states = dict(self._adapted_state(approach_name, dataset_name, s) for s in seeds)  # each path once
        for state_path, adaptation_seed in states.items():
            if state_path is None or (os.path.exists(state_path) and not force):
                continue
            dataset = Dataset.from_dict(dataset_config) if dataset is None else dataset
            dataset.adapt_or_load(Approach.from_dict(approach_config), state_path, force=True, seed=adaptation_seed)

    def adapt_if_missing(self) -> None:
        """Adapt, in this process, every state of ``"once"``-scoped approaches whose file is missing.

        Call it before running the jobs of
        [jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.jobs] in
        parallel; [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands]
        writes the same work as parallel commands instead. Warns if datasets with different symbol
        libraries share a state, or if no run uses any of the states.

        Raises:
            ValueError: If ``adapted_states`` names an approach or dataset that is not in the grid.

        See Also:
            - [adapt_one][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_one]: one
              pair, so pairs can adapt in parallel.
        """
        for approach_name, dataset_name, seed in self._missing_states():
            self.adapt_one(approach_name, dataset_name, seed=seed)

    def _seeds(self) -> range:
        return range(self.initial_seed, self.initial_seed + self.num_experiments)

    def _check_seed(self, seed: int) -> None:
        if seed not in self._seeds():
            raise ValueError(
                f"[ExperimentGrid] seed {seed} is not one of the grid's seeds "
                f"{self.initial_seed}..{self.initial_seed + self.num_experiments - 1}."
            )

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
        self._check_seed(seed)
        if noise_level not in self.noise_levels or (noise_level != 0 and noise_kind not in self.noise_kinds):
            raise ValueError(
                f"[ExperimentGrid] noise ({noise_level!r}, {noise_kind!r}) is not one of the grid's: levels "
                f"{self.noise_levels}, kinds {self.noise_kinds}."
            )
        folder = _condition_name(dataset_name, float(noise_level), noise_kind)
        state_path, adaptation_seed = self._adapted_state(approach_name, dataset_name, seed)
        info = ExperimentInfo(
            seed=seed,
            result_path=os.path.join(self.results_dir, folder, approach_name, f"exp_{seed}.json"),
            top_k=self.top_k,
            adapted_state_path=state_path,
            keep_all_models=self.keep_all_models,
            keep_checkpoint=self.keep_checkpoint,
            snapshot_interval=self.snapshot_interval,
            noise_level=float(noise_level),
            noise_kind=noise_kind if noise_level != 0 else "gaussian",
            adaptation_seed=adaptation_seed,
        )
        return ExperimentJob(dataset=dataset_dict, approach=approach_config, info=info, callbacks=self.callback_configs)

    def _short_names(self) -> dict[str, str]:
        return _short_names(self.datasets)

    def _select(
        self,
        state: str | Sequence[str] | None,
        dataset: str | Sequence[str] | None,
        approach: str | Sequence[str] | None,
        seed: int | Sequence[int] | None,
        noise: float | Sequence[float] | None,
        noise_kind: str | Sequence[str] | None,
    ) -> list[tuple[ExperimentJob, str]]:
        # The (job, status) pairs that pass the filters of jobs(), in its order.
        approach_names = [config["name"] for config in self.approach_configs]
        seeds = list(self._seeds())
        states = _job_states(state)

        def wanted(name: str, value: Any, allowed: list) -> list | None:
            # The filter's values as a list, checked against the grid's; None for no filter.
            values = None if value is None else [value] if isinstance(value, (str, numbers.Number)) else list(value)
            unknown = [v for v in values or [] if v not in allowed]
            if unknown:
                raise ValueError(f"[ExperimentGrid] {name} {unknown} not in the grid; it has {allowed}.")
            # The grid's own equal values (7.0 -> 7), each once, so job paths and seeds keep their types.
            return None if values is None else list(dict.fromkeys(allowed[allowed.index(v)] for v in values))

        if dataset is not None:
            full_names = {short: name for name, short in self._short_names().items()}
            dataset = [dataset] if isinstance(dataset, str) else dataset
            dataset = [name if name in self.datasets else full_names.get(name, name) for name in dataset]
        datasets = wanted("dataset", dataset, list(self.datasets))
        approaches = wanted("approach", approach, approach_names)
        seeds_wanted = wanted("seed", seed, seeds)
        levels = wanted("noise", noise, self.noise_levels)
        kinds = wanted("noise_kind", noise_kind, self.noise_kinds)

        selected: list[tuple[ExperimentJob, str]] = []
        for approach_name in approach_names if approaches is None else approaches:
            for dataset_name in self.datasets if datasets is None else datasets:
                for level, kind in self._conditions():
                    if levels is not None and level not in levels:
                        continue
                    if kinds is not None and (not kinds or (level != 0 and kind not in kinds)):
                        continue
                    for s in seeds if seeds_wanted is None else seeds_wanted:
                        job = self.build_job(dataset_name, approach_name, s, level, kind)
                        status = job.status
                        if states is None or status in states:
                            selected.append((job, status))
        return selected

    def jobs(
        self,
        state: str | Sequence[str] | None = None,
        dataset: str | Sequence[str] | None = None,
        approach: str | Sequence[str] | None = None,
        seed: int | Sequence[int] | None = None,
        noise: float | Sequence[float] | None = None,
        noise_kind: str | Sequence[str] | None = None,
    ) -> list[ExperimentJob]:
        """Return the grid's jobs, one per (dataset, noise condition, approach, seed), filtered.

        Each filter takes one value or a list of them; ``None`` (default) does not filter and an
        empty list selects no job. Neither adapts nor loads data: to run the jobs in parallel, call
        [adapt_if_missing][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_if_missing]
        and [materialize_data][SRToolkit.experiments.experiment_grid.ExperimentGrid.materialize_data]
        first.

        Args:
            state: Job states (see
                [status][SRToolkit.experiments.experiment_grid.ExperimentJob.status]): ``"done"``,
                ``"running"``, ``"not started"``, ``"interrupted"``, ``"crashed"``, or the groups
                ``"unfinished"`` (interrupted and crashed) and ``"remaining"`` (not started,
                interrupted and crashed: the jobs to run, since running an unfinished job resumes
                it).
            dataset: Dataset names, whole or as
                [progress][SRToolkit.experiments.experiment_grid.ExperimentGrid.progress] shows them.
            approach: Approach names.
            seed: Seeds.
            noise: Noise levels; ``0`` selects the jobs without noise.
            noise_kind: Noise kinds of the jobs with noise; jobs without noise are kept.

        Returns:
            The [ExperimentJob][SRToolkit.experiments.experiment_grid.ExperimentJob]s, grouped by
            approach, then dataset, then noise condition (no noise first, then each kind with each
            level, in the grid's order), in seed order.

        Raises:
            ValueError: If a state is unknown, or a name, seed, level or kind is not in the grid.

        See Also:
            - [save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands]:
              write jobs as commands for a cluster.
            - [progress][SRToolkit.experiments.experiment_grid.ExperimentGrid.progress]: print the
              progress of the jobs, with the same filters.

        Examples:
            >>> for job in grid.jobs(state="remaining"):  # doctest: +SKIP
            ...     job.run()
            >>> grid.jobs(state="crashed", approach="ProGED", noise=0.01)  # doctest: +SKIP
        """
        return [job for job, _ in self._select(state, dataset, approach, seed, noise, noise_kind)]

    def save_commands(
        self,
        path: str,
        jobs: Iterable[ExperimentJob] | None = None,
        rerun: bool = False,
        python_executable: str = "python",
        materialize_data: bool = True,
    ) -> str | None:
        """Write jobs of the grid as shell commands for a cluster, one per line.

        Saves the grid to ``results_dir/grid.json`` first (see
        [save][SRToolkit.experiments.experiment_grid.ExperimentGrid.save]); the commands read it.
        The lines of a file are independent and can run in parallel. **If a prepare file is
        written, run it to completion before the commands file.** Warns about ``adapted_states`` as
        [adapt_if_missing][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_if_missing] does.

        - ``path``: one ``run_job`` line per job, with ``--noise LEVEL --noise-kind KIND`` for a
          job with noise; a done job's line does nothing unless ``rerun``::

              python -m SRToolkit.experiments run_job --grid /path/grid.json --dataset NG-1 --approach ProGED --seed 0

        - ``prepare_<name of path>`` next to it, only if the written jobs need adapted states of
          ``"once"``-scoped approaches that are missing: one ``adapt`` line per state, naming its
          first run (see [AdaptedState][SRToolkit.experiments.experiment_grid.AdaptedState])::

              python -m SRToolkit.experiments adapt --grid /path/grid.json --dataset NG-1 --approach EDHiE --seed 0

        Args:
            path: Path of the commands file; missing parent directories are created.
            jobs: Jobs of this grid, from
                [jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.jobs]. ``None``
                (default): ``jobs(state="remaining")``, those neither done nor running.
            rerun: If ``True``, add ``--rerun`` to the lines of the jobs done when the file is
                written, so running them deletes their results and runs them afresh. Default
                ``False``.
            python_executable: Python executable used in the commands. Default ``"python"``.
            materialize_data: If ``True`` (default), first fetch every dataset's data into the
                cache on this machine (see
                [materialize_data][SRToolkit.experiments.experiment_grid.ExperimentGrid.materialize_data]),
                so workers without network access only read it.

        Returns:
            The path of the prepare file if one was written, otherwise ``None``.

        Raises:
            ValueError: If ``adapted_states`` names an approach or dataset that is not in the grid.

        Examples:
            >>> grid.save_commands("commands.txt")  # doctest: +SKIP
            >>> grid.save_commands("crashed.txt", jobs=grid.jobs(state="crashed"))  # doctest: +SKIP
            >>> grid.save_commands("rerun.txt", jobs=grid.jobs(approach="ProGED"), rerun=True)  # doctest: +SKIP
        """
        self.save()
        if materialize_data:
            self.materialize_data()
        grid_path = shlex.quote(os.path.join(self.results_dir, "grid.json"))

        jobs = self.jobs(state="remaining") if jobs is None else list(jobs)
        done = [job.status == "done" for job in jobs]
        prepare_path: str | None = None
        # A done job's line does nothing without --rerun, so it needs no state.
        missing_states = self._missing_states(
            {job.info.adapted_state_path for job, is_done in zip(jobs, done) if rerun or not is_done}
        )
        if missing_states:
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
                f"--approach {shlex.quote(approach_name)} --seed {seed}"
                for approach_name, dataset_name, seed in missing_states
            ]

        header = [f"# results_dir: {self.results_dir}"]
        if prepare_path is not None:
            header.append(f"# Run '{os.path.basename(prepare_path)}' to completion FIRST, then these commands.")
        lines = list(header)
        for job, is_done in zip(jobs, done):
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
                + (" --rerun" if rerun and is_done else "")
            )

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        if prepare_path is not None:
            with open(prepare_path, "w") as f:
                f.write("\n".join(prepare_lines) + "\n")
        return prepare_path

    def progress(
        self,
        state: str | Sequence[str] | None = ("running", "unfinished"),
        dataset: str | Sequence[str] | None = None,
        approach: str | Sequence[str] | None = None,
        seed: int | Sequence[int] | None = None,
        noise: float | Sequence[float] | None = None,
        noise_kind: str | Sequence[str] | None = None,
        by: Literal["approach", "dataset", "noise"] | None = "approach",
    ) -> None:
        """Print the progress of the grid's jobs: a summary, a table and a list of jobs.

        The summary counts the selected jobs by state (see
        [status][SRToolkit.experiments.experiment_grid.ExperimentJob.status]). The table has one
        column per value of ``by`` and one row per combination of the other axes (the noise axis
        only if the grid has several noise conditions, whatever the filters). If it is wider than
        the terminal (80 characters when the output is not a terminal), or ``by`` is ``None``, it
        has one row per combination of all axes and one ``Progress`` column instead. A cell shows
        ``done/total`` over its seeds, then ``▸n`` for running and ``✗n`` for interrupted or crashed
        jobs. Below it, one line per selected job in ``state``, by dataset, noise condition,
        approach and seed, with its evaluations, best error and wall time so far. Evaluations are
        shown out of the budget's limit on calls, if it has one; if the run is closer to another
        limit, that one is shown too, e.g. ``120/200 scored``. The numbers come from the job's
        checkpoint, if it has one (a running job's lag by up to 30 seconds).

        Dataset names are shown without the data hash at their end (``I.16.6_bbc1dafb`` as ``I.16.6``),
        unless two datasets would then share a name. Any name ending in ``_`` and 8 hex digits is
        shortened.

        Args:
            state: States of the listed jobs, as in ``jobs``; the summary and table count every
                selected job. Default: running, interrupted and crashed jobs. ``None``: every
                selected job; ``[]``: none.
            dataset: Dataset names, as in
                [jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.jobs].
            approach: Approach names, as in ``jobs``.
            seed: Seeds, as in ``jobs``.
            noise: Noise levels, as in ``jobs``; ``0`` selects the jobs without noise.
            noise_kind: Noise kinds of the jobs with noise, as in ``jobs``.
            by: The axis in the table's columns: ``"approach"`` (default), ``"dataset"`` or
                ``"noise"``; ``None`` for one ``Progress`` column.

        Raises:
            ValueError: If ``by`` or a state is unknown, or a name, seed, level or kind is not in
                the grid.

        Example output::

            20 jobs: 2 datasets × 2 noise conditions × 1 approach × 5 seeds
            done 13 (65%) · running 2 · crashed 1 · not started 4

            Dataset  Noise          ProGED
            ------------------------------
            NG-1     none              5/5
            NG-1     gaussian 0.01  2/5 ✗1
            NG-2     none           3/5 ▸2
            NG-2     gaussian 0.01     3/5
            ------------------------------
            Total                    13/20

            crashed  NG-1  gaussian 0.01  ProGED  seed 3  640/1,000 evaluations · best 0.0071 · 2m40s
            running  NG-2  none           ProGED  seed 3  412/1,000 evaluations · best 0.0213 · 1m05s
            running  NG-2  none           ProGED  seed 4  97/1,000 evaluations · best 0.18 · 14s
        """
        if by not in ("approach", "dataset", "noise", None):
            raise ValueError(f"[ExperimentGrid] by must be 'approach', 'dataset', 'noise' or None, got {by!r}.")
        listed = _job_states(state)
        selected = self._select(None, dataset, approach, seed, noise, noise_kind)
        if not selected:
            print("No jobs selected.")
            return

        # Each job's axis values as (sort position, label); the noise axis only with several conditions.
        conditions = self._conditions()
        approach_names = [config["name"] for config in self.approach_configs]
        dataset_names = list(self.datasets)
        short_names = self._short_names()
        shown = ["dataset", "noise", "approach"] if len(conditions) > 1 else ["dataset", "approach"]
        entries = []
        for job, status in selected:
            level, kind = job.info.noise_level, job.info.noise_kind
            values = {
                "dataset": (dataset_names.index(job.dataset_name), short_names[job.dataset_name]),
                "noise": (
                    conditions.index((level, kind) if level else conditions[0]),
                    f"{kind} {level:g}" if level else "none",
                ),
                "approach": (approach_names.index(job.approach_name), job.approach_name),
            }
            entries.append((job, status, values))

        def cell(count: Callable[[str], int]) -> str:
            text = f"{count('done')}/{count('total')}"
            if count("running"):
                text += f" ▸{count('running')}"
            if count("interrupted") + count("crashed"):
                text += f" ✗{count('interrupted') + count('crashed')}"
            return text

        def table_lines(row_axes: list[str], column: Callable[[dict], tuple[int, str]]) -> list[str]:
            # The table's aligned lines: rows by row_axes, columns by column(values), and a total row.
            cells: Counter[tuple[tuple, tuple[int, str], str]] = Counter()
            for _, status, values in entries:
                row = tuple(values[a] for a in row_axes)
                cells[row, column(values), status] += 1
                cells[row, column(values), "total"] += 1
            rows = sorted({row for row, _, _ in cells})
            columns = sorted({c for _, c, _ in cells})
            table = [[a.capitalize() for a in row_axes] + [label for _, label in columns]]
            for row in rows:
                table.append([label for _, label in row] + [cell(lambda s: cells[row, c, s]) for c in columns])
            if len(rows) > 1:
                total = [cell(lambda s: sum(cells[r, c, s] for r in rows)) for c in columns]
                table.append(["Total"] + [""] * (len(row_axes) - 1) + total)
            lines = _aligned(table, len(row_axes))
            rule = "-" * len(lines[0])
            return [lines[0], rule, *lines[1 : 1 + len(rows)]] + ([rule, lines[-1]] if len(rows) > 1 else [])

        lines = [] if by is None else table_lines([a for a in shown if a != by], lambda values: values[by])
        if not lines or len(lines[0]) > shutil.get_terminal_size().columns:
            lines = table_lines(shown, lambda values: (0, "Progress"))

        names = {"dataset": ("dataset", "datasets"), "noise": ("noise condition", "noise conditions"),
                 "approach": ("approach", "approaches")}  # fmt: skip
        sizes = [(len({values[a] for _, _, values in entries}), *names[a]) for a in shown]
        sizes.append((len({job.seed for job, _, _ in entries}), "seed", "seeds"))
        counts = Counter(status for _, status, _ in entries)
        print(f"{len(entries)} jobs: " + " × ".join(f"{n} {one if n == 1 else many}" for n, one, many in sizes))
        print(
            f"done {counts['done']} ({counts['done'] / len(entries):.0%})"
            + "".join(f" · {s} {counts[s]}" for s in ("running", "interrupted", "crashed", "not started") if counts[s])
        )
        print()
        print("\n".join(lines))

        listing = []
        for job, status, values in sorted(entries, key=lambda e: ([e[2][a][0] for a in shown], e[0].seed)):
            if listed is not None and status not in listed:
                continue
            details = ""
            try:
                store = ModelStore(job.checkpoint_path, "read")
                try:
                    used = {**store.counts, "time": store.get_header("wall_time") or 0}
                    budget = from_json_safe(store.get_header("limits"))[-1]["budget"]
                    best = store.min_error
                finally:
                    store.close()
                limits = {name: limit for name, limit in budget.items() if limit is not None}
                closest = max(limits, key=lambda name: used[name] / limits[name], default="proposed")
                calls, time = f"{used['proposed']:,}", _duration(used["time"])
                if "proposed" in limits:
                    calls += f"/{limits['proposed']:,}"
                if closest == "time":
                    time += f"/{_duration(limits['time'])}"
                parts = [f"{calls} evaluations"]
                if closest not in ("proposed", "time"):
                    parts.append(f"{used[closest]:,}/{limits[closest]:,} {closest}")
                if best != float("inf"):
                    parts.append(f"best {best:.3g}")
                parts.append(time)
                details = " · ".join(parts)
            except (OSError, ValueError, TypeError, KeyError, IndexError, sqlite3.Error):  # none, or unreadable
                pass
            listing.append([status] + [values[a][1] for a in shown] + [f"seed {job.seed}", details])
        if listing:
            print()
            print("\n".join(line.rstrip() for line in _aligned(listing, len(listing[0]))))

    def load_results(
        self, dataset_name: str, approach_name: str, noise_level: float = 0.0, noise_kind: str = "gaussian"
    ) -> Results:
        """Load and merge the done experiments of a (dataset, approach) pair under one noise condition.

        Warns (``UserWarning``) if their test scores come from different test data, e.g. because the
        test split changed between the runs. To check several approaches against each other too,
        merge their results with ``+``.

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
            ValueError: If the noise condition is not one of the grid's, or a result was scored by
                another ranking than the dataset's, e.g. by an earlier grid with the same
                ``results_dir``.

        See Also:
            - [Results][SRToolkit.evaluation.results.Results]: compare and summarise the runs.
        """
        merged = Results()
        mismatch = None
        for seed in range(self.initial_seed, self.initial_seed + self.num_experiments):
            job = self.build_job(dataset_name, approach_name, seed, noise_level, noise_kind)
            if job._is_done():
                loaded = Results.load(job.result_path)
                job._check_ranking([r.ranking for r in loaded])
                mismatch = mismatch or merged._test_data_mismatch(loaded)
                merged.results += loaded.results
        if mismatch:
            # Warned here, not by +=, and naming the runs: Python hides a repeated warning of the same line.
            runs = f"{approach_name!r}, noise {noise_level:g} ({noise_kind})" if noise_level else repr(approach_name)
            warnings.warn(f"[ExperimentGrid.load_results] {runs}: {mismatch}", UserWarning, stacklevel=2)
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
            "format_version": 3,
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
        adapted_states: AdaptedState | Sequence[AdaptedState | dict[str, Any]] | None = None,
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
                the states stored in ``grid.json``, if any.

        Returns:
            The grid.

        Raises:
            ValueError: If ``config`` is not an ExperimentGrid recipe or has an unsupported
                ``format_version``, ``results_dir`` is missing for a dict, or a setting in it is
                invalid (as for [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]).
            TypeError: If a noise level in it is not a real number, or ``adapted_states`` is not of
                the types above.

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
        if fmt not in (2, 3):  # 2: adapted_states as {approach: {dataset: path}}, before 2.1
            raise ValueError(f"[ExperimentGrid.from_dict] Unsupported format_version: {fmt!r}. Expected 2 or 3.")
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
        states: Any = adapted_states
        if states is None:
            states = d.get("adapted_states", [])
            if isinstance(states, dict):  # {approach: {dataset: path}}; names not in the grid had no effect
                approach_names = [config["name"] for config in d["approaches"]]
                users: dict[tuple[str, str], list[str]] = {}
                for approach, paths in states.items():
                    for dataset, path in paths.items():
                        if approach in approach_names and dataset in d["datasets"]:
                            users.setdefault((approach, path), []).append(dataset)
                states = [{"path": p, "approach": a, "dataset": names} for (a, p), names in users.items()]
        grid._adapted_states = _check_adapted_states("ExperimentGrid.from_dict", states)
        grid.datasets = {name: _bind_or_warn(cfg) for name, cfg in d["datasets"].items()}
        grid.approach_configs = [_bind_or_warn(cfg) for cfg in d["approaches"]]
        callbacks = d.get("callbacks")
        grid.callback_configs = (
            None if callbacks is None else [_upgrade_callback_config(_bind_or_warn(cfg)) for cfg in callbacks]
        )

        _warn_missing_class_deps(list(grid.datasets.values()) + grid.approach_configs + (grid.callback_configs or []))
        return grid

    def save(self) -> None:
        """Write the grid to ``results_dir/grid.json``, replacing an existing one.

        The file is the [to_dict][SRToolkit.experiments.experiment_grid.ExperimentGrid.to_dict]
        recipe plus ``adapted_states``. To share a grid, use
        [share.save][SRToolkit.share.save].

        See Also:
            - [from_dict][SRToolkit.experiments.experiment_grid.ExperimentGrid.from_dict]: load it
              again.
        """
        os.makedirs(self.results_dir, exist_ok=True)
        payload = self.to_dict()
        if self._adapted_states:
            payload["adapted_states"] = [dataclasses.asdict(state) for state in self._adapted_states]
        text = json.dumps(payload, indent=2)  # before opening: a failure keeps the old file
        with open(os.path.join(self.results_dir, "grid.json"), "w") as f:
            f.write(text)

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
