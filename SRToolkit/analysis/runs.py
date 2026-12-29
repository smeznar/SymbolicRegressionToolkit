"""Choosing the runs to analyse and collecting their values.

[select][SRToolkit.analysis.runs.select] picks runs from an experiment grid or from results and returns
them as [Runs][SRToolkit.analysis.runs.Runs]. The runs of a grid are only references to their result
files, and [collect][SRToolkit.analysis.runs.collect] reads one result at a time and keeps only the values
you ask for, so that a grid of any size can be analysed:

```python
runs = select(grid, approach=["ProGED", "GP"], noise=0)
rows = collect(runs, ["success", "num_evaluated", "test_rmse.best_value"])
```

``Runs`` can be narrowed with another ``select`` and joined with ``+``. They describe the grid at the
time of the call: select again to include runs that finished later.

**Names, functions and augmenters.** ``collect`` never changes or saves results. Take a value that is
stored in the results by its name, and compute a quick one with a function, for example from the run's
models ([iter_models][SRToolkit.analysis.runs.iter_models]). If the computation is slow, needs data, or
its outcome should be saved with the results, write an augmenter instead (see
[ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter]) and collect what it stored.
"""

import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from numbers import Number
from typing import Any, TypeVar, overload

from SRToolkit.dataset.data_source import NOISE_KINDS
from SRToolkit.evaluation.results import Results
from SRToolkit.experiments.experiment_grid import ExperimentGrid, ExperimentJob, _short_names
from SRToolkit.utils.settings import _check_scope
from SRToolkit.utils.types import EvalResult, ModelResult, _model_key

_T = TypeVar("_T")


@dataclass(frozen=True, eq=False)
class Run:
    """One run and where its result is; made by [select][SRToolkit.analysis.runs.select].

    Attributes:
        dataset: Name of the dataset, without noise. ``None`` if the result has none.
        approach: Name of the approach.
        seed: Seed of the run. ``None`` if it had none or its result does not record it (e.g. saved by
            SRToolkit 2.0).
        noise: Level of the noise on the targets; ``0.0`` without noise.
        noise_kind: Kind of the noise; ``None`` without noise.
    """

    dataset: str | None
    approach: str
    seed: int | None
    noise: float
    noise_kind: str | None
    _noise_seed: int | str | None = field(repr=False)
    _source: ExperimentJob | EvalResult = field(repr=False)

    @classmethod
    def _from_job(cls, job: ExperimentJob) -> "Run":
        if job.info.noise_level:
            noise = (job.info.noise_level, job.info.noise_kind, job.seed)
            return cls(job.dataset_name, job.approach_name, job.seed, *noise, job)
        if job._dataset_dict is not None:
            metadata = job._dataset_dict.get("dataset_metadata")
        else:
            assert job._dataset_instance is not None
            metadata = job._dataset_instance.dataset_metadata
        return cls._with_metadata(job.dataset_name, job.approach_name, job.seed, metadata, job)

    @classmethod
    def _from_result(cls, result: EvalResult) -> "Run":
        metadata = (result.metadata or {}).get("dataset_metadata")
        return cls._with_metadata(result.dataset_name, result.approach_name, result.seed, metadata, result)

    @classmethod
    def _with_metadata(
        cls,
        dataset: str | None,
        approach: str,
        seed: int | None,
        metadata: dict | None,
        source: ExperimentJob | EvalResult,
    ) -> "Run":
        # Dataset.with_noise records the noise and the name of the dataset without it. Another "noise"
        # entry is the user's own.
        noise = (metadata or {}).get("noise")
        if not isinstance(noise, dict) or not {"base", "level", "kind", "seed"} <= noise.keys() or not noise["level"]:
            return cls(dataset, approach, seed, 0.0, None, None, source)
        # Without a seed the noise differs each time, and so does the name of the noisy dataset.
        noise_seed = dataset if noise["seed"] is None else noise["seed"]
        return cls(noise["base"], approach, seed, noise["level"], noise["kind"], noise_seed, source)

    @property
    def _key(self) -> tuple:
        # What identifies the run. Without a dataset name or a seed, only the result itself does.
        if self.dataset is None or self.seed is None:
            return (id(self._source),)
        return self.dataset, self.approach, self.seed, self.noise, self.noise_kind, self._noise_seed

    def _same_source(self, other: "Run") -> bool:
        if isinstance(self._source, ExperimentJob) and isinstance(other._source, ExperimentJob):
            return os.path.realpath(self._source.result_path) == os.path.realpath(other._source.result_path)
        return self._source is other._source

    def load(self) -> EvalResult:
        """Return the run's result, read from its file if the run is from a grid.

        The result is not kept, so each call reads the file again. Its ``checkpoint`` is the one next to it,
        also if the grid's folder was moved.

        Returns:
            The [EvalResult][SRToolkit.utils.types.EvalResult].

        Raises:
            FileNotFoundError: If the run has no result (yet).
            ValueError: If the result was scored by another ranking than the grid's dataset uses.
        """
        if isinstance(self._source, EvalResult):
            return self._source
        results = Results.load(self._source.result_path)
        self._source._check_ranking([result.ranking for result in results])
        result, path = results[0], os.path.abspath(self._source.checkpoint_path)
        if result.checkpoint is not None and os.path.exists(path):
            result.checkpoint = {**result.checkpoint, "path": path}
        return result


class Runs:
    """Runs chosen for analysis; made by [select][SRToolkit.analysis.runs.select].

    Behaves like a list of [Run][SRToolkit.analysis.runs.Run]s (indexing, iteration, ``len``). ``+``
    joins two selections: a run in both is kept once, one missing in one and done in the other is done,
    and two results of the same dataset, approach, seed and noise raise ``ValueError``.

    Attributes:
        missing: The selected runs of a grid that have no result yet. They are not among the runs.
    """

    def __init__(self, runs: Iterable[Run], missing: Iterable[Run] = ()) -> None:
        found: dict[tuple, Run] = {}
        for run in runs:
            other = found.setdefault(run._key, run)
            if not run._same_source(other):
                noise = f", noise {run.noise:g} ({run.noise_kind})" if run.noise else ""
                raise ValueError(
                    f"[Runs] Two results of dataset {run.dataset!r}, approach {run.approach!r}, seed "
                    f"{run.seed}{noise}; select only one of them."
                )
        self._runs = list(found.values())
        self.missing = list({run._key: run for run in missing if run._key not in found}.values())

    def __len__(self) -> int:
        """Return the number of runs, without the missing ones."""
        return len(self._runs)

    def __iter__(self) -> Iterator[Run]:
        """Iterate over the runs."""
        return iter(self._runs)

    @overload
    def __getitem__(self, index: int) -> Run: ...

    @overload
    def __getitem__(self, index: slice) -> "Runs": ...

    def __getitem__(self, index: int | slice) -> "Run | Runs":
        """Return the run at ``index``, or for a slice the ``Runs`` in it (without the missing ones)."""
        return Runs(self._runs[index]) if isinstance(index, slice) else self._runs[index]

    def __add__(self, other: "Runs") -> "Runs":
        """Return the runs of both selections."""
        if not isinstance(other, Runs):
            return NotImplemented
        return Runs([*self._runs, *other._runs], [*self.missing, *other.missing])

    def __repr__(self) -> str:
        """Return the number of runs, missing runs, datasets and approaches."""
        datasets, approaches = {run.dataset for run in self}, {run.approach for run in self}
        return (
            f"Runs({len(self)} runs, {len(self.missing)} missing, {len(datasets)} datasets, "
            f"{len(approaches)} approaches)"
        )


def _filtered(runs: list[_T], filters: dict[str, Any], kinds: set[str], caller: str = "select") -> list[_T]:
    # The runs (or records of an analysis) that pass the filters of select, by the rules of
    # ExperimentGrid.jobs; kinds are the noise kinds that can be asked for.
    short = _short_names({getattr(run, "dataset") for run in runs} - {None})
    full = {name: dataset for dataset, name in short.items()}
    kept = runs
    for name, wanted in filters.items():
        if wanted is None:
            continue
        values: list[Any] = [wanted] if isinstance(wanted, (str, Number)) else list(wanted)
        # Runs without noise pass any kind, so a kind that no run has is not a mistake.
        available = kinds if name == "noise_kind" else {getattr(run, name) for run in runs} - {None}
        if name == "dataset":
            values = [value if value in available else full.get(value, value) for value in values]
        unknown = [value for value in values if value not in available]
        if unknown:
            raise ValueError(f"[{caller}] Unknown {name} {unknown}; expected one of {sorted(available)}.")
        if name == "noise_kind" and values:
            values.append(None)  # runs without noise
        kept = [run for run in kept if getattr(run, name) in values]
    return kept


def select(
    source: ExperimentGrid | Runs | Results | Iterable[EvalResult],
    *,
    dataset: str | Sequence[str] | None = None,
    approach: str | Sequence[str] | None = None,
    seed: int | Sequence[int] | None = None,
    noise: float | Sequence[float] | None = None,
    noise_kind: str | Sequence[str] | None = None,
    where: Callable[[EvalResult], bool] | None = None,
) -> Runs:
    """Choose the runs to analyse.

    Each filter takes one value or a list of them, and a run must pass all filters; ``None`` (default)
    does not filter. Selecting from a grid does not read any results, unless ``where`` is given.

    Args:
        source: An [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid], of which the
            done runs are selected, also while it is still running; ``Runs`` to narrow; or
            [Results][SRToolkit.evaluation.results.Results] or other
            [EvalResult][SRToolkit.utils.types.EvalResult]s.
        dataset: Dataset names, without noise; the data hash at their end can be left out.
        approach: Approach names.
        seed: Seeds.
        noise: Noise levels; ``0`` selects the runs without noise.
        noise_kind: Noise kinds of the runs with noise; runs without noise are kept.
        where: A function of a run's result that returns whether to keep the run. The results of all
            runs that pass the other filters are read, one at a time.

    Returns:
        The selected [Runs][SRToolkit.analysis.runs.Runs]. Runs of a grid that pass the filters but have
        no result yet are in its ``missing`` (``where`` does not apply to them).

    Raises:
        ValueError: If a name, seed or level is not in ``source``, a kind is unknown or not one of the
            grid's, or two results are of the same dataset, approach, seed and noise.
        TypeError: If ``source`` is none of the above.

    See Also:
        - [collect][SRToolkit.analysis.runs.collect]: get values from the selected runs.
        - [ExperimentGrid.jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.jobs]: select
          jobs to run.

    Examples:
        >>> runs = select(grid, dataset=["I.16.6", "II.38.14"], noise=[0, 0.01])  # doctest: +SKIP

        Results work the same way:

        >>> from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory
        >>> results = [
        ...     EvalResult([ModelResult(["X_0"], error)], RunHistory.from_calls([0]), name, dataset_name="F1")
        ...     for name, error in [("GP", 0.5), ("GP", 0.1), ("ProGED", 0.2)]
        ... ]
        >>> runs = select(results, approach="GP")
        >>> [(run.dataset, run.load().min_error) for run in runs]
        [('F1', 0.5), ('F1', 0.1)]
        >>> len(select(runs, where=lambda result: result.min_error < 0.3))
        1
    """
    if isinstance(source, ExperimentGrid):
        # Not filtered by the grid, which does not know the noise that its datasets already have.
        jobs = source._select(None, None, None, None, None, None)
        runs = [Run._from_job(job) for job, status in jobs if status == "done"]
        missing = [Run._from_job(job) for job, status in jobs if status != "done"]
        kinds = {*source.noise_kinds, *(run.noise_kind for run in [*runs, *missing] if run.noise_kind is not None)}
    else:
        kinds = set(NOISE_KINDS)
        if isinstance(source, Runs):
            runs, missing = list(source), source.missing
        else:
            results = list(source) if isinstance(source, Iterable) else [source]
            for result in results:
                if not isinstance(result, EvalResult):
                    raise TypeError(
                        "[select] source must be an ExperimentGrid, Runs, Results or EvalResults, got "
                        f"{type(source).__name__}"
                        + (f" with {type(result).__name__}." if result is not source else ".")
                    )
            runs, missing = [Run._from_result(result) for result in results], []
    filters = {"dataset": dataset, "approach": approach, "seed": seed, "noise": noise, "noise_kind": noise_kind}
    kept = {id(run) for run in _filtered([*runs, *missing], filters, kinds)}
    runs, missing = ([run for run in group if id(run) in kept] for group in (runs, missing))
    if where is not None:
        runs = [run for run in runs if where(run.load())]
    return Runs(runs, missing)


_RUN_COLUMNS = ("dataset", "approach", "seed", "noise", "noise_kind")


def _look_up(result: EvalResult, name: str) -> tuple[bool, Any, set[str]]:
    # Whether result has the value called name (see collect), the value, and the names that exist where
    # the search for it ended.
    attributes = {a for a in dir(result) if not a.startswith("_") and not callable(getattr(EvalResult, a, None))}
    attributes.add("all_models")  # raises if they were not kept
    names = attributes | set(result.augmentations)
    # The name of an augmentation can have dots itself.
    first = max((n for n in names if name == n or name.startswith(f"{n}.")), key=len, default=None)
    if first is None:
        return False, None, names
    value = getattr(result, first) if first in attributes else result.augmentations[first]
    for key in name[len(first) + 1 :].split(".") if name != first else []:
        if not isinstance(value, dict) or key not in value:
            return False, None, {k for k in value if isinstance(k, str)} if isinstance(value, dict) else set()
        value = value[key]
    return True, value, set()


def collect(
    source: ExperimentGrid | Runs | Results | Iterable[EvalResult],
    values: str | Sequence[str] = (),
    /,
    **functions: Callable[[EvalResult], Any],
) -> list[dict[str, Any]]:
    """Return the chosen values of every run, one row per run.

    The values are returned as stored or computed: nothing is averaged, and ``nan`` stays ``nan``. The
    results are read one at a time, and only the values are kept.

    Args:
        source: The runs, as for [select][SRToolkit.analysis.runs.select].
        values: Names of stored values: an attribute of
            [EvalResult][SRToolkit.utils.types.EvalResult] (``"min_error"``) or an augmentation. A dot
            looks inside a dictionary: ``"test_rmse.best_value"``, ``"counts.generated"``.
        **functions: Further columns: functions of a run's result, which return its value.

    Returns:
        A list with one dictionary per run, which can be passed to ``pandas.DataFrame``. Each has the
        keys ``dataset``, ``approach``, ``seed``, ``noise`` and ``noise_kind`` (see
        [Run][SRToolkit.analysis.runs.Run]), then ``values`` and ``functions``. A stored value that only
        some runs have is ``None`` for the others. Missing runs have no row.

    Raises:
        ValueError: If no run has a value in ``values`` (the message lists what there is), or two columns
            have the same name.

    See Also:
        - [iter_models][SRToolkit.analysis.runs.iter_models]: the models of a result, for ``functions``.

    Examples:
        >>> from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory
        >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["exp", "(", "X_0", ")"], 0.1)]
        >>> result = EvalResult(models, RunHistory.from_calls([0, 1, 0]), "GP", dataset_name="F1", seed=0)
        >>> rows = collect([result], ["min_error", "counts.proposed"], length=lambda r: len(r.top_models(1)[0].expr))
        >>> rows[0]["dataset"], rows[0]["min_error"], rows[0]["counts.proposed"], rows[0]["length"]
        ('F1', 0.1, 3, 4)
    """
    names = [values] if isinstance(values, str) else list(values)
    columns = [*_RUN_COLUMNS, *names, *functions]
    repeated = sorted({column for column in columns if columns.count(column) > 1})
    if repeated:
        raise ValueError(f"[collect] More than one column is called {', '.join(repeated)}.")
    rows = []
    unseen: dict[str, set[str]] = {name: set() for name in names}  # not found yet -> the names there are instead
    for run in select(source):
        result = run.load()
        row = {column: getattr(run, column) for column in _RUN_COLUMNS}
        for name in names:
            found, row[name], available = _look_up(result, name)
            if found:
                unseen.pop(name, None)
            elif name in unseen:
                unseen[name] |= available
        for column, function in functions.items():
            row[column] = function(result)
        rows.append(row)
    if rows and unseen:
        name, available = next(iter(unseen.items()))
        raise ValueError(f"[collect] No run has a value {name!r}; available: {', '.join(sorted(available)) or 'none'}.")
    return rows


def iter_models(
    result: EvalResult, scope: str | Sequence[str] = "all", augmented_by: str | None = None
) -> Iterator[ModelResult]:
    """Iterate over the models of a run, each once.

    If the result keeps only its best models (``keep_all_models=False``), ``scope="all"`` reads the
    models from the run's checkpoint, one at a time. The models that were not kept have only what the
    search found: no [refitted][SRToolkit.evaluation.evaluator] constants and no augmentations.

    Args:
        result: The result of the run.
        scope: ``"best"``, ``"top"`` (the result's ``top_k`` best models), ``"pareto"`` (its Pareto
            front), ``"all"`` (default), or a list of them.
        augmented_by: Give only the models with an augmentation of this name. The checkpoint is then not
            needed. ``None`` (default) does not filter.

    Returns:
        An iterator over the [ModelResult][SRToolkit.utils.types.ModelResult]s, in no particular order.

    Raises:
        ValueError: If ``scope`` is unknown, the result has no augmentation ``augmented_by``, or
            ``scope="all"`` needs models that are neither in the result nor in a checkpoint.
        FileNotFoundError: While iterating, if the checkpoint was moved or deleted.

    See Also:
        - [EvalResult.top_models][SRToolkit.utils.types.EvalResult.top_models]: the best models, sorted.

    Examples:
        >>> from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory
        >>> models = [ModelResult(["X_0"], 0.5), ModelResult(["exp", "(", "X_0", ")"], 0.1)]
        >>> result = EvalResult(models, RunHistory.from_calls([0, 1]), "GP")
        >>> sum("exp" in model.expr for model in iter_models(result))
        1
        >>> [model.expr for model in iter_models(result, "best")]
        [['exp', '(', 'X_0', ')']]
    """
    checked = _check_scope(scope, "[iter_models] scope")
    scopes = [checked] if isinstance(checked, str) else checked
    # A compact result holds its top models and its front as separate copies.
    models = [*result.pareto_front(), *result.top_models(-1)]
    names = set(result.augmentations).union(*(model.augmentations for model in models))
    if augmented_by is not None and augmented_by not in names:
        raise ValueError(f"[iter_models] The result has no augmentation {augmented_by!r}; it has {sorted(names)}.")
    if "all" not in scopes:
        models = [
            *(result.top_models(1) if "best" in scopes else []),
            *(result.top_models() if "top" in scopes else []),
            *(result.pareto_front() if "pareto" in scopes else []),
        ]
    elif augmented_by is None and (num_kept := len({_model_key(m) for m in models})) < result.num_evaluated:
        if result.checkpoint is None:
            raise ValueError(
                f"[iter_models] The result keeps {num_kept} of its {result.num_evaluated} models and has no "
                "checkpoint; run with keep_all_models=True or keep_checkpoint=True to reach all of them."
            )
        return _checkpoint_models(result, {_model_key(model): model for model in models})
    if augmented_by is not None:  # before dropping copies: only one of them may have the augmentation
        models = [model for model in models if augmented_by in model.augmentations]
    return iter({_model_key(model): model for model in models}.values())


def _checkpoint_models(result: EvalResult, kept: dict[tuple, ModelResult]) -> Iterator[ModelResult]:
    # All models of the checkpoint, or their versions in kept, which have refits and augmentations.
    store = result.open_checkpoint()
    try:
        for model in store.models:
            yield kept.get(_model_key(model), model)
    finally:
        store.close()
