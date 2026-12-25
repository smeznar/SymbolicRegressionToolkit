"""Named, versioned collections of symbolic regression datasets.

A [Benchmark][SRToolkit.dataset.benchmark.Benchmark] holds dataset entries by name. Most entries
are configurations that [create_dataset][SRToolkit.dataset.benchmark.Benchmark.create_dataset]
builds into a [Dataset][SRToolkit.dataset.dataset.Dataset] on demand, so a benchmark of hundreds
of tasks is cheap to construct and list. There are three ways to add an entry:

- [add_dataset][SRToolkit.dataset.benchmark.Benchmark.add_dataset]: from arrays or a
  [DataSource][SRToolkit.dataset.data_source.DataSource]; its arguments mirror those of `Dataset`.
- [add_from_samplers][SRToolkit.dataset.benchmark.Benchmark.add_from_samplers]: a synthetic task
  given by a ground truth and one sampler per variable; the data is generated when first built.
- [add_dataset_instance][SRToolkit.dataset.benchmark.Benchmark.add_dataset_instance]: an already
  built `Dataset`.

Data lives in the [data cache][SRToolkit.dataset.data_cache], keyed by benchmark name, version and
dataset name; saving never replaces cached data under the same key (rename the dataset instead).
[to_dict][SRToolkit.dataset.benchmark.Benchmark.to_dict] and
[from_dict][SRToolkit.dataset.benchmark.Benchmark.from_dict] save and load the configuration only
(dataset entries of the older formats 2-5 are read);
[share.save][SRToolkit.share.save] and [share.load][SRToolkit.share.load] bundle it with the data.

The built-in benchmarks [Feynman][SRToolkit.dataset.feynman.Feynman],
[Nguyen][SRToolkit.dataset.nguyen.Nguyen] and [SRSD_Feynman][SRToolkit.dataset.srsd_feynman.SRSD_Feynman]
are subclasses.
"""

import copy
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from SRToolkit.evaluation.evaluator import _as_ground_truth
from SRToolkit.evaluation.ranking import build_ranking
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.expression_constraints import ExpressionConstraint
from SRToolkit.utils.free_constants import Constant, _ground_truth_parameters
from SRToolkit.utils.grammar.grammar import Grammar
from SRToolkit.utils.settings import Settings
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import Budget, _as_budget

from . import data_cache
from .background_knowledge import VariableInfo
from .data_source import DataSource, SampleSource, _config_samplers
from .dataset import Dataset, _check_xy, _data_hash, _derive_equation, _resolve_task
from .sampling import Sampler


def _save_arrays_to_cache(benchmark: str, version: str, name: str, X: np.ndarray, y: np.ndarray | None = None) -> None:
    """Write ``X`` (and optional ``y``) to the dataset's ``.npz`` in the cache, unless it holds them already.

    Raises:
        ValueError: If the cache holds other data under ``name``.
    """
    arrays = {"X": X} if y is None else {"X": X, "y": y}
    if data_cache._holds(benchmark, version, name, arrays, "Benchmark.add_dataset"):
        return
    cache_path = data_cache.dataset_path(benchmark, version, name)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(cache_path), **arrays)  # type: ignore[arg-type]


def _count_variables(symbol_library: SymbolLibrary) -> int:
    """Number of variable-type symbols in ``symbol_library``."""
    return sum(1 for sym in symbol_library.symbols.values() if sym.type == "var")


class Benchmark:
    """A named, versioned collection of symbolic regression tasks.

    Add tasks with [add_dataset][SRToolkit.dataset.benchmark.Benchmark.add_dataset],
    [add_from_samplers][SRToolkit.dataset.benchmark.Benchmark.add_from_samplers] or
    [add_dataset_instance][SRToolkit.dataset.benchmark.Benchmark.add_dataset_instance], then list
    them with [list_datasets][SRToolkit.dataset.benchmark.Benchmark.list_datasets] and build one
    with [create_dataset][SRToolkit.dataset.benchmark.Benchmark.create_dataset].

    Args:
        benchmark_name: Name of the benchmark; with ``version`` it keys the cached data.
        datasets: Datasets to add, each a [Dataset][SRToolkit.dataset.dataset.Dataset] (named
            ``"<benchmark_name>_<i>"``, ``i`` its position in the list counting from 1) or a
            ``(name, Dataset)`` tuple.
        metadata: Benchmark-level metadata (e.g. citation, description).
        version: Version string of the benchmark.

    Attributes:
        benchmark_name: Name of the benchmark.
        version: Version string of the benchmark.
        metadata: Benchmark-level metadata.
        datasets: The entries by name. Read them through ``list_datasets`` and ``create_dataset``.

    Raises:
        ValueError: If an element of ``datasets`` is neither a ``Dataset`` nor a
            ``(name, Dataset)`` tuple, or two of them have the same name.

    See Also:
        - [Feynman][SRToolkit.dataset.feynman.Feynman],
          [Nguyen][SRToolkit.dataset.nguyen.Nguyen],
          [SRSD_Feynman][SRToolkit.dataset.srsd_feynman.SRSD_Feynman]: built-in benchmarks.
        - [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]: run approaches
          on every dataset of a benchmark.
        - [share.save][SRToolkit.share.save]: save a benchmark together with its data.

    Examples:
        >>> from SRToolkit.dataset.sampling import UniformSampling
        >>> bm = Benchmark("BM")
        >>> bm.add_from_samplers(["X_0", "+", "X_1"], [UniformSampling(0, 5), UniformSampling(0, 5)],
        ...     dataset_name="add", n_samples=100, seed=0)
        >>> bm.list_datasets()
        add: 2 variables, Expression: y = X_0+X_1
        ['add']
        >>> bm.create_dataset("add").X.shape  # doctest: +SKIP
        (100, 2)
    """

    def __init__(
        self,
        benchmark_name: str,
        datasets: list[Dataset | tuple[str, Dataset]] | None = None,
        metadata: dict[str, Any] | None = None,
        version: str = "1.0.0",
    ):
        self.benchmark_name = benchmark_name
        self.version = version
        self.datasets: dict[str, dict[str, Any]] = {}
        self.metadata = {} if metadata is None else copy.deepcopy(metadata)
        if datasets is not None:
            for i, dataset in enumerate(datasets):
                if isinstance(dataset, Dataset):
                    self.add_dataset_instance(benchmark_name + "_" + str(i + 1), dataset)
                elif (
                    isinstance(dataset, tuple)
                    and len(dataset) == 2
                    and isinstance(dataset[0], str)
                    and isinstance(dataset[1], Dataset)
                ):
                    self.add_dataset_instance(dataset[0], dataset[1])
                else:
                    raise ValueError(
                        "[Benchmark] Dataset inside the datasets argument must be either a tuple "
                        "(name, Dataset) or a Dataset instance."
                    )

    def add_dataset_instance(self, dataset_name: str, dataset: Dataset):
        """Add an already built Dataset to the benchmark.

        A copy is stored, with its benchmark name, version and dataset name set to this
        benchmark's name, version and ``dataset_name``; ``dataset`` itself is not changed.

        Args:
            dataset_name: Name of the entry.
            dataset: The dataset to add.

        Raises:
            ValueError: If ``dataset_name`` already exists in the benchmark.

        See Also:
            - [add_dataset][SRToolkit.dataset.benchmark.Benchmark.add_dataset]: add a task without
              building it.

        Examples:
            >>> from SRToolkit.dataset.sampling import UniformSampling
            >>> ds = Dataset.from_samplers(["X_0", "*", "X_0"], [UniformSampling(0, 1)], n_samples=5, seed=0)
            >>> bm = Benchmark("BM")
            >>> bm.add_dataset_instance("square", ds)
            >>> bm.list_datasets(verbose=False)
            ['square']
        """
        if dataset_name in self.datasets:
            raise ValueError(f"Dataset {dataset_name} already exists in the benchmark.")
        stored = copy.deepcopy(dataset)
        stored.benchmark, stored.version, stored.dataset_name = self.benchmark_name, self.version, dataset_name
        self.datasets[dataset_name] = {"sr_dataset": stored, "num_variables": stored.X.shape[1]}

    def add_dataset(
        self,
        symbol_library: SymbolLibrary,
        dataset: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
        dataset_name: str | None = None,
        ranking_function: str = "rmse",
        budget: Budget | int | None = None,
        ground_truth: list[str] | Expression | None = None,
        original_equation: str | None = None,
        success_threshold: float | None = None,
        seed: int | None = None,
        dataset_metadata: dict | None = None,
        samplers: Sequence[Sampler | tuple[float, float]] | Mapping[str, Sampler | tuple[float, float]] | None = None,
        data_source: DataSource | None = None,
        variables: Mapping[str, VariableInfo] | None = None,
        target: VariableInfo | None = None,
        named_constants: Mapping[str, VariableInfo] | None = None,
        description: str | None = None,
        constant_bounds: tuple[float, float] | None = None,
        default_constant: Constant | None = None,
        reference_grammar: Grammar | None = None,
        max_constants: int | None = None,
        max_expr_length: int | None = None,
        required_constraints: Iterable[ExpressionConstraint] | None = None,
        advisory_constraints: Iterable[ExpressionConstraint] | None = None,
        settings: Settings | None = None,
        ranking_resample: bool = False,
        test_source: DataSource | None = None,
    ):
        """Add a dataset to the benchmark without building it.

        The entry is built by
        [create_dataset][SRToolkit.dataset.benchmark.Benchmark.create_dataset]. Array data given
        in ``dataset`` is written to the data cache now; if the cache holds other data under this
        benchmark name, version and dataset name, it raises instead. A ``data_source`` takes precedence over
        ``dataset`` and is only used when the dataset is first built; then nothing is written now.
        Nothing is written if this raises.

        Args:
            symbol_library: The tokens expressions are built from; one variable per data column.
            dataset: ``(X, y)``, or ``X`` alone with ``y`` computed from ``ground_truth`` when the
                ranking needs targets; ``X`` has shape ``(n_samples, n_variables)``. Ignored when
                ``data_source`` is given; one of the two is required.
            dataset_name: Name of the entry. ``None``: ``"<benchmark_name>_<i>"``, ``i`` the first
                unused index counting from the number of entries plus 1.
            ranking_function: ``"rmse"``, ``"bed"`` or an import path, as for
                [Dataset][SRToolkit.dataset.dataset.Dataset].
            budget: When each run ends, as for [Dataset][SRToolkit.dataset.dataset.Dataset].
            ground_truth: Ground-truth expression as a token list or an
                [Expression][SRToolkit.utils.expression.Expression] with its specs, as for
                ``Dataset``.
            original_equation: Human-readable answer; ``None`` derives it from ``ground_truth``.
            success_threshold: Error threshold for success. ``None``: the ranking's default, as
                for ``Dataset``.
            seed: Default seed of the dataset's evaluators, experiments and ranking, as for
                ``Dataset``.
            dataset_metadata: Dataset-level metadata, merged over the benchmark's metadata.
            samplers: One [Sampler][SRToolkit.dataset.sampling.Sampler] or ``(low, high)`` pair
                per variable, as for ``Dataset``; needed to resample and by a ``SampleSource`` or
                ``"bed"`` ranking.
            data_source: Where the data comes from
                ([UrlSource][SRToolkit.dataset.data_source.UrlSource],
                [SampleSource][SRToolkit.dataset.data_source.SampleSource], ...).
            variables: Information per variable, keyed by token, as for ``Dataset``.
            target: Information about the target, as for ``Dataset``.
            named_constants: Information per named constant, as for ``Dataset``.
            description: Free text about the task, as for ``Dataset``.
            constant_bounds: Range of the default spec, as for ``Dataset``.
            default_constant: The default spec of free constants, as for ``Dataset``.
            reference_grammar: A grammar an approach may start from, as for ``Dataset``.
            max_constants: Limit on free constants, as for ``Dataset`` (negative: no limit;
                ``None``: 8, unless ``required_constraints`` lists a ``MaxConstants``).
            max_expr_length: Limit on symbols, as for ``Dataset`` (negative or ``None``: no limit).
            required_constraints: Further constraints every expression must satisfy, as for
                ``Dataset``.
            advisory_constraints: Hints about the search space, as for ``Dataset``.
            settings: Settings of the evaluator, ranking and parameter estimation, as for
                ``Dataset``.
            ranking_resample: Resample the ranking's randomness each run, as for ``Dataset``.
            test_source: Where the held-out test split comes from, e.g. a ``SampleSource`` with
                another seed than the training data's. Used when the dataset is first built, as
                ``data_source``; ``None``: no test split.

        Raises:
            ValueError: If ``dataset_name`` already exists; neither ``dataset`` nor
                ``data_source`` is given; the data columns do not match the library's variables;
                ``ground_truth`` is missing when ``y`` must be computed or a custom ranking
                requires it;
                ``y`` must be computed and a free constant of ``ground_truth`` has no fixed value;
                the data cache holds other data under this name (rename the dataset, or delete it
                with [data_cache.remove][SRToolkit.dataset.data_cache.remove]); or another
                argument is rejected as by ``Dataset`` (the message names it).
            TypeError: If ``dataset`` is neither an array nor a tuple, or as for ``Dataset``.
            ImportError: If an import-path ``ranking_function`` cannot be imported.
            ExpressionParseError: If ``ground_truth`` does not parse.

        See Also:
            - [add_from_samplers][SRToolkit.dataset.benchmark.Benchmark.add_from_samplers]: add a
              synthetic task from samplers.
            - [add_dataset_instance][SRToolkit.dataset.benchmark.Benchmark.add_dataset_instance]:
              add an already built Dataset.
        """
        if dataset_name is None:
            index = len(self.datasets) + 1
            while f"{self.benchmark_name}_{index}" in self.datasets:
                index += 1
            dataset_name = f"{self.benchmark_name}_{index}"

        # Fail fast before any cache files are written, mirroring add_dataset_instance.
        if dataset_name in self.datasets:
            raise ValueError(f"[Benchmark.add_dataset] Dataset '{dataset_name}' already exists in the benchmark.")
        budget = _as_budget(budget)

        # Validate the task (background knowledge, required constraints) before anything is written.
        # Array data is checked against the library too (dataset is ignored when data_source is given).
        X = y = None
        if data_source is None:
            if isinstance(dataset, np.ndarray):
                X = dataset
            elif isinstance(dataset, tuple) and len(dataset) == 2 and isinstance(dataset[0], np.ndarray):
                X = dataset[0]
                y = dataset[1] if isinstance(dataset[1], np.ndarray) else None  # a non-array y raises below
        bk, required, settings = _resolve_task(
            {
                "symbol_library": symbol_library,
                "samplers": samplers,
                "variables": variables,
                "target": target,
                "named_constants": named_constants,
                "description": description,
                "constant_bounds": constant_bounds,
                "default_constant": default_constant,
                "reference_grammar": reference_grammar,
                "constraints": advisory_constraints,
            },
            max_constants,
            max_expr_length,
            required_constraints,
            settings,
            ranking_resample,
        )
        _check_xy(X, y, _count_variables(bk.symbol_library), "X", "y", where="Benchmark.add_dataset")
        try:
            gt = _as_ground_truth(ground_truth, bk.symbol_library, cast(Constant, bk.default_constant))
        except (TypeError, ValueError) as e:
            raise type(e)(f"[Benchmark.add_dataset] {e}") from None
        try:
            ranking = build_ranking(ranking_function)
        except ValueError as e:
            raise ValueError(f"[Benchmark.add_dataset] {e}") from None
        # A ranking that needs targets generates y from the ground truth for a bare X or a SampleSource:
        # its free constants need fixed values, checked here before anything is written.
        parameters = None
        # A SampleSource generates y, also as one of a FallbackSource's sources.
        sources = [s for top in (data_source, test_source) for s in (top, *getattr(top, "sources", []))]
        generates_y = any(isinstance(s, SampleSource) for s in sources) or (
            data_source is None and isinstance(dataset, np.ndarray)
        )
        if ranking.needs_targets and gt is not None and generates_y:
            parameters = _ground_truth_parameters(gt, f"[Benchmark.add_dataset] Dataset '{dataset_name}'")
        symbol_library = bk.symbol_library
        if dataset is None and data_source is None:
            raise ValueError(
                "[Benchmark.add_dataset] Give the data ('dataset') or a 'data_source' to generate it from; "
                "without either the dataset could never be loaded."
            )

        merged_metadata = copy.deepcopy(self.metadata)
        if dataset_metadata:
            merged_metadata.update(dataset_metadata)

        entry: dict[str, Any] = {
            "format_version": 6,
            "dataset_name": dataset_name,
            "benchmark": self.benchmark_name,
            "version": self.version,
            "ranking_function": ranking_function,
            "budget": budget.to_dict(),
            "success_threshold": success_threshold,
            "seed": seed,
            "dataset_metadata": merged_metadata,
            "original_equation": original_equation,
            "settings": settings.to_dict(),
            "ranking_resample": ranking_resample,
            "ground_truth": None if gt is None else list(gt.tokens),
            "ground_truth_constants": (
                [c.to_dict() for c in sorted(gt.free_constants, key=lambda c: c.label or "")]
                if gt is not None and gt.free_constants
                else None
            ),
            "background_knowledge": bk.to_dict(),
            "required_constraints": [c.to_dict() for c in required],
            # Samplers and array data are validated to match the library's variables.
            "num_variables": _count_variables(symbol_library),
        }
        if test_source is not None:
            entry["test"] = {"data_source": test_source.to_dict()}

        if gt is None:
            if ranking.needs_ground_truth:
                raise ValueError(
                    f"[Benchmark.add_dataset] Ranking '{ranking.name}' needs a ground truth; provide 'ground_truth'."
                )
            if ranking.needs_targets and generates_y:
                raise ValueError(
                    f"[Benchmark.add_dataset] Ranking '{ranking.name}' needs targets, which are computed from the "
                    "ground truth for a bare ndarray dataset or a SampleSource; provide 'ground_truth'."
                )

        # Resolve the data source / write the arrays.
        if data_source is not None:
            # Lazy: the cache layer materialises X (and y) on first use; nothing written here.
            entry["data_source"] = data_source.to_dict()
        else:
            entry["data_source"] = None
            if isinstance(dataset, np.ndarray):
                if ranking.needs_targets:
                    assert gt is not None  # checked above
                    try:
                        y = compile_expr(gt)(dataset, parameters)
                    except Exception as e:
                        raise ValueError(
                            f"[Benchmark.add_dataset] Could not evaluate the ground truth. Original error: {e}"
                        ) from e
                    _save_arrays_to_cache(self.benchmark_name, self.version, dataset_name, dataset, y)
                else:
                    _save_arrays_to_cache(self.benchmark_name, self.version, dataset_name, dataset)

            elif isinstance(dataset, tuple):
                if (
                    len(dataset) != 2
                    or not isinstance(dataset[0], np.ndarray)
                    or not isinstance(dataset[1], np.ndarray)
                ):
                    raise ValueError(
                        "[Benchmark.add_dataset] When the dataset argument is a tuple, it must be (X, y) "
                        "with both values numpy arrays."
                    )
                _save_arrays_to_cache(self.benchmark_name, self.version, dataset_name, dataset[0], dataset[1])
            else:
                raise TypeError(
                    "[Benchmark.add_dataset] 'dataset' must be an ndarray X or an (X, y) tuple of ndarrays, "
                    f"got {type(dataset).__name__}."
                )

        self.datasets[dataset_name] = entry

    def add_from_samplers(
        self,
        ground_truth: list[str] | Expression,
        samplers: Sequence[Sampler | tuple[float, float]] | Mapping[str, Sampler | tuple[float, float]] | None = None,
        symbol_library: SymbolLibrary | None = None,
        n_samples: int = 10000,
        seed: int | None = None,
        ranking_function: str = "rmse",
        dataset_name: str | None = None,
        original_equation: str | None = None,
        success_threshold: float | None = None,
        budget: Budget | int | None = None,
        dataset_metadata: dict | None = None,
        variables: Mapping[str, VariableInfo] | None = None,
        target: VariableInfo | None = None,
        named_constants: Mapping[str, VariableInfo] | None = None,
        description: str | None = None,
        constant_bounds: tuple[float, float] | None = None,
        default_constant: Constant | None = None,
        reference_grammar: Grammar | None = None,
        max_constants: int | None = None,
        max_expr_length: int | None = None,
        required_constraints: Iterable[ExpressionConstraint] | None = None,
        advisory_constraints: Iterable[ExpressionConstraint] | None = None,
        settings: Settings | None = None,
        ranking_resample: bool = False,
    ) -> None:
        """Add a synthetic dataset given by a ground truth and one sampler per variable.

        The data is drawn from the samplers (``y`` computed from ``ground_truth`` if the ranking
        needs targets) when the dataset is first built by
        [create_dataset][SRToolkit.dataset.benchmark.Benchmark.create_dataset], and cached then;
        nothing is written here.

        Args:
            ground_truth: Ground-truth expression as a token list or an
                [Expression][SRToolkit.utils.expression.Expression] with its specs; with a ranking
                that needs targets (``"rmse"``), every free constant needs a fixed value.
            samplers: One [Sampler][SRToolkit.dataset.sampling.Sampler] or ``(low, high)`` pair
                per variable, as for ``Dataset``.
            symbol_library: Token vocabulary. ``None`` uses the library of an ``Expression`` ground
                truth, and for a token list
                [default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols]
                with one variable per sampler.
            n_samples: Number of rows to generate.
            seed: Seed of the data generation and default seed of the dataset, as for
                ``add_dataset``. ``None`` gives unreproducible data (drawn on the first build;
                later builds read the cache).
            ranking_function: As for ``add_dataset``.
            dataset_name: Name of the entry. ``None``: as for ``add_dataset``.
            original_equation: Human-readable answer; ``None`` derives it from ``ground_truth``.
            success_threshold: Error threshold for success. ``None``: the ranking's default, as
                for ``Dataset``.
            budget: When each run ends, as for [Dataset][SRToolkit.dataset.dataset.Dataset].
            dataset_metadata: Dataset-level metadata, merged over the benchmark's metadata.
            variables: Information per variable, as for
                [Dataset][SRToolkit.dataset.dataset.Dataset].
            target: Information about the target, as for ``Dataset``.
            named_constants: Information per named constant, as for ``Dataset``.
            description: Free text about the task, as for ``Dataset``.
            constant_bounds: Range of the default spec, as for ``Dataset``.
            default_constant: The default spec of free constants, as for ``Dataset``.
            reference_grammar: A grammar an approach may start from, as for ``Dataset``.
            max_constants: Limit on free constants, as for ``Dataset`` (negative: no limit;
                ``None``: 8, unless ``required_constraints`` lists a ``MaxConstants``).
            max_expr_length: Limit on symbols, as for ``Dataset`` (negative or ``None``: no limit).
            required_constraints: Further constraints every expression must satisfy, as for
                ``Dataset``.
            advisory_constraints: Hints about the search space, as for ``Dataset``.
            settings: Settings of the evaluator, ranking and parameter estimation, as for
                ``Dataset``.
            ranking_resample: Resample the ranking's randomness each run, as for ``Dataset``.

        Raises:
            ValueError: If ``samplers`` is ``None`` or empty, or as for
                [add_dataset][SRToolkit.dataset.benchmark.Benchmark.add_dataset].
            TypeError: As for ``add_dataset``.
            ImportError: As for ``add_dataset``.
            ExpressionParseError: As for ``add_dataset``.

        See Also:
            - [Dataset.from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers]: the same
              for a single dataset, built at once; gives the same ``X`` and ``y`` for the same
              seed and arguments.
            - [add_dataset][SRToolkit.dataset.benchmark.Benchmark.add_dataset]: add a task from
              arrays or a data source.

        Examples:
            >>> from SRToolkit.dataset.sampling import UniformSampling
            >>> bm = Benchmark("BM")
            >>> bm.add_from_samplers(["X_0", "+", "X_1"], [UniformSampling(0, 5), UniformSampling(0, 5)],
            ...     dataset_name="add", n_samples=100, seed=0)
            >>> bm.list_datasets(verbose=False)
            ['add']
        """
        if not samplers:
            raise ValueError(
                "[Benchmark.add_from_samplers] 'samplers' must be non-empty (one sampler per input variable)."
            )
        if symbol_library is None:
            symbol_library = (
                ground_truth.symbol_library
                if isinstance(ground_truth, Expression)
                else SymbolLibrary.default_symbols(len(samplers))
            )

        self.add_dataset(
            symbol_library=symbol_library,
            dataset=None,
            dataset_name=dataset_name,
            ranking_function=ranking_function,
            budget=budget,
            ground_truth=ground_truth,
            original_equation=original_equation,
            success_threshold=success_threshold,
            seed=seed,
            dataset_metadata=dataset_metadata,
            samplers=samplers,
            data_source=SampleSource(n_samples=n_samples, seed=seed),
            variables=variables,
            target=target,
            named_constants=named_constants,
            description=description,
            constant_bounds=constant_bounds,
            default_constant=default_constant,
            reference_grammar=reference_grammar,
            max_constants=max_constants,
            max_expr_length=max_expr_length,
            required_constraints=required_constraints,
            advisory_constraints=advisory_constraints,
            settings=settings,
            ranking_resample=ranking_resample,
        )

    def create_dataset(
        self,
        dataset_name: str,
        n_samples: int | None = None,
        seed: int | None = None,
    ) -> Dataset:
        """Build the dataset stored under ``dataset_name``.

        Every call returns an independent [Dataset][SRToolkit.dataset.dataset.Dataset]. The first
        build of an entry may download or generate its data, which is then kept in the data cache.

        Args:
            dataset_name: Name of the entry.
            n_samples: If given, draw this many fresh training rows from the entry's samplers
                instead of using the stored data, which is not changed. The result is named
                ``"<dataset_name>_<hash>"`` (``<hash>`` identifies its data, all splits), so saving it
                never touches the stored data. A stored test split is kept as it is, and the
                result saves and reloads with the same data.
            seed: Seed of the fresh draw; ``None`` gives different data, and name, each time.

        Returns:
            The dataset with its data, ground truth and metadata.

        Raises:
            ValueError: If ``dataset_name`` is not in the benchmark, ``n_samples`` is less than 1,
                or ``n_samples`` is given and the dataset has no samplers or the fresh draw fails
                (as for [Dataset.resample][SRToolkit.dataset.dataset.Dataset.resample]).
            FileNotFoundError: If the entry's data is not in the cache and it has no data source
                (e.g. its JSON was copied without the data; save with ``share.save`` instead).
            ImportError: If a class named in the saved configuration (e.g. a sampler) cannot be imported.
            TypeError: As for [Dataset.from_dict][SRToolkit.dataset.dataset.Dataset.from_dict].

        See Also:
            - [list_datasets][SRToolkit.dataset.benchmark.Benchmark.list_datasets]: the names to
              build.
            - [Dataset.resample][SRToolkit.dataset.dataset.Dataset.resample]: new data for a built
              dataset.
            - [Dataset.resample_test][SRToolkit.dataset.dataset.Dataset.resample_test]: a fresh
              test split, named the same way.

        Examples:
            >>> from SRToolkit.dataset.sampling import UniformSampling
            >>> bm = Benchmark("BM")
            >>> bm.add_dataset_instance("add", Dataset.from_samplers(["X_0", "+", "X_1"],
            ...     [UniformSampling(0, 5), UniformSampling(0, 5)], n_samples=100, seed=0))
            >>> bm.create_dataset("add").X.shape
            (100, 2)
            >>> bm.create_dataset("add", n_samples=10, seed=0).dataset_name.startswith("add_")
            True
        """
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset {dataset_name} not found")

        if n_samples is not None:
            if n_samples < 1:
                raise ValueError(f"[Benchmark.create_dataset] n_samples must be at least 1, got {n_samples}.")
            entry = self.datasets[dataset_name]
            samplers = entry["sr_dataset"].samplers if "sr_dataset" in entry else _config_samplers(entry)
            if samplers is None:
                raise ValueError(f"[Benchmark.create_dataset] Cannot resample '{dataset_name}': no samplers defined.")
            dataset = self._create_from_entry(entry).resample_inplace(n_samples, seed=seed)
            # The other splits' sources would regenerate them under the new name (a UrlSource has no
            # file for it), so they keep their arrays only, as in Dataset.resample_test.
            for split in (dataset.test, *dataset.aux_data.values()):
                if split is not None:
                    split.data_source = None
            dataset.dataset_name = f"{dataset_name}_{_data_hash(dataset)}"
            return dataset

        # Loading canonical data: materialisation is driven entirely by each dataset's
        # ``data_source`` — the built-ins use a FallbackSource that downloads the canonical
        # archive once and regenerates from samplers only if the download is unavailable.
        return self._create_from_entry(self.datasets[dataset_name])

    def _create_from_entry(self, entry: dict) -> Dataset:
        """Create a Dataset from an entry dict."""
        if "sr_dataset" in entry:
            return copy.deepcopy(entry["sr_dataset"])
        try:
            return Dataset.from_dict(entry)
        except FileNotFoundError as e:
            raise FileNotFoundError(
                f"[Benchmark.create_dataset] The data of '{entry.get('dataset_name')}' is not in the cache: {e} "
                "To move a benchmark with its data, use SRToolkit.share.save and SRToolkit.share.load."
            ) from e
        except ValueError as e:
            # Name the benchmark entry; other exception types pass through as Dataset.from_dict raises them.
            raise ValueError(
                f"[Benchmark.create_dataset] Could not create dataset '{entry.get('dataset_name')}' from its entry: {e}"
            ) from e

    def list_datasets(self, verbose: bool = True, num_variables: int = -1) -> list[str]:
        """Return the names of the datasets, optionally printing a line per dataset.

        Nothing is built.

        Args:
            verbose: If ``True``, print one line per dataset with its name, number of variables
                and equation.
            num_variables: Only return datasets with this many input variables; negative for all.

        Returns:
            The dataset names, sorted by number of variables, then by name, with numbers in
            names compared as numbers (``NG-9`` before ``NG-10``).

        See Also:
            - [create_dataset][SRToolkit.dataset.benchmark.Benchmark.create_dataset]: build a
              dataset by name.

        Examples:
            >>> from SRToolkit.dataset import Feynman
            >>> benchmark = Feynman()
            >>> len(benchmark.list_datasets(num_variables=2, verbose=False))
            15
            >>> benchmark.list_datasets(num_variables=8, verbose=False)
            ['II.36.38']
        """
        datasets = [
            dataset_name
            for dataset_name in self.datasets
            if num_variables < 0 or self.datasets[dataset_name]["num_variables"] == num_variables
        ]
        datasets = sorted(
            datasets,
            key=lambda dataset_name: (
                self.datasets[dataset_name]["num_variables"],
                [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", dataset_name)],
            ),
        )

        if verbose:
            part1 = []
            part2 = []
            part3 = []
            max_length_1 = 0
            max_length_2 = 0
            for d in datasets:
                nv = self.datasets[d]["num_variables"]
                variable_str = "1 variable" if nv == 1 else f"{nv} variables"
                part1.append(d + ":")
                part2.append(variable_str)
                entry = self.datasets[d]
                if "sr_dataset" in entry:
                    equation = entry["sr_dataset"].original_equation
                elif entry.get("original_equation") is not None or entry.get("ground_truth") is None:
                    equation = entry.get("original_equation")
                else:
                    bk = entry.get("background_knowledge") or {}
                    target = bk.get("target")
                    equation = _derive_equation(
                        entry["ground_truth"],
                        {k: VariableInfo.from_dict(v) for k, v in (bk.get("variables") or {}).items()},
                        VariableInfo.from_dict(target) if target is not None else None,
                    )
                part3.append(equation)
                if len(d) + 1 > max_length_1:
                    max_length_1 = len(d) + 1
                if len(variable_str) > max_length_2:
                    max_length_2 = len(variable_str)

            for p1, p2, p3 in zip(part1, part2, part3):
                line = f"{p1:<{max_length_1}} {p2:<{max_length_2}}"
                print(line.rstrip() if p3 is None else f"{line}, Expression: {p3}")
        return datasets

    def to_dict(self) -> dict:
        """Return the benchmark's configuration as a JSON-safe dictionary.

        The data is not embedded: it stays in the data cache, and arrays of datasets added with
        [add_dataset_instance][SRToolkit.dataset.benchmark.Benchmark.add_dataset_instance] are
        written there as by [Dataset.to_dict][SRToolkit.dataset.dataset.Dataset.to_dict], which
        never replaces cached data.

        Returns:
            The benchmark's name, version, metadata and dataset entries.

        Raises:
            ValueError: As for ``Dataset.to_dict``, e.g. if the data cache holds other data under
                the name of a dataset added with ``add_dataset_instance``.

        See Also:
            - [from_dict][SRToolkit.dataset.benchmark.Benchmark.from_dict]: the inverse.
            - [share.save][SRToolkit.share.save]: save the configuration together with the data.
        """
        datasets_out = {}
        for name, entry in self.datasets.items():
            if "sr_dataset" in entry:
                datasets_out[name] = {**entry["sr_dataset"].to_dict(), "num_variables": entry["num_variables"]}
            else:
                datasets_out[name] = {k: v for k, v in entry.items() if k != "sr_dataset"}

        return {
            "format_version": 2,
            "type": "Benchmark",
            "benchmark_name": self.benchmark_name,
            "version": self.version,
            "metadata": self.metadata,
            "datasets": datasets_out,
        }

    @classmethod
    def from_dict(cls, d: dict | str | Path) -> "Benchmark":
        """Reconstruct a Benchmark from a config dict or a saved JSON file.

        Load ``.zip`` archives with [share.load][SRToolkit.share.load].

        Args:
            d: A dict produced by [to_dict][SRToolkit.dataset.benchmark.Benchmark.to_dict],
                or a path to a JSON file.

        Returns:
            A [Benchmark][SRToolkit.dataset.benchmark.Benchmark].

        Raises:
            ValueError: If ``d`` is a ``.zip`` path.

        See Also:
            - [to_dict][SRToolkit.dataset.benchmark.Benchmark.to_dict]: the dictionary read here.
            - [share.load][SRToolkit.share.load]: load a benchmark saved with its data.
        """
        if isinstance(d, (str, Path)):
            if str(d).endswith(".zip"):
                raise ValueError(
                    "[Benchmark.from_dict] Received a '.zip' path. Load archives with SRToolkit.share.load(path)."
                )
            with open(d) as f:
                dd = json.load(f)
        else:
            dd = d

        if "benchmark_name" not in dd:
            raise ValueError("[Benchmark.from_dict] The dictionary has no 'benchmark_name'.")
        benchmark_name = dd["benchmark_name"]
        version = dd.get("version", "1.0.0")
        metadata = dd.get("metadata", {})

        b = cls(benchmark_name, version=version, metadata=metadata)

        for name, entry in dd.get("datasets", {}).items():
            # Store a copy of the entry (the caller's dict is not changed); materialisation is lazy
            # via create_dataset.
            entry = copy.deepcopy(entry)
            b.datasets[name] = entry
            if "num_variables" not in entry:  # configs written before to_dict kept num_variables
                bk = entry.get("background_knowledge")
                library = bk["symbol_library"] if isinstance(bk, dict) else entry["symbol_library"]
                entry["num_variables"] = _count_variables(SymbolLibrary.from_dict(library))

        return b
