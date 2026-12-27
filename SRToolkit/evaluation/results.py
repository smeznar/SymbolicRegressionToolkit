"""Results of symbolic regression experiments and their post-processing.

Contains [Results][SRToolkit.evaluation.results.Results], a container for the
[EvalResult][SRToolkit.utils.types.EvalResult] of each experiment, and
[ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter], the base class for augmenters that
add post-hoc information to results. Concrete augmenters are in
[result_augmentation][SRToolkit.evaluation.result_augmentation].

Results come from [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]
or [Dataset.evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach], are saved
and loaded as JSON, and can be rebuilt from a checkpoint file with
[from_checkpoint][SRToolkit.evaluation.results.Results.from_checkpoint].
"""

import copy
import json
import operator
import os
import uuid
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import Any, ClassVar, Literal, Self

import numpy as np

from SRToolkit.bundle._relocate import _import_class
from SRToolkit.utils.free_constants import Constant
from SRToolkit.utils.serialization import from_json_safe
from SRToolkit.utils.symbol_library import SymbolLibrary
from SRToolkit.utils.types import EvalResult, ModelResult, RunHistory, RunSummary

# Above this many models, _add_results warns that the results may not fit in memory or a loadable file.
_LARGE_RUN_MODELS = 1_000_000


class ResultAugmenter(ABC):
    """Base class for augmenters, which add post-hoc information to finished results.

    Subclasses implement
    [write_results][SRToolkit.evaluation.results.ResultAugmenter.write_results] and may override
    the ``format_*`` methods to control how
    [print_results][SRToolkit.evaluation.results.Results.print_results] shows their data, and
    [sort_key][SRToolkit.evaluation.results.ResultAugmenter.sort_key] to let
    [top_models][SRToolkit.utils.types.EvalResult.top_models] sort by it. Apply
    augmenters with [Results.augment][SRToolkit.evaluation.results.Results.augment]; ready-made
    ones are in [result_augmentation][SRToolkit.evaluation.result_augmentation].

    Args:
        name: Key under which the augmenter's data is stored in the ``augmentations`` of
            [EvalResult][SRToolkit.utils.types.EvalResult] and
            [ModelResult][SRToolkit.utils.types.ModelResult] (see
            [add_augmentation][SRToolkit.utils.types.EvalResult.add_augmentation] for repeated names).

    Attributes:
        name: The key given at construction.
    """

    _type: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Record the subclass's import path as ``_type``."""
        super().__init_subclass__(**kwargs)
        cls._type = f"{cls.__module__}.{cls.__qualname__}"

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def write_results(
        self,
        results: "EvalResult",
    ) -> None:
        """Compute and write augmentation data into *results* and its models.

        Call ``results.add_augmentation(self.name, data, self._type)`` for experiment-level
        data and ``model.add_augmentation(self.name, data, self._type)`` for per-model data
        (``_type`` is set automatically for each subclass). ``data`` may hold only values that can
        be saved (see [serialization][SRToolkit.utils.serialization]), or saving the results raises
        ``TypeError``.

        Args:
            results: The [EvalResult][SRToolkit.utils.types.EvalResult] to augment.
        """

    def to_dict(self, base_path: str, name: str) -> dict:
        """Return the augmenter's configuration as a dictionary.

        An optional hook, paired with
        [from_dict][SRToolkit.evaluation.results.ResultAugmenter.from_dict]; SRToolkit does not
        call it. Override it to make the augmenter savable; the default raises
        ``NotImplementedError``.

        Args:
            base_path: Directory where the augmenter may save data too large for the dictionary.
            name: Identifier for such files.

        Returns:
            A dictionary from which ``from_dict`` recreates the augmenter.

        Raises:
            NotImplementedError: If the subclass does not implement this method.

        See Also:
            - [to_json_safe][SRToolkit.utils.serialization.to_json_safe]: encode arrays and tuples
              in the dictionary.
        """
        raise NotImplementedError(
            "to_dict is not implemented for this augmenter. "
            "Override this method if your augmenter supports serialization."
        )

    @classmethod
    def format_eval_result(cls, data: dict[str, Any]) -> str:
        """Return the text that ``print_results`` shows for experiment-level data.

        Args:
            data: The data this augmenter stored (includes the ``_type`` key).

        Returns:
            The formatted text; an empty string prints nothing. The default gives one indented
            ``key: value`` line per entry, without ``_type``.
        """
        return "\n".join(f"  {k}: {v}" for k, v in data.items() if k != "_type")

    @classmethod
    def format_model_result(cls, data: dict[str, Any]) -> str:
        """Return the text that ``print_results`` shows for one model's data.

        Args:
            data: The data this augmenter stored (includes the ``_type`` key).

        Returns:
            The formatted text, on one line; an empty string prints nothing. The default gives
            ``key=value`` pairs joined by ``", "``, without ``_type``.
        """
        parts = [f"{k}={v}" for k, v in data.items() if k != "_type"]
        return ", ".join(parts)

    @classmethod
    def sort_key(cls, data: dict[str, Any]) -> float:
        """Return the number by which ``top_models(by=<name>)`` sorts a model, lowest first.

        Args:
            data: The data this augmenter stored on the model (includes the ``_type`` key).

        Returns:
            The number; ``nan`` puts the model after those with a value.

        Raises:
            NotImplementedError: If the subclass does not implement this method.

        See Also:
            - [top_models][SRToolkit.utils.types.EvalResult.top_models]: the sorted models.
        """
        raise NotImplementedError(f"{cls.__name__} has no sort_key, so models cannot be sorted by its data.")

    @staticmethod
    def from_dict(data: dict) -> "ResultAugmenter":
        """Recreate an augmenter from the output of its ``to_dict``.

        An optional hook, like
        [to_dict][SRToolkit.evaluation.results.ResultAugmenter.to_dict]. Override it to make the
        augmenter loadable; the default raises ``NotImplementedError``.

        Args:
            data: A dictionary returned by ``to_dict``.

        Returns:
            An augmenter with the saved configuration.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        raise NotImplementedError(
            "from_dict is not implemented for this augmenter. "
            "Override this method if your augmenter supports serialization."
        )


class Results:
    """The results of one or more symbolic regression experiments, one per experiment.

    Usually obtained from
    [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]. Behaves like a
    list of [EvalResult][SRToolkit.utils.types.EvalResult] (indexing, iteration, ``len``); ``+`` and
    ``+=`` merge results, for example of several runs of a benchmark. Merging warns
    (``UserWarning``) when results of one dataset were scored on different test data, e.g. because
    its test split changed between the runs: their test scores are not comparable.

    Attributes:
        results: List of [EvalResult][SRToolkit.utils.types.EvalResult] instances, one per
            experiment, in the order they were added.

    Examples:
        >>> from SRToolkit.evaluation import Evaluator
        >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
        >>> y = np.array([3, 0, 3, 11])
        >>> se = Evaluator(X, y, seed=42)
        >>> _ = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
        >>> results = se.get_results(top_k=1)
        >>> len(results)
        1
        >>> for result in results:
        ...     print(result.best_expr, result.min_error < 1e-6)
        C*X_1-X_0 True
    """

    def __init__(self):
        self.results = list()

    def _add_results(
        self,
        models: Sequence[ModelResult],
        history: RunHistory,
        top_k: int,
        success_threshold: float | None,
        approach_name: str,
        metadata: dict | None,
        default_constant: Constant | None,
        stop_reason: str | None,
        summary: RunSummary | None,
        limits: list[dict[str, Any]],
        symbol_library: SymbolLibrary | None,
    ) -> None:
        """Append one run's results as a new [EvalResult][SRToolkit.utils.types.EvalResult].

        Internal step of ``Evaluator.get_results`` and ``from_checkpoint``.
        Arguments are stored in the matching ``EvalResult`` fields, except that
        ``metadata["dataset_name"]`` moves to ``EvalResult.dataset_name`` and
        ``success_threshold=None`` means no result counts as successful. With a ``summary``,
        ``models`` and ``history`` are empty; without one, warns
        (``UserWarning``) above 1,000,000 models.
        """
        dataset_name = None
        remaining_metadata = None
        if metadata is not None and "dataset_name" in metadata:
            dataset_name = metadata["dataset_name"]
            remaining_metadata = {key: value for key, value in metadata.items() if key != "dataset_name"}
            if len(remaining_metadata) == 0:
                remaining_metadata = None
        elif metadata is not None:
            remaining_metadata = metadata

        if summary is None and len(models) > _LARGE_RUN_MODELS:
            warnings.warn(
                f"[Results._add_results] Keeping all {len(models)} models of this run may not fit in memory or in a "
                "results file that can be loaded again; use keep_all_models=False to keep the top models and a "
                "summary instead.",
                UserWarning,
                stacklevel=3,  # the caller of get_results or from_checkpoint
            )
        results_obj = EvalResult(
            all_models=list(models),
            history=history,
            approach_name=approach_name,
            success_threshold=success_threshold,
            top_k=top_k,
            dataset_name=dataset_name,
            metadata=remaining_metadata,
            default_constant=default_constant,
            stop_reason=stop_reason,
            summary=summary,
            limits=copy.deepcopy(limits),
            symbol_library=symbol_library,
        )

        self.results.append(results_obj)

    def print_results(
        self,
        experiment_number: int | None = None,
        detailed: bool = False,
        model_scope: Literal["best", "top", "pareto", "all"] = "pareto",
        augmentations: list[str] | None = None,
    ):
        """Print a summary of each result.

        With *detailed*, also prints the result's metadata (e.g. the dataset's description and citation) and
        its models; a model whose error improved after the search also shows the error the search
        found, as ``(search: ...)``. Augmentation data is shown as formatted by the augmenter that
        added it. A run that is not [deterministic][SRToolkit.utils.types.EvalResult] is marked as
        not reproducible. A single-pass run (``single_pass``) is marked as such, and so is any other
        run in which the targets were read (``targets_accessed``).

        Args:
            experiment_number: Index of the experiment to print, as for ``results[i]``. ``None``
                prints all.
            detailed: If ``True``, also print the metadata and the models of ``model_scope``.
            model_scope: Which models to print when *detailed*: ``"pareto"`` those on the
                [Pareto front][SRToolkit.utils.types.EvalResult.pareto_front], ``"best"`` the best
                one, ``"top"`` the top-k, ``"all"`` all evaluated models.
            augmentations: Names of the augmenters whose data to show. ``None`` shows all.

        Raises:
            TypeError: If ``experiment_number`` is not an integer.
            IndexError: If ``experiment_number`` is out of range.
            ValueError: If ``model_scope`` is not one of its values, or if *detailed* and
                ``model_scope="all"`` and a result to print keeps only its top models (it has a
                [summary][SRToolkit.utils.types.EvalResult]).

        Examples:
            >>> from SRToolkit.evaluation import Evaluator
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> se = Evaluator(X, np.array([3, 0, 3, 11]), seed=42)
            >>> _ = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
            >>> se.get_results(top_k=1).print_results(detailed=True)  # doctest: +ELLIPSIS
            === Experiment 1/1 ===
            Best expression: C*X_1-X_0
            Error: ...
            Evaluated: 1 expressions | Calls: 1 | Success: ...
            Stopped: ...
            <BLANKLINE>
            Models:
              C*X_1-X_0  (error=..., params=...)
            <BLANKLINE>
        """
        if model_scope not in ("best", "top", "pareto", "all"):
            raise ValueError(
                f"[Results.print_results] model_scope must be 'best', 'top', 'pareto' or 'all', got {model_scope!r}."
            )
        selected = self.results if experiment_number is None else [self[experiment_number]]
        if detailed and model_scope == "all" and any(result.summary is not None for result in selected):
            raise ValueError(
                "[Results.print_results] model_scope='all' needs all models, but a result keeps only its top "
                "models (keep_all_models=False); open its checkpoint to reach all of them."
            )
        if experiment_number is None:
            for i, result in enumerate(self.results):
                print(f"=== Experiment {i + 1}/{len(self.results)} ===")
                Results._print_result_(result, detailed, model_scope, augmentations)
                print()
        else:
            Results._print_result_(selected[0], detailed, model_scope, augmentations)

    @staticmethod
    def _print_result_(
        result: EvalResult,
        detailed: bool = False,
        model_scope: Literal["best", "top", "pareto", "all"] = "pareto",
        augmentations_filter: list[str] | None = None,
    ):
        def _augmenter_class(data: dict) -> type[ResultAugmenter]:
            # Data of an augmenter that cannot be imported is shown in the default format.
            type_str = data.get("_type")
            if not isinstance(type_str, str):
                return ResultAugmenter
            try:
                return _import_class(type_str, "augmenter", ResultAugmenter)
            except (ImportError, TypeError):
                return ResultAugmenter

        # --- Core info ---
        if result.dataset_name is not None:
            print(f"Dataset: {result.dataset_name}")
        if result.approach_name != "":
            print(f"Approach: {result.approach_name}")
        print(f"Best expression: {result.best_expr}")
        print(f"Error: {result.min_error}")
        print(
            f"Evaluated: {result.num_evaluated} expressions | Calls: {result.evaluation_calls} | Success: {result.success}"
        )
        if result.stop_reason is not None:
            print(f"Stopped: {result.stop_reason}")
        if result.wall_time is not None:
            print(f"Wall time: {result.wall_time:.3f}s")
        if not result.deterministic:
            print("Not reproducible: a rerun may give other scores.")
        if result.single_pass:
            print("Single pass: the expressions were computed from the targets.")
        elif result.targets_accessed:
            print("Read the targets: the budget does not cover all use of y.")
        if detailed and result.metadata:
            print("Metadata:")
            for key, value in result.metadata.items():
                print(f"  {key}: {value}")
        print()

        # --- Resolve which augmenter keys to show ---
        eval_aug_keys = list(result.augmentations.keys())
        if augmentations_filter is not None:
            eval_aug_keys = [k for k in eval_aug_keys if k in augmentations_filter]

        # --- Experiment-level augmentation sections ---
        for key in eval_aug_keys:
            data = result.augmentations[key]
            text = _augmenter_class(data).format_eval_result(data)
            if text:
                print(f"--- {key} ---")
                print(text)

        # --- Per-model output ---
        if detailed:
            # Pick model list based on scope
            if model_scope == "best":
                models = result.top_models(1)
            elif model_scope == "top":
                models = result.top_models()
            elif model_scope == "pareto":
                models = result.pareto_front()
            else:
                models = result.all_models

            if models:
                print()
                print("Models:")
                for model in models:
                    parts = [f"error={model.best_error:.6g}"]
                    if model.best_error != model.error:
                        parts[0] += f" (search: {model.error:.6g})"
                    if model.best_parameters is not None:
                        parts.append(f"params={np.round(model.best_parameters, 4).tolist()}")
                    expr_str = "".join(model.expr)
                    print(f"  {expr_str}  ({', '.join(parts)})")

                    # Model-level augmentations
                    model_aug_keys = list(model.augmentations.keys())
                    if augmentations_filter is not None:
                        model_aug_keys = [k for k in model_aug_keys if k in augmentations_filter]
                    for key in model_aug_keys:
                        data = model.augmentations[key]
                        text = _augmenter_class(data).format_model_result(data)
                        if text:
                            print(f"    {key}: {text}")

    def augment(
        self, augmenters: list[ResultAugmenter] | ResultAugmenter, experiment_number: int | None = None
    ) -> None:
        r"""Apply augmenters to all results or to one.

        Augmenters add post-hoc information such as LaTeX forms, simplified expressions or
        test-set metrics. An augmenter that raises is skipped for that result with a
        ``UserWarning``; the others still run, and any data it wrote before raising stays.

        Args:
            augmenters: One [ResultAugmenter][SRToolkit.evaluation.results.ResultAugmenter] or a
                list of them, applied in order.
            experiment_number: Index of the experiment to augment, as for ``results[i]``. ``None``
                augments all.

        Raises:
            TypeError: If ``experiment_number`` is not an integer.
            IndexError: If ``experiment_number`` is out of range.

        See Also:
            - [result_augmentation][SRToolkit.evaluation.result_augmentation]: ready-made augmenters.

        Examples:
            >>> from SRToolkit.evaluation import Evaluator
            >>> from SRToolkit.evaluation.result_augmentation import ExpressionToLatex
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> se = Evaluator(X, np.array([3, 0, 3, 11]), seed=42)
            >>> _ = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
            >>> results = se.get_results(top_k=1)
            >>> results.augment(ExpressionToLatex())
            >>> results[0].augmentations["ExpressionToLatex"]["best_expr_latex"]
            '$C_{0} \\cdot X_{1} - X_{0}$'
        """
        if isinstance(augmenters, ResultAugmenter):
            augmenters = [augmenters]

        if experiment_number is None:
            selected = list(enumerate(self.results))
        else:
            selected = [(experiment_number, self[experiment_number])]
        for index, result in selected:
            for augmenter in augmenters:
                try:
                    augmenter.write_results(result)
                except Exception as e:
                    warnings.warn(
                        f"[Results.augment] Augmenter {augmenter.name} failed on experiment {index}, skipping it: {e}",
                        stacklevel=2,
                    )

    def __add__(self, other: "Results") -> "Results":
        """Return a new Results holding the results of both, these first.

        Warns if their test scores are not comparable, see
        [Results][SRToolkit.evaluation.results.Results].

        Args:
            other: The results to append.

        Returns:
            The new results.
        """
        if not isinstance(other, Results):
            return NotImplemented
        if message := self._test_data_mismatch(other):
            warnings.warn(f"[Results] {message}", UserWarning, stacklevel=2)
        new = Results()
        new.results = self.results + other.results
        return new

    def __iadd__(self, other: "Results") -> Self:
        """Append the results of ``other`` to these.

        Warns if their test scores are not comparable, see
        [Results][SRToolkit.evaluation.results.Results].

        Args:
            other: The results to append.

        Returns:
            self
        """
        if not isinstance(other, Results):
            return NotImplemented
        if message := self._test_data_mismatch(other):
            warnings.warn(f"[Results] {message}", UserWarning, stacklevel=2)
        self.results += other.results
        return self

    def _test_data_mismatch(self, other: "Results") -> str | None:
        """Return a warning if ``other`` has held-out scores on other data than the same scores of a dataset here."""

        def scored_data(results: "Results") -> dict[tuple[str, str], set[str]]:
            # (dataset, augmentation name) -> the hashes of the data HoldoutMetric scored.
            hashes: dict[tuple[str, str], set[str]] = {}
            for result in results:
                for name, data in result.augmentations.items():
                    if result.dataset_name is not None and "data_hash" in data:
                        hashes.setdefault((result.dataset_name, name), set()).add(data["data_hash"])
            return hashes

        here = scored_data(self)
        differing = [key for key, hashes in scored_data(other).items() if key in here and hashes - here[key]]
        if not differing:
            return None
        scores = ", ".join(f"{name!r} of {dataset!r}" for dataset, name in differing)
        return (
            f"Merging results scored on different test data, so these scores are not comparable: {scores}. "
            "To compare them, score all on the same data with results.augment(dataset.holdout_metric()), "
            "which adds the new scores under another name."
        )

    def __getitem__(self, item: int) -> EvalResult:
        """Return the result of the experiment at the given index.

        Args:
            item: An integer index (including NumPy integers); negative indices count from the end.

        Returns:
            The [EvalResult][SRToolkit.utils.types.EvalResult] at that index.

        Raises:
            TypeError: If ``item`` is not an integer (slices included).
            IndexError: If ``item`` is out of range.
        """
        try:
            item = operator.index(item)
        except TypeError:
            raise TypeError(f"[Results.__getitem__] Index must be an integer, got {type(item).__name__}.") from None
        if not -len(self.results) <= item < len(self.results):
            raise IndexError(f"[Results.__getitem__] Index {item} out of range for {len(self.results)} results.")
        return self.results[item]

    def __iter__(self) -> Iterator[EvalResult]:
        """Iterate over the results, in the order they were added.

        Returns:
            An iterator over the [EvalResult][SRToolkit.utils.types.EvalResult]s.
        """
        return iter(self.results)

    def __len__(self) -> int:
        """Return the number of results.

        Returns:
            The number of results.
        """
        return len(self.results)

    def save(self, path: str | os.PathLike) -> None:
        """Save the results as JSON.

        Missing parent directories are created. An existing file is replaced only once the new one
        is fully written, so a crash while saving leaves the previous file (or none). The file has no
        indentation; ``python -m json.tool`` formats it for reading.

        Args:
            path: A ``.json`` file, or a directory (an existing one, or any path without an
                extension), in which ``results.json`` is written. A ``str`` or ``os.PathLike``.

        Raises:
            ValueError: If the path has an extension other than ``.json``.
            TypeError: If a result holds augmentation or ranking data that cannot be saved (see
                [serialization][SRToolkit.utils.serialization]).

        See Also:
            - [load][SRToolkit.evaluation.results.Results.load]: read the saved results back.

        Examples:
            >>> import tempfile
            >>> from SRToolkit.evaluation import Evaluator
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> se = Evaluator(X, np.array([3, 0, 3, 11]), seed=42)
            >>> _ = se.evaluate_expr(["C", "*", "X_1", "-", "X_0"])
            >>> results = se.get_results(top_k=1)
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     results.save(tmpdir + "/my_results")
            ...     loaded = Results.load(tmpdir + "/my_results")
            >>> loaded[0].best_expr
            'C*X_1-X_0'
        """
        if os.path.isdir(path):
            target_file = os.path.join(path, "results.json")
        else:
            _, extension = os.path.splitext(path)

            if extension == "":
                target_file = os.path.join(path, "results.json")
            elif extension.lower() == ".json":
                target_file = os.fspath(path)
            else:
                raise ValueError(f"Invalid file extension '{extension}'. Results must be saved to a '.json' file.")

        target_dir = os.path.dirname(target_file)
        if target_dir and not os.path.isdir(target_dir):
            os.makedirs(target_dir)

        output = {
            "format_version": 1,
            "type": "Results",
            "results": [r.to_dict() for r in self.results],
        }

        # A new file next to the target (unlike mkstemp's, with the usual permissions), then swapped in.
        temp_file = f"{target_file}.{uuid.uuid4().hex}.tmp"
        try:
            with open(temp_file, "x") as f:
                json.dump(output, f, separators=(",", ":"))
            os.replace(temp_file, target_file)
        except BaseException:
            if os.path.exists(temp_file):
                os.remove(temp_file)
            raise

    @staticmethod
    def load(path: str | os.PathLike) -> "Results":
        """Load results previously saved with [save][SRToolkit.evaluation.results.Results.save].

        Args:
            path: A ``.json`` file, or a directory (any path without an extension) holding
                ``results.json``, as for ``save``. A ``str`` or ``os.PathLike``.

        Returns:
            New [Results][SRToolkit.evaluation.results.Results] with the loaded data.

        Raises:
            FileNotFoundError: If the file or directory does not exist.
            ValueError: If the path has an extension other than ``.json``, or the file does not
                hold saved results or has an unsupported ``format_version``.

        See Also:
            - [save][SRToolkit.evaluation.results.Results.save]: write results in this format.
        """
        _, extension = os.path.splitext(path)
        if os.path.isdir(path) or extension == "":
            results_path = os.path.join(path, "results.json")
        elif extension.lower() == ".json":
            results_path = os.fspath(path)
        else:
            raise ValueError(f"Invalid file extension '{extension}'. Results can only be loaded from '.json' files.")

        if not os.path.exists(results_path):
            raise FileNotFoundError(f"Could not find results file at: {results_path}")

        with open(results_path) as f:
            data = json.load(f)

        if not isinstance(data, dict) or data.get("type", "Results") != "Results":
            raise ValueError(f"[Results.load] {results_path} does not hold saved Results.")
        if data.get("format_version", 1) != 1:
            raise ValueError(f"[Results.load] Unsupported format_version: {data.get('format_version')!r}. Expected 1.")

        sr_results = Results()
        sr_results.results = [EvalResult.from_dict(r) for r in data["results"]]
        return sr_results

    @staticmethod
    def from_checkpoint(
        path: str | os.PathLike, approach_name: str = "", top_k: int = 100, keep_all_models: bool = True
    ) -> "Results":
        """Build results from a checkpoint file.

        The models have the errors and constants the search found: constants fitted after it (see
        [Reevaluation][SRToolkit.evaluation.evaluator]) are not in a checkpoint, so ``best_expr`` and
        ``success`` can differ from the run's saved results. The file is opened read-only, so this
        also works while the run goes on (on what was committed) and after a crash. Needs no data; add
        test-data metrics afterwards (see
        [result_augmentation][SRToolkit.evaluation.result_augmentation]).

        Args:
            path: The checkpoint file.
            approach_name: The name of the approach, as for ``get_results``.
            top_k: The number of top models, as for ``get_results``.
            keep_all_models: As for ``get_results``; ``False`` keeps memory use bounded for a
                large run.

        Returns:
            New results with one [EvalResult][SRToolkit.utils.types.EvalResult], with the settings
            (seed, success threshold, default constant, symbol library, metadata, limits) saved by the
            last session.
            ``deterministic`` is ``False`` if the ranking of any session was not deterministic,
            ``targets_accessed`` is ``True`` if the targets were read in any session, and
            ``single_pass`` is ``True`` if a
            [SinglePassApproach][SRToolkit.approaches.approach.SinglePassApproach] made the run;
            the last two are ``None`` if the checkpoint does not say. Unlike
            ``get_results``, ``stop_reason`` is ``"interrupted"`` if none was saved (the run crashed
            or is still going), and ``checkpoint`` refers to the file (its absolute path), so
            [open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint] works.

        Raises:
            FileNotFoundError: If no file exists at ``path``.
            ValueError: If ``keep_all_models`` is ``False`` and ``top_k <= 0``, or the file is not a
                checkpoint of a supported format version.

        See Also:
            - [Evaluator.get_results][SRToolkit.evaluation.evaluator.Evaluator.get_results]:
              results from a live evaluator.
            - [EvalResult.open_checkpoint][SRToolkit.utils.types.EvalResult.open_checkpoint]: reach
              all models of the run through the checkpoint.

        Examples:
            >>> import tempfile
            >>> from SRToolkit.evaluation import Evaluator
            >>> X = np.array([[1, 2], [8, 4], [5, 4], [7, 9]])
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     se = Evaluator(X, np.array([3, 0, 3, 11]), checkpoint=tmpdir + "/run.sqlite")
            ...     _ = se.evaluate_expr(["C", "*", "X_1"])
            ...     se.close()  # as if the process ended here
            ...     results = Results.from_checkpoint(tmpdir + "/run.sqlite")
            >>> results[0].best_expr, results[0].stop_reason
            ('C*X_1', 'interrupted')
        """
        # Imported here: model_store is only needed for this conversion.
        from SRToolkit.evaluation.model_store import ModelStore, _checkpoint_reference

        if not keep_all_models and top_k <= 0:
            raise ValueError(f"[Results.from_checkpoint] keep_all_models=False needs top_k >= 1, got {top_k}.")
        store = ModelStore(path, "read")
        try:
            with store.consistent_read():  # a run going on may commit between the reads
                saved = store.get_header("results", {})
                summary = None
                models: Sequence[ModelResult] = store.models
                if not keep_all_models:
                    models, summary = [], store.summary(top_k)
                results = Results()
                results._add_results(
                    models,
                    store.history if summary is None else RunHistory(),
                    top_k,
                    saved.get("success_threshold"),
                    approach_name,
                    from_json_safe(saved.get("metadata")),
                    Constant.from_dict(saved["default_constant"]),
                    store.get_header("stop_reason", "interrupted"),
                    summary,
                    from_json_safe(store.get_header("limits", [])),
                    None if saved.get("symbol_library") is None else SymbolLibrary.from_dict(saved["symbol_library"]),
                )
                results.results[-1].wall_time = store.get_header("wall_time")
                results.results[-1].deterministic = saved.get("deterministic", True)
                results.results[-1].ranking = saved.get("ranking")
                results.results[-1].targets_accessed = saved.get("targets_accessed")
                results.results[-1].single_pass = saved.get("single_pass")
                results.results[-1].seed = store.get_header("seed")
                results.results[-1].checkpoint = _checkpoint_reference(store, path)
        finally:
            store.close()
        return results
