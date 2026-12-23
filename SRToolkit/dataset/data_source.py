"""Data-source descriptors for symbolic regression datasets.

A [DataSource][SRToolkit.dataset.data_source.DataSource] describes the *origin* of a
dataset's data (where the ``X`` / ``y`` arrays come from). This is a separate
concern from the dataset's *input-distribution spec* (its ``samplers``): the samplers
define what the inputs of the problem look like and power
[resample][SRToolkit.dataset.dataset.Dataset.resample], and remain available no
matter where the data originated.

Four concrete sources ship with the toolkit:

- [UrlSource][SRToolkit.dataset.data_source.UrlSource]: download a ``.zip`` from a URL
  and extract it into the cache.
- [SampleSource][SRToolkit.dataset.data_source.SampleSource]: generate the data by
  drawing ``n_samples`` points from the dataset's ``samplers`` (or the source's own, e.g. for an
  extrapolation test split).
- [FallbackSource][SRToolkit.dataset.data_source.FallbackSource]: try several sources in
  order. The built-in benchmarks use ``[UrlSource, SampleSource]``; because the chain is
  saved in the dataset config, any machine loading it downloads the canonical data first
  and samples only when the download fails.
- [NoisySource][SRToolkit.dataset.data_source.NoisySource]: another dataset's data with noise
  added to ``y``; created by [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise].

A ``data_source`` of ``None`` means the data was supplied directly (e.g. as arrays) and
already lives in the cache; nothing needs to be materialised.

Sources serialize with a ``"source_class"`` key holding the fully-qualified class path, so
[DataSource.from_dict][SRToolkit.dataset.data_source.DataSource.from_dict] can reconstruct any
subclass, **including user-defined ones**, without a central registry: subclass
[DataSource][SRToolkit.dataset.data_source.DataSource], implement ``to_dict`` / ``from_dict`` /
``materialize``, and it round-trips. Custom sources only travel to other machines via the
bundle mechanism (their code must be importable on the other end). Because reconstruction
imports the class named in the config, only load configs you trust.
"""

from __future__ import annotations

import shutil
import tempfile
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from SRToolkit.bundle._relocate import _auto_bind, _import_class
from SRToolkit.dataset.sampling import Sampler, _as_sampler, _sample_finite, _sample_inputs
from SRToolkit.evaluation.ranking import build_ranking
from SRToolkit.utils.expression import Expression
from SRToolkit.utils.expression_compiler import compile_expr
from SRToolkit.utils.free_constants import Constant, _ground_truth_parameters
from SRToolkit.utils.symbol_library import SymbolLibrary

_URL_TIMEOUT = 60  # seconds without data before a download fails


def _config_samplers(config: dict) -> list | None:
    """Return the saved samplers of a dataset config (``background_knowledge`` in formats 4-5, top level in 2-3)."""
    bk = config.get("background_knowledge")
    if isinstance(bk, dict):
        return bk.get("samplers")
    return config.get("samplers")


class DataSource(ABC):
    """Abstract base class describing the origin of a dataset's cached data.

    To write a custom source, subclass it and implement
    [to_dict][SRToolkit.dataset.data_source.DataSource.to_dict],
    [from_dict][SRToolkit.dataset.data_source.DataSource.from_dict] and
    [materialize][SRToolkit.dataset.data_source.DataSource.materialize].

    See Also:
        - [data_cache.resolve][SRToolkit.dataset.data_cache.resolve]: calls ``materialize``
          when a dataset's data is missing from the cache.
    """

    @abstractmethod
    def to_dict(self) -> dict:
        """Serialize this source to a JSON-compatible dictionary.

        Returns:
            The source's parameters plus a ``"source_class"`` key holding the fully-qualified
            class path (e.g. ``"SRToolkit.dataset.data_source.UrlSource"``).
        """

    @classmethod
    def from_dict(cls, d: dict | None) -> DataSource | None:
        """Reconstruct a source from a dict produced by its ``to_dict``.

        Called on the base class, it imports the class named by ``"source_class"`` and
        delegates to that class's ``from_dict``. Subclasses override it and may assume ``d``
        is not ``None``.

        Args:
            d: A dict produced by ``to_dict``, or ``None`` (data supplied directly).

        Returns:
            The reconstructed source, or ``None`` if ``d`` is ``None``.

        Raises:
            KeyError: If ``d`` has no ``"source_class"`` key.
            ImportError: If the class cannot be imported.
            TypeError: If the class is not a [DataSource][SRToolkit.dataset.data_source.DataSource].

        Examples:
            >>> d = UrlSource("https://example.org/data.zip").to_dict()
            >>> DataSource.from_dict(d).url
            'https://example.org/data.zip'
        """
        if cls is DataSource:
            if d is None:
                return None
            d = _auto_bind(d)
            resolved = _import_class(d["source_class"], "data source", DataSource)
            return resolved.from_dict(d)
        raise NotImplementedError(f"{cls.__name__}.from_dict is not implemented.")

    @abstractmethod
    def materialize(self, cache_path: Path, config: dict) -> None:
        """Write the dataset's data to ``cache_path``.

        The file is an ``.npz`` holding ``X`` and, when the dataset's ranking needs targets
        (e.g. RMSE; BED does not), ``y``.

        Args:
            cache_path: Target ``.npz`` path inside the data cache.
            config: The full serialised dataset config (see
                [Dataset.to_dict][SRToolkit.dataset.dataset.Dataset.to_dict]), from which a
                source can read the samplers, symbol library, ground truth and ranking.
        """


class UrlSource(DataSource):
    """Data downloaded as a ``.zip`` archive from a URL and extracted into the cache.

    The archive holds ``<key>.npz`` files (``<key>`` is ``<name>``, ``<name>/test`` or
    ``<name>/aux/<k>``) at its root or under ``data/`` (as the built-in benchmarks host them),
    or it is an archive written by [share.save][SRToolkit.share.save], of which only the part
    for the dataset's own benchmark and version is taken. Every ``.npz`` and ``.npy`` file in the
    taken part, and a ``README`` file at its top, is written to the cache (overwriting files of the
    same name), so the other datasets in it load without another download. Other files are skipped.

    Args:
        url: URL of a ``.zip`` archive.

    See Also:
        - [share.save][SRToolkit.share.save]: writes archives a ``UrlSource`` can point at.
    """

    def __init__(self, url: str):
        self.url = url

    def to_dict(self) -> dict:
        """Serialize this source to a JSON-compatible dictionary.

        Returns:
            ``{"source_class": ..., "url": ...}``.
        """
        return {"source_class": "SRToolkit.dataset.data_source.UrlSource", "url": self.url}

    @classmethod
    def from_dict(cls, d: dict | None) -> UrlSource:
        """Reconstruct a [UrlSource][SRToolkit.dataset.data_source.UrlSource] from its ``to_dict`` output.

        Args:
            d: A dict produced by ``to_dict``.

        Returns:
            The reconstructed source.

        Raises:
            ValueError: If ``d`` is ``None``.
        """
        if d is None:
            raise ValueError("[UrlSource.from_dict] requires a dictionary, got None.")
        return cls(d["url"])

    def materialize(self, cache_path: Path, config: dict) -> None:
        """Download the archive and extract its data files into the dataset's version directory.

        Args:
            cache_path: Target path, as given by
                [dataset_path][SRToolkit.dataset.data_cache.dataset_path]. The dataset key,
                benchmark and version are read from it, and the archive is extracted into that
                version folder.
            config: The dataset's config dict (unused).

        Raises:
            urllib.error.URLError: If the archive cannot be downloaded.
            TimeoutError: If the server sends nothing for 60 seconds.
            RuntimeError: If the archive has no file for this dataset's key.
            ValueError: If an archive member would land outside the version folder.

        Nothing is written when it raises.
        """
        from SRToolkit.dataset import data_cache

        # <data_root>/<benchmark>/<version_slug>, also for keys with a "/" (test and aux splits).
        benchmark, slug = cache_path.relative_to(data_cache.data_root()).parts[:2]
        version_dir = data_cache.data_root() / benchmark / slug

        # Download to a temporary file rather than into memory; the timeout keeps a dead server from
        # hanging the call.
        with tempfile.TemporaryFile() as archive:
            with urlopen(self.url, timeout=_URL_TIMEOUT) as response:
                shutil.copyfileobj(response, archive)
            archive.seek(0)
            with ZipFile(archive) as zf:
                names = zf.namelist()
                if "manifest.json" in names:  # written by share.save
                    prefix = f"data/{benchmark}/{slug}/"
                elif any(name.startswith("data/") for name in names):  # the built-in benchmarks' hosted archives
                    prefix = "data/"
                else:
                    prefix = ""
                # The archive may come from an untrusted URL: check every destination before writing any.
                targets = {}
                for name in names:
                    rel = name[len(prefix) :]
                    is_data = rel.endswith((".npz", ".npy"))
                    is_readme = "/" not in rel and rel.lower().startswith("readme")
                    if not name.startswith(prefix) or not (is_data or is_readme):
                        continue
                    target = version_dir / rel
                    if not target.resolve().is_relative_to(version_dir.resolve()):
                        raise ValueError(
                            f"[UrlSource.materialize] Refusing to extract {name!r}: it leads outside {str(version_dir)!r}."
                        )
                    targets[name] = target
                if cache_path not in targets.values():
                    raise RuntimeError(
                        f"[UrlSource.materialize] The archive at '{self.url}' has no file for "
                        f"'{cache_path.relative_to(version_dir).as_posix()}'."
                    )
                for name, target in targets.items():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(name))
                    if target.suffix == ".npz":
                        # Its drift sidecar described the replaced data (resolve writes a new one for cache_path).
                        data_cache._meta_path(target).unlink(missing_ok=True)


class SampleSource(DataSource):
    """Data generated by drawing ``n_samples`` points from the dataset's samplers, or the source's own.

    When the dataset's ranking needs targets (e.g. RMSE; BED does not) or its saved config lists
    ``y`` among the split's arrays, ``y`` is the ground-truth
    expression evaluated on the inputs; rows where it is not finite (e.g. the square root of a
    negative number) or ``|y|`` is above 3.4e38 (the ``float32`` maximum) are redrawn.

    Args:
        n_samples: Number of rows to generate, at least 1. Defaults to ``10000``.
        seed: Seed of a local random generator, so the same seed gives the same data. ``None``
            gives different data each time. NumPy's global random state is never touched.
        samplers: A list or tuple (not a mapping) of one
            [Sampler][SRToolkit.dataset.sampling.Sampler] or ``(low, high)`` pair per variable, in
            the library's variable order, to draw from instead of the dataset's (e.g. a wider range
            for an extrapolation test split); ``None`` uses the dataset's.

    Raises:
        TypeError: If ``n_samples`` is not an ``int`` (a ``bool`` is rejected), or ``samplers`` is
            not a non-empty list of samplers and pairs.
        ValueError: If ``n_samples`` is less than 1, or a pair is invalid (as for
            [UniformSampling][SRToolkit.dataset.sampling.UniformSampling]).

    See Also:
        - [Sampler][SRToolkit.dataset.sampling.Sampler]: the per-variable input distributions
          it draws from.
        - [Dataset.refresh][SRToolkit.dataset.dataset.Dataset.refresh]: regenerate cached data
          after changing ``n_samples`` or ``seed``.
        - [Dataset.resample_test][SRToolkit.dataset.dataset.Dataset.resample_test]: draws a test
          split, optionally from other samplers, recorded as a ``SampleSource``.
    """

    def __init__(
        self,
        n_samples: int = 10000,
        seed: int | None = None,
        samplers: Sequence[Sampler | tuple[float, float]] | None = None,
    ):
        if isinstance(n_samples, bool) or not isinstance(n_samples, int):
            raise TypeError(f"[SampleSource] n_samples must be an int, got {type(n_samples).__name__}.")
        if n_samples < 1:
            raise ValueError(f"[SampleSource] n_samples must be at least 1, got {n_samples}.")
        if samplers is not None:
            # A set or another unordered collection would assign samplers to variables at random.
            if not isinstance(samplers, (list, tuple)) or len(samplers) == 0:
                raise TypeError(
                    "[SampleSource] samplers must be a non-empty list of Samplers or (low, high) pairs, or None."
                )
            try:
                samplers = tuple(_as_sampler(s) for s in samplers)
            except (TypeError, ValueError) as e:
                raise type(e)(f"[SampleSource] 'samplers' {e}") from None
        self.n_samples = n_samples
        self.seed = seed
        self.samplers = samplers

    def to_dict(self) -> dict:
        """Serialize this source to a JSON-compatible dictionary.

        Returns:
            ``{"source_class": ..., "n_samples": ..., "seed": ...}``, plus ``"samplers"`` if the
            source has its own.
        """
        d = {
            "source_class": "SRToolkit.dataset.data_source.SampleSource",
            "n_samples": self.n_samples,
            "seed": self.seed,
        }
        if self.samplers is not None:
            d["samplers"] = [s.to_dict() for s in self.samplers]
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> SampleSource:
        """Reconstruct a [SampleSource][SRToolkit.dataset.data_source.SampleSource] from its ``to_dict`` output.

        Args:
            d: A dict produced by ``to_dict``.

        Returns:
            The reconstructed source.

        Raises:
            ValueError: If ``d`` is ``None``.
        """
        if d is None:
            raise ValueError("[SampleSource.from_dict] requires a dictionary, got None.")
        samplers = d.get("samplers")
        return cls(
            n_samples=d.get("n_samples", 10000),
            seed=d.get("seed"),
            samplers=None if samplers is None else [Sampler.from_dict(s) for s in samplers],
        )

    def materialize(self, cache_path: Path, config: dict) -> None:
        """Generate ``X`` (and ``y`` if the dataset has it, see the class) from the samplers and save them.

        Args:
            cache_path: Target ``.npz`` path inside the data cache.
            config: The dataset's config dict; its samplers (unless the source has its own),
                ranking function, ground truth (with its constants) and symbol library are used to
                generate the data.

        Raises:
            ValueError: If neither the source nor the config has samplers, the source's own samplers
                do not give one per variable of the config's symbol library, or the config names an
                unknown ranking alias; or the ranking needs targets and the ground truth is missing
                or cannot be evaluated with its constants; or fewer than ``n_samples`` of
                ``1000 * n_samples`` drawn rows have a usable target (finite and at most 3.4e38 in
                size). The message names the problem.
            TypeError: If an import-path ``ranking_function`` does not name a
                [RankingFunction][SRToolkit.evaluation.ranking.RankingFunction].
            ImportError: If an import-path ``ranking_function`` cannot be imported.
        """
        samplers_raw = _config_samplers(config) if self.samplers is None else self.samplers
        if not samplers_raw:
            raise ValueError(
                "[SampleSource.materialize] Cannot generate data: the dataset defines no "
                "'samplers'. A SampleSource requires samplers (one per input variable)."
            )

        rng = np.random.default_rng(self.seed)
        samplers = [s if isinstance(s, Sampler) else Sampler.from_dict(s) for s in samplers_raw]
        # Formats 4-5 keep the symbol library in "background_knowledge"; formats 2 and 3 at the top level.
        bk = config.get("background_knowledge")
        sl_dict = bk.get("symbol_library") if isinstance(bk, dict) else config.get("symbol_library")
        sl = SymbolLibrary.from_dict(sl_dict) if sl_dict is not None else SymbolLibrary.default_symbols(len(samplers))
        n_variables = len(sl.get_symbols_of_type("var"))
        if self.samplers is not None and len(samplers) != n_variables:
            raise ValueError(
                f"[SampleSource.materialize] 'samplers' has {len(samplers)} samplers but the dataset has "
                f"{n_variables} variables."
            )
        ranking = build_ranking(config.get("ranking_function", "rmse"))
        ground_truth = config.get("ground_truth")
        y = None

        # A saved dataset lists its arrays: copies of it with another ranking share the file.
        arrays = config.get("arrays")
        if ranking.needs_targets if arrays is None else "y" in arrays:
            if ground_truth is None:
                raise ValueError(
                    f"[SampleSource.materialize] Cannot generate data: ranking '{ranking.name}' needs "
                    "targets but the dataset has no 'ground_truth'. A SampleSource produces "
                    "targets 'y' by evaluating the ground-truth expression on the sampled "
                    "inputs, so a ground truth is required. Provide one, or supply X/y "
                    "directly (data_source=None)."
                )
            context = f"[SampleSource.materialize] Dataset '{config.get('dataset_name', 'unnamed')}'"
            specs = [Constant.from_dict(c) for c in config.get("ground_truth_constants") or ()]
            try:
                expr = Expression(ground_truth, sl, specs)
            except ValueError as e:
                raise ValueError(f"{context} 'ground_truth_constants': {e}") from None
            f, parameters = compile_expr(expr), _ground_truth_parameters(expr, context)
            X, y = _sample_finite(samplers, self.n_samples, lambda X: f(X, parameters), context, rng)
        else:
            X = _sample_inputs(samplers, self.n_samples, rng)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if y is not None:
            np.savez(str(cache_path), X=X, y=y)
        else:
            np.savez(str(cache_path), X=X)


class FallbackSource(DataSource):
    """A chain of data sources tried in order until one succeeds.

    The built-in benchmarks use
    ``FallbackSource([UrlSource(archive), SampleSource(seed=...)])``: download the canonical
    archive when reachable, sample from the dataset's samplers otherwise. The chain is saved in
    the dataset config, so every machine that loads the config follows the same preference.

    Args:
        sources: Non-empty list of [DataSource][SRToolkit.dataset.data_source.DataSource]
            objects, in the order to try them.

    Raises:
        ValueError: If ``sources`` is empty.

    See Also:
        - [UrlSource][SRToolkit.dataset.data_source.UrlSource]: the usual first source.
        - [SampleSource][SRToolkit.dataset.data_source.SampleSource]: the usual offline fallback.
    """

    def __init__(self, sources: list[DataSource]):
        if not sources:
            raise ValueError("[FallbackSource] requires at least one source.")
        self.sources = list(sources)

    def to_dict(self) -> dict:
        """Serialize this source and its whole chain to a JSON-compatible dictionary.

        Returns:
            ``{"source_class": ..., "sources": [...]}``, with each source's own ``to_dict``.
        """
        return {
            "source_class": "SRToolkit.dataset.data_source.FallbackSource",
            "sources": [s.to_dict() for s in self.sources],
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> FallbackSource:
        """Reconstruct a [FallbackSource][SRToolkit.dataset.data_source.FallbackSource] from its ``to_dict`` output.

        Args:
            d: A dict produced by ``to_dict``.

        Returns:
            The reconstructed source.

        Raises:
            ValueError: If ``d`` is ``None`` or its ``sources`` list is empty.
        """
        if d is None:
            raise ValueError("[FallbackSource.from_dict] requires a dictionary, got None.")
        return cls([DataSource.from_dict(s) for s in d["sources"]])  # type: ignore[misc]  # to_dict writes no None entries

    def materialize(self, cache_path: Path, config: dict) -> None:
        """Materialize with the first source that succeeds.

        A source fails when its ``materialize`` raises any exception; each failing source except
        the last emits a ``UserWarning`` naming the source class and the error before the next
        is tried.

        Args:
            cache_path: Target ``.npz`` path inside the data cache.
            config: The dataset's config dict, passed to each source.

        Raises:
            RuntimeError: If every source fails; chained to the last source's error.
        """
        last_exc: Exception | None = None
        for i, source in enumerate(self.sources):
            try:
                source.materialize(cache_path, config)
                return
            except Exception as exc:  # noqa: BLE001 - fall through to the next source in the chain
                last_exc = exc
                if i + 1 < len(self.sources):
                    warnings.warn(
                        f"[FallbackSource] {type(source).__name__} failed to materialise "
                        f"({exc}); trying the next fallback.",
                        stacklevel=2,
                    )
        raise RuntimeError(
            f"[FallbackSource] All {len(self.sources)} sources failed to materialise; last error: {last_exc}"
        ) from last_exc


NOISE_KINDS = ("gaussian", "uniform", "laplace", "srbench")


def _check_noise(level: float, kind: str, context: str) -> None:
    """Raise if ``level`` is not a finite real ``>= 0`` or ``kind`` is not in ``NOISE_KINDS``."""
    if isinstance(level, bool) or not isinstance(level, (int, float, np.integer, np.floating)):
        raise TypeError(f"[{context}] level must be a real number, got {type(level).__name__}.")
    if not np.isfinite(level) or level < 0:
        raise ValueError(f"[{context}] level must be finite and at least 0, got {level}.")
    if kind not in NOISE_KINDS:
        raise ValueError(f"[{context}] kind must be one of {NOISE_KINDS}, got {kind!r}.")


def _add_noise(y: np.ndarray, level: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Return ``y`` plus noise of ``kind``: standard deviation ``level * std(y)``, or ``level * sqrt(mean(y**2))`` for "srbench"."""
    if kind == "srbench":  # SRBench's target noise: Gaussian, relative to the root mean square of y
        return y + rng.normal(0.0, level * np.sqrt(np.mean(np.square(y))), y.shape)
    std = level * np.std(y)
    if kind == "gaussian":
        noise = rng.normal(0.0, std, y.shape)
    elif kind == "uniform":
        noise = rng.uniform(-std * np.sqrt(3), std * np.sqrt(3), y.shape)
    else:
        noise = rng.laplace(0.0, std / np.sqrt(2), y.shape)
    return y + noise


class NoisySource(DataSource):
    """Another dataset's data with noise added to its targets ``y``.

    [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise] uses this source for a
    seeded noisy copy, so the copy's data is rebuilt on load instead of stored. It reuses the base
    dataset's cached data (materialising it with ``source`` if missing), so the base data is
    downloaded or drawn once for the clean and every noisy dataset. ``X`` is unchanged, and the
    same ``seed`` gives the same noise as the ``with_noise`` call that created it.

    Args:
        source: The base dataset's data source.
        base_key: The base dataset's name, its key in the data cache.
        level: Noise standard deviation relative to that of ``y``; finite, ``>= 0``.
        kind: ``"gaussian"``, ``"uniform"``, ``"laplace"`` or ``"srbench"``, as for
            [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise].
        seed: Seed of the noise, a required ``int`` (``with_noise`` gives an unseeded copy no
            source).

    Raises:
        TypeError: If ``level`` is not a real number, or ``seed`` is not an ``int`` (a ``bool``
            is rejected).
        ValueError: If ``level`` is negative or not finite, or ``kind`` is unknown.

    See Also:
        - [Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise]: the usual way to
          make a noisy dataset.
    """

    def __init__(self, source: DataSource, base_key: str, level: float, *, kind: str = "gaussian", seed: int):
        _check_noise(level, kind, "NoisySource")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError(f"[NoisySource] seed must be an int, got {type(seed).__name__}.")
        self.source = source
        self.base_key = base_key
        self.level = float(level)
        self.kind = kind
        self.seed = seed

    def to_dict(self) -> dict:
        """Serialize this source and the base source to a JSON-compatible dictionary.

        Returns:
            ``{"source_class": ..., "source": ..., "base_key": ..., "level": ..., "kind": ..., "seed": ...}``.
        """
        return {
            "source_class": "SRToolkit.dataset.data_source.NoisySource",
            "source": self.source.to_dict(),
            "base_key": self.base_key,
            "level": self.level,
            "kind": self.kind,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> NoisySource:
        """Reconstruct a [NoisySource][SRToolkit.dataset.data_source.NoisySource] from its ``to_dict`` output.

        Args:
            d: A dict produced by ``to_dict``.

        Returns:
            The reconstructed source.

        Raises:
            ValueError: If ``d`` is ``None``.
        """
        if d is None:
            raise ValueError("[NoisySource.from_dict] requires a dictionary, got None.")
        return cls(DataSource.from_dict(d["source"]), d["base_key"], d["level"], kind=d["kind"], seed=d["seed"])  # type: ignore[arg-type]

    def materialize(self, cache_path: Path, config: dict) -> None:
        """Load the base data (materialising it if missing), add the noise and save it to ``cache_path``.

        Args:
            cache_path: Target ``.npz`` path inside the data cache.
            config: The dataset's config dict; its ``benchmark`` and ``version`` locate the base
                data, and the rest is passed to ``source`` under the base dataset's name.

        Raises:
            ValueError: If the base data has no ``y``. Errors of ``source`` propagate.
        """
        from SRToolkit.dataset import data_cache

        base_config = {**config, "dataset_name": self.base_key, "data_source": self.source.to_dict()}
        base_path = data_cache.resolve(config["benchmark"], config["version"], self.base_key, base_config)
        with np.load(base_path) as data:
            arrays = dict(data)
        if "y" not in arrays:
            raise ValueError(f"[NoisySource.materialize] The data of '{self.base_key}' has no 'y' to add noise to.")
        arrays["y"] = _add_noise(arrays["y"], self.level, self.kind, np.random.default_rng(self.seed))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(cache_path), **arrays)  # type: ignore[arg-type]
