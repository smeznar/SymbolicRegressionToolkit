"""Persistent on-disk cache for benchmark datasets.

Datasets live under [data_root][SRToolkit.dataset.data_cache.data_root] (a per-user data folder, or
``$SRTOOLKIT_DATA_DIR/data``) as ``<benchmark>/<version_slug>/<key>.npz``, where the version slug
replaces ``.`` and ``-`` with ``_`` (``"1.0.0"`` becomes ``1_0_0``). A dataset's test and aux data
sit in a folder named after it: ``<key>/test.npz`` and ``<key>/aux/<name>.npz``.

Drift detection: next to each file, a ``.meta.json`` sidecar records a hash of the parts of the
dataset config that generate the data: its data source, its samplers (in its background
knowledge) and its ground truth. When a dataset is loaded with a config
that no longer matches, [resolve][SRToolkit.dataset.data_cache.resolve] warns, and
[Dataset.refresh][SRToolkit.dataset.dataset.Dataset.refresh] regenerates the data.

Most users reach the cache through [Dataset][SRToolkit.dataset.dataset.Dataset] and
[Benchmark][SRToolkit.dataset.benchmark.Benchmark]; use [list][SRToolkit.dataset.data_cache.list],
[remove][SRToolkit.dataset.data_cache.remove] and [gc][SRToolkit.dataset.data_cache.gc] to inspect
and clean it.
"""

from __future__ import annotations

import builtins
import hashlib
import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from packaging.version import InvalidVersion, Version

from SRToolkit._data_dir import data_dir
from SRToolkit.utils.serialization import _slug

from .data_source import _config_samplers


def data_root() -> Path:
    """Return the folder holding the data cache.

    By default a per-user folder, e.g. ``~/.local/share/SRToolkit/data`` on Linux or
    ``~/Library/Application Support/SRToolkit/data`` on macOS. Set the environment variable
    ``SRTOOLKIT_DATA_DIR`` (an absolute path) to use ``$SRTOOLKIT_DATA_DIR/data`` instead, e.g. on
    a cluster with small home folders. This also moves where bundles are installed. Set it before
    importing SRToolkit, and to the same folder in every job. Existing data is not moved.
    """
    return data_dir() / "data"


def dataset_path(benchmark: str, version: str, key: str) -> Path:
    """Return the cache path of a dataset's ``.npz`` file (the file may not exist yet).

    Args:
        benchmark: Benchmark name (e.g. ``"feynman"``).
        version: Version string (e.g. ``"1.0.0"``); ``.`` and ``-`` become ``_`` in the folder name.
        key: Dataset key (e.g. ``"I.16.6"``). Test and aux splits use ``"<key>/test"`` and
            ``"<key>/aux/<name>"``, which places them in a subfolder named after the dataset.

    Returns:
        ``data_root() / benchmark / <version_slug> / "<key>.npz"``.

    See Also:
        - [resolve][SRToolkit.dataset.data_cache.resolve]: get the file, materialising it if missing.

    Examples:
        >>> dataset_path("feynman", "1.0.0", "I.16.6").parts[-3:]
        ('feynman', '1_0_0', 'I.16.6.npz')
    """
    slug = _slug(version)
    return data_root() / benchmark / slug / f"{key}.npz"


def _holds(benchmark: str, version: str, key: str, arrays: dict[str, np.ndarray], context: str) -> bool:
    """Return whether the cache holds ``arrays`` under ``key``; raise if it holds other data there.

    Raises:
        ValueError: If the file exists with other arrays, dtypes or values (NaN equals NaN), naming the file and
            how to replace it. ``context`` prefixes the message.
    """
    path = dataset_path(benchmark, version, key)
    if not path.exists():
        return False
    with np.load(str(path)) as data:
        # NumPy versions whose np.savez had no allow_pickle keyword saved it as an array.
        names = [name for name in data.files if name in arrays or name != "allow_pickle"]
        same = sorted(names) == sorted(arrays) and all(
            data[name].dtype == array.dtype and np.array_equal(data[name], array, equal_nan=array.dtype.kind in "fc")
            for name, array in ((name, np.asarray(value)) for name, value in arrays.items())
        )
    if not same:
        raise ValueError(
            f"[{context}] The data cache already holds other data for '{benchmark}/{version}/{key}', e.g. from "
            f"another dataset with the same name. Rename the dataset, or delete the cached data with "
            f"SRToolkit.dataset.data_cache.remove({benchmark!r}, {version!r}, {key.split('/')[0]!r}) if it may be "
            f"replaced."
        )
    return True


def _drift_hash(config: dict) -> str:
    """Return a 16-character SHA-256 digest of the source, samplers and ground truth in ``config``."""
    payload = {
        "data_source": config.get("data_source"),
        # Read in either layout, so a v3 config and its migration hash the same.
        "samplers": _config_samplers(config),
        "ground_truth": config.get("ground_truth"),
        "ground_truth_constants": config.get("ground_truth_constants") or None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _meta_path(cache_path: Path) -> Path:
    # Use with_name (not chained with_suffix) so dataset keys containing dots — e.g.
    # Feynman's "I.16.6" — map to "I.16.6.meta.json" rather than "I.16.meta.json"
    # (which would also collide across keys like "I.16.6" and "I.16.7").
    return cache_path.with_name(cache_path.stem + ".meta.json")


def _read_meta(cache_path: Path) -> dict | None:
    mp = _meta_path(cache_path)
    if mp.exists():
        try:
            meta = json.loads(mp.read_text())
        except (json.JSONDecodeError, OSError):
            return None
        return meta if isinstance(meta, dict) else None
    return None


def _write_meta(cache_path: Path, config: dict) -> None:
    mp = _meta_path(cache_path)
    mp.write_text(json.dumps({"source_hash": _drift_hash(config)}))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve(
    benchmark: str,
    version: str,
    key: str,
    config: dict | None = None,
    *,
    force: bool = False,
) -> Path:
    """Return the cached file for a dataset, generating or downloading it first if missing.

    On a cache hit the file is returned as is; if the data source, samplers or ground truth in
    ``config`` changed since the file was built, a ``UserWarning`` names the dataset and says to
    call [Dataset.refresh][SRToolkit.dataset.dataset.Dataset.refresh]. On a miss, or with
    ``force=True``, the data source in ``config`` writes the ``.npz`` (a
    [UrlSource][SRToolkit.dataset.data_source.UrlSource] extracts every file of its archive into
    the version folder) and the config's hash replaces the recorded one, so later calls with the
    same config do not warn. Errors from the source (e.g. a failed download) propagate.

    Args:
        benchmark: Benchmark name (e.g. ``"feynman"``).
        version: Version string (e.g. ``"1.0.0"``).
        key: Dataset key (e.g. ``"I.16.6"``, or ``"I.16.6/test"`` for its test split).
        config: The dataset's config as written by
            [Dataset.to_dict][SRToolkit.dataset.dataset.Dataset.to_dict] (older layouts
            accepted). Only its top-level ``"data_source"`` is used, so for a test or aux
            split, set it to that split's source. ``None`` only when the file is already cached.
        force: If ``True``, regenerate the data even when it is cached.

    Returns:
        Path to the cached ``.npz`` file.

    Raises:
        FileNotFoundError: If the file is not cached and ``config`` has no data source.

    See Also:
        - [dataset_path][SRToolkit.dataset.data_cache.dataset_path]: the path without materialising.
        - [Dataset.refresh][SRToolkit.dataset.dataset.Dataset.refresh]: regenerate after a drift warning.
    """
    from SRToolkit.dataset.data_source import DataSource

    source_dict = config.get("data_source") if config is not None else None
    source = DataSource.from_dict(source_dict)
    cache_path = dataset_path(benchmark, version, key)

    if cache_path.exists() and not force:
        # Drift detection: if the data_source / samplers config no longer matches what
        # the cache was built from, the cached bytes may be stale. This applies to any
        # source — a SampleSource whose n_samples/seed changed, a UrlSource whose url
        # changed, or a switch between source kinds (e.g. UrlSource ↔ SampleSource).
        if source is not None and config is not None:
            meta = _read_meta(cache_path)
            if meta is not None and meta.get("source_hash") != _drift_hash(config):
                warnings.warn(
                    f"[dataset.data_cache.resolve] The config that generates the data for "
                    f"'{benchmark}/{version}/{key}' has changed since the cache was built. "
                    f"Call Dataset.refresh() to regenerate the data.",
                    stacklevel=3,
                )
        return cache_path

    # Need to materialise
    if source is None or config is None:  # Second condition is just for the type checker
        raise FileNotFoundError(
            f"[dataset.data_cache.resolve] No cached data found for '{benchmark}/{version}/{key}' "
            f"and data_source is None. Provide a data_source or import the data manually."
        )

    was_cached = cache_path.exists()
    try:
        source.materialize(cache_path, config)
    except BaseException:
        # A failed miss leaves nothing behind, so the next call does not treat a partial file as cached.
        if not was_cached:
            cache_path.unlink(missing_ok=True)
            _meta_path(cache_path).unlink(missing_ok=True)
        raise
    _write_meta(cache_path, config)

    return cache_path


def list() -> builtins.list[dict[str, Any]]:
    """List the datasets stored in the cache.

    Returns:
        One dict per cached dataset, with keys ``benchmark``, ``version``, ``key``, ``path`` (the
        ``Path`` of its ``.npz``) and ``size_bytes``; empty if nothing is cached. A dataset's test and aux data
        are not listed separately: ``size_bytes`` is the total size of everything
        ``remove(benchmark, version, key)`` deletes for it. ``version`` is rebuilt from the
        folder name, so ``"1.0.0-rc1"`` reads ``"1.0.0.rc1"``; it still works with
        [remove][SRToolkit.dataset.data_cache.remove].

    See Also:
        - [remove][SRToolkit.dataset.data_cache.remove]: delete a benchmark, version or dataset.
        - [gc][SRToolkit.dataset.data_cache.gc]: drop old versions to free disk space.
    """
    root = data_root()
    entries: builtins.list[dict[str, Any]] = []
    if not root.exists():
        return entries

    for benchmark_dir in sorted(root.iterdir()):
        if not benchmark_dir.is_dir():
            continue
        benchmark = benchmark_dir.name
        for version_dir in sorted(benchmark_dir.iterdir()):
            if not version_dir.is_dir():
                continue
            version = version_dir.name.replace("_", ".")
            for npz_file in sorted(version_dir.glob("*.npz")):
                size = 0
                for target in _dataset_files(version_dir, npz_file.stem):
                    files = target.rglob("*") if target.is_dir() else [target]
                    size += sum(f.stat().st_size for f in files if f.is_file())
                entries.append(
                    {
                        "benchmark": benchmark,
                        "version": version,
                        "key": npz_file.stem,
                        "path": npz_file,
                        "size_bytes": size,
                    }
                )
    return entries


def _version_order(version_dir: Path) -> tuple:
    """Return the sort key of a version folder: non-versions first, then PEP 440 order, ties by name."""
    try:
        return (1, Version(version_dir.name.replace("_", ".")), version_dir.name)
    except InvalidVersion:
        return (0, version_dir.name)


def _dataset_files(version_dir: Path, key: str) -> builtins.list[Path]:
    """Return the existing files and folders of a dataset: ``.npz``, sidecar, splits folder, legacy ``_gt.npy``."""
    npz_path = version_dir / f"{key}.npz"
    targets = (npz_path, version_dir / f"{key}_gt.npy", _meta_path(npz_path), version_dir / key)
    return [t for t in targets if t.exists()]


def gc(keep_latest: bool = True) -> builtins.list[Path]:
    """Delete old benchmark versions from the cache to free disk space.

    Args:
        keep_latest: If ``True``, keep only the highest version folder of each benchmark (PEP 440
            ordering); version folders whose name is not a valid version count as older than any
            valid version and are deleted. If ``False``, delete every version folder. Benchmark
            folders are kept.

    Returns:
        The version folders removed; empty if nothing was removed.

    See Also:
        - [remove][SRToolkit.dataset.data_cache.remove]: delete a specific benchmark, version or dataset.
    """
    root = data_root()
    removed: builtins.list[Path] = []
    if not root.exists():
        return removed

    for benchmark_dir in sorted(root.iterdir()):
        if not benchmark_dir.is_dir():
            continue

        version_dirs = sorted((d for d in benchmark_dir.iterdir() if d.is_dir()), key=_version_order)
        for vdir in version_dirs if not keep_latest else version_dirs[:-1]:
            shutil.rmtree(vdir)
            removed.append(vdir)

    return removed


def remove(benchmark: str, version: str | None = None, key: str | None = None) -> builtins.list[Path]:
    """Delete a cached benchmark, version or dataset.

    The fewer arguments, the more is deleted:

    - ``remove("feynman")``: every cached version of the benchmark.
    - ``remove("feynman", "1.0.0")``: that version.
    - ``remove("feynman", "1.0.0", "I.16.6")``: a single dataset with its test and aux data.

    Args:
        benchmark: Benchmark name (e.g. ``"feynman"``).
        version: Version string. If ``None``, the whole benchmark is removed.
        key: Dataset key. If ``None``, the whole version is removed.

    Returns:
        The removed files and folders; empty if nothing matched.

    Raises:
        ValueError: If ``key`` is given without ``version``; the message names ``key``.

    See Also:
        - [gc][SRToolkit.dataset.data_cache.gc]: drop all old versions at once.
        - [list][SRToolkit.dataset.data_cache.list]: see what is cached.
    """
    if key is not None and version is None:
        raise ValueError(f"[dataset.data_cache.remove] key={key!r} needs a version; pass version= as well.")
    removed: builtins.list[Path] = []
    root = data_root()
    if not root.exists():
        return removed

    benchmark_dir = root / benchmark
    if not benchmark_dir.is_dir():
        return removed

    if version is None:
        shutil.rmtree(benchmark_dir)
        removed.append(benchmark_dir)
        return removed

    version_dir = benchmark_dir / _slug(version)
    if not version_dir.is_dir():
        return removed

    if key is None:
        shutil.rmtree(version_dir)
        removed.append(version_dir)
    else:
        for target in _dataset_files(version_dir, key):
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            removed.append(target)

    return removed
