"""Managed storage for installed bundles.

Each bundle is installed in ``srtk_bundles/<name>_<version>`` (``-`` and ``.`` replaced by ``_``) in
SRToolkit's data folder: a per-user folder, or ``$SRTOOLKIT_DATA_DIR`` if set. The directory name is
the last segment of
[BundleManifest.import_prefix][SRToolkit.bundle.BundleManifest.import_prefix].
``index.json`` in ``srtk_bundles`` records the installed bundles.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from packaging.version import Version

from SRToolkit._data_dir import data_dir

from ._manifest import BundleManifest, _install_name


def bundles_root() -> Path:
    """Return ``srtk_bundles`` in SRToolkit's data folder (it may not exist yet).

    Its parent is the ``sys.path`` entry that makes ``srtk_bundles.*`` importable.
    """
    return data_dir() / "srtk_bundles"


def bundle_path(name: str, version: str) -> Path:
    """Return the install directory of bundle ``name`` at ``version``."""
    return bundles_root() / _install_name(name, version)


def _index_path() -> Path:
    return bundles_root() / "index.json"


def _read_index() -> dict[str, dict]:
    p = _index_path()
    if not p.exists():
        return {}
    index = json.loads(p.read_text(encoding="utf-8"))
    for entry in index.values():  # the saved path is outdated if the data folder was moved or copied
        entry["path"] = str(bundle_path(entry["name"], entry["version"]))
    return index


def _write_index(index: dict[str, dict]) -> None:
    _index_path().write_text(json.dumps(index, indent=2), encoding="utf-8")


def _index_key(name: str, version: str) -> str:
    return f"{name}@{version}"


def enable_bundle_imports() -> None:
    """Put the parent of ``bundles_root()`` on ``sys.path`` (once); called by ``import SRToolkit``."""
    bundles_parent = str(bundles_root().parent)
    if bundles_parent not in sys.path:
        sys.path.append(bundles_parent)  # last, so other files in the folder shadow no module


def register(manifest: BundleManifest, install_path: Path) -> None:
    """Add or replace the index entry of the bundle installed at ``install_path``."""
    index = _read_index()
    index[_index_key(manifest.name, manifest.version)] = {
        "name": manifest.name,
        "version": manifest.version,
        "author": manifest.author,
        "srtk_min_version": manifest.srtk_min_version,
        "python_deps": manifest.python_deps,
        "path": str(install_path),
        "import_prefix": manifest.import_prefix,
    }
    _write_index(index)


def deregister(name: str, version: str) -> None:
    """Remove the index entry of ``name`` at ``version`` (callers look the bundle up first)."""
    index = _read_index()
    del index[_index_key(name, version)]
    _write_index(index)


def lookup(name: str, version: str | None = None) -> dict:
    """Return the index entry of bundle ``name`` at ``version``, or its latest version (PEP 440 order) if ``None``.

    Raises:
        KeyError: If the bundle, or the requested version, is not installed.
    """
    index = _read_index()
    if version is not None:
        key = _index_key(name, version)
        if key not in index:
            raise KeyError(f"Bundle {name!r} version {version!r} is not installed.")
        return index[key]
    matches = [v for k, v in index.items() if v["name"] == name]
    if not matches:
        raise KeyError(f"Bundle {name!r} is not installed.")
    return max(matches, key=lambda e: Version(e["version"]))


def all_entries() -> list[dict]:
    """Return every index entry, one dict per installed bundle, sorted by name, then version (PEP 440 order)."""
    return sorted(_read_index().values(), key=lambda e: (e["name"], Version(e["version"])))
