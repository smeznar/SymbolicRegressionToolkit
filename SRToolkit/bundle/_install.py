"""Bundle install, uninstall, list operations."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import shlex
import shutil
import tempfile
import zipfile
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

from . import _store
from ._manifest import BundleManifest


def _confirm(prompt: str) -> bool:
    try:
        return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        return False


def _check_srtk_version(required: str) -> None:
    if not required:
        return
    from SRToolkit import __version__

    if Version(__version__) < Version(required):
        raise RuntimeError(f"Bundle requires SRToolkit>={required} but {__version__} is installed.")


def _check_deps(python_deps: list[str]) -> list[str]:
    """Return the entries of ``python_deps`` that are not installed, or installed in a version they exclude."""
    missing = []
    for spec in python_deps:
        req = Requirement(spec)
        try:
            installed = importlib.metadata.version(req.name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(spec)
            continue
        if not req.specifier.contains(installed, prereleases=True):
            missing.append(spec)
    return missing


def read_manifest(srtk_path: str | os.PathLike) -> BundleManifest:
    """Read the manifest of a ``.srtk`` bundle without installing it.

    Nothing is installed and no checksums are verified.

    Args:
        srtk_path: Path to the ``.srtk`` file.

    Returns:
        The bundle's [BundleManifest][SRToolkit.bundle.BundleManifest] (name,
        version, import prefix, dependencies, ...).

    Raises:
        FileNotFoundError: If ``srtk_path`` does not exist.
        ValueError: If the file is not a valid ``.srtk`` bundle (not a zip, or no manifest).

    See Also:
        - [install][SRToolkit.bundle.install]: install the bundle.
    """
    srtk_path = Path(srtk_path)
    if not srtk_path.is_file():
        raise FileNotFoundError(f"No bundle archive at {str(srtk_path)!r}.")
    try:
        with zipfile.ZipFile(srtk_path) as zf:
            return BundleManifest.from_dict(json.loads(zf.read("manifest.json").decode("utf-8")))
    except (zipfile.BadZipFile, KeyError, ValueError) as exc:  # not a zip / no manifest / bad manifest
        raise ValueError(f"{str(srtk_path)!r} is not a valid .srtk bundle: {exc}") from None


def install(srtk_path: str | os.PathLike, yes: bool = False) -> bool:
    """Install a ``.srtk`` bundle on this machine so its classes can be imported.

    The file checksums and the required ``SRToolkit`` version are checked first. Then
    the user is asked to confirm, since the bundle contains code that runs when loaded;
    if declared ``python_deps`` are missing, they are printed with a ``pip install``
    command and the user is asked whether to continue. Only ``y`` or ``yes`` (any case)
    continues; any other answer, or end of input (no terminal, e.g. CI), cancels the
    install. Installing a name and version that is already installed replaces it.
    Afterwards the classes import as ``<import_prefix>.<module>.<Class>``.

    Args:
        srtk_path: Path to a ``.srtk`` file made by [pack][SRToolkit.bundle.pack].
        yes: Answer "yes" to the prompts, for scripts and CI.

    Returns:
        ``True`` if the bundle was installed, ``False`` if the user cancelled.

    Raises:
        FileNotFoundError: If ``srtk_path`` does not exist.
        ValueError: If the file is not a valid ``.srtk`` bundle, a listed file is missing
            or its checksum does not match, or a bundle whose name differs only in ``-``
            versus ``_`` (e.g. ``my-b`` and ``my_b``) is installed.
        RuntimeError: If the installed ``SRToolkit`` is older than the bundle requires.

    See Also:
        - [pack][SRToolkit.bundle.pack]: create a ``.srtk`` file.
        - [uninstall][SRToolkit.bundle.uninstall]: remove an installed bundle.
        - [list_installed][SRToolkit.bundle.list_installed]: see what is installed.
    """
    manifest = read_manifest(srtk_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with zipfile.ZipFile(srtk_path) as zf:
            zf.extractall(tmp_dir)
        manifest.verify(tmp_dir)
        _check_srtk_version(manifest.srtk_min_version)
        install_name = manifest.name.replace("-", "_")
        for entry in _store.all_entries():
            if entry["name"] != manifest.name and entry["name"].replace("-", "_") == install_name:
                raise ValueError(
                    f"Bundle {manifest.name!r} would share its install directory with the installed "
                    f"bundle {entry['name']!r}; uninstall that one first."
                )

        missing_deps = _check_deps(manifest.python_deps)
        if missing_deps:
            print(f"Bundle '{manifest.name}' declares missing dependencies:")
            for dep in missing_deps:
                print(f"  {dep}")
            print(f"\nInstall them with:\n  pip install {' '.join(shlex.quote(d) for d in missing_deps)}\n")
            if not yes and not _confirm("Continue installation without them?"):
                print("Installation cancelled.")
                return False

        print(
            f"\nBundle '{manifest.name}' v{manifest.version}"
            + (f" by {manifest.author!r}" if manifest.author else "")
            + " contains user-defined code that will run when loaded."
        )
        if not yes and not _confirm("Install?"):
            print("Installation cancelled.")
            return False

        install_path = _store.bundle_path(manifest.name, manifest.version)
        if install_path.exists():
            shutil.rmtree(install_path)
        shutil.copytree(tmp_dir / "src", install_path)

    _store.register(manifest, install_path)
    importlib.invalidate_caches()  # the import system may have cached the store as empty
    print(f"Installed '{manifest.name}' v{manifest.version} -> {install_path}")
    return True


def uninstall(name: str, version: str | None = None) -> None:
    """Remove an installed bundle from this machine.

    Args:
        name: Bundle name.
        version: Version to remove. If ``None``, only the latest installed version (PEP 440
            order) is removed.

    Raises:
        KeyError: If the bundle, or the requested version, is not installed.

    See Also:
        - [list_installed][SRToolkit.bundle.list_installed]: the names and versions you can remove.
    """
    entry = _store.lookup(name, version)
    install_path = Path(entry["path"])
    if install_path.exists():
        shutil.rmtree(install_path)
    _store.deregister(entry["name"], entry["version"])
    print(f"Uninstalled '{entry['name']}' v{entry['version']}")


def list_installed() -> list[dict]:
    """Return the bundles installed on this machine.

    Returns:
        One dict per installed bundle, sorted by name, then by version (PEP 440 order),
        with keys ``name``, ``version``, ``author``, ``srtk_min_version``,
        ``python_deps``, ``path`` (install directory, a ``str``) and ``import_prefix``.
        Empty if nothing is installed.

    See Also:
        - [uninstall][SRToolkit.bundle.uninstall]: remove a listed bundle.
        - [read_manifest][SRToolkit.bundle.read_manifest]: metadata of a ``.srtk`` file that is not installed.
    """
    return _store.all_entries()


def _repack(name: str, version: str | None, out_path: Path) -> Path:
    """Rebuild a ``.srtk`` file from an installed bundle (the original is not kept at install).

    Packs every installed ``.py`` file except ``__init__.py`` and carries over ``author``,
    ``python_deps`` and ``srtk_min_version``.

    Args:
        name: Installed bundle name.
        version: Version to repack. ``None`` selects the latest installed.
        out_path: Destination ``.srtk`` path, overwritten if it exists (parent
            directories are created).

    Returns:
        ``out_path``.

    Raises:
        KeyError: If the bundle (or requested version) is not installed.
        ValueError: If the installed bundle directory has no source files.
    """
    from ._pack import pack

    entry = _store.lookup(name, version)
    src_dir = Path(entry["path"])
    py_files = sorted(p for p in src_dir.glob("*.py") if p.name != "__init__.py")
    if not py_files:
        raise ValueError(f"Installed bundle {name!r} has no source files at {src_dir}.")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pack(
        files=py_files,
        out_path=out_path,
        name=entry["name"],
        version=entry["version"],
        author=entry["author"],
        python_deps=entry["python_deps"],
        srtk_min_version=entry["srtk_min_version"],
    )
    return out_path
