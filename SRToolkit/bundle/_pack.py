"""Bundle packing: zip a list of Python source files into a ``.srtk`` archive."""

from __future__ import annotations

import json
import os
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

from ._manifest import BundleManifest, _sha256


def pack(
    files: Sequence[str | Path],
    out_path: str | os.PathLike,
    name: str,
    version: str,
    author: str = "",
    python_deps: list[str] | None = None,
    srtk_min_version: str = "",
    configs: Sequence[str | Path] | None = None,
) -> None:
    """Pack Python source files into a ``.srtk`` bundle.

    The files are stored flat by basename, so they must import each other relatively
    (``from .ops import f``). The bundle holds code only; share configs next to it.

    Args:
        files: The ``.py`` files to include, at least one. Basenames must be unique and
            ``__init__.py`` is not allowed.
        out_path: Destination of the ``.srtk`` file (overwritten if it exists).
        name: Bundle name, made of letters, digits, ``_`` and ``-``.
        version: PEP 440 version without an epoch or local part, e.g. ``"0.2.1"``. It is
            stored normalised (``"1.0-1"`` becomes ``"1.0.post1"``).
        author: Author identifier.
        python_deps: PEP 508 dependency specifiers, e.g. ``["torch>=2.0"]``.
        srtk_min_version: Minimum ``SRToolkit`` version the bundle needs; ``""`` for none.
        configs: JSON config files to share with the bundle. Each is copied to
            ``<stem>.srtk.json`` in the same directory with ``_bundle`` and ``_version``
            keys added, so ``from_dict`` binds it automatically. The originals are not changed.

    Raises:
        FileNotFoundError: If a source or config file does not exist.
        ValueError: If ``name``, ``version`` or a ``python_deps`` entry is invalid,
            ``files`` is empty, a file is not ``.py`` or is ``__init__.py``, two files share
            a basename, or a config already has a ``_bundle`` or ``_version`` key.

    See Also:
        - [install][SRToolkit.bundle.install]: install the ``.srtk`` file on another machine.
        - [read_manifest][SRToolkit.bundle.read_manifest]: inspect a ``.srtk`` file without installing it.
    """
    out_path = Path(out_path)
    python_deps = python_deps or []
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"Invalid bundle name {name!r}: use only letters, digits, '_' and '-'.")
    try:
        parsed = Version(version)
    except InvalidVersion:
        raise ValueError(f"Invalid version {version!r}: it must be a PEP 440 version, e.g. '0.2.1'.") from None
    if parsed.epoch or parsed.local:
        raise ValueError(f"Invalid version {version!r}: an epoch ('!') or local part ('+') is not allowed.")
    version = str(parsed)
    for dep in python_deps:
        try:
            Requirement(dep)
        except InvalidRequirement:
            raise ValueError(f"Invalid python_deps entry {dep!r}: it must be a PEP 508 specifier.") from None
    if not files:
        raise ValueError("files must list at least one .py file.")

    resolved: list[tuple[Path, str]] = []
    seen_basenames: dict[str, Path] = {}
    for raw in files:
        p = Path(raw).resolve()
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        if p.suffix != ".py":
            raise ValueError(f"Only .py files are supported: {p}")
        if p.name == "__init__.py":
            raise ValueError(f"__init__.py cannot be packed (bundle files are flat sibling modules): {p}")
        if p.name in seen_basenames:
            raise ValueError(f"Duplicate basename {p.name!r}: {seen_basenames[p.name]} and {p}")
        seen_basenames[p.name] = p
        resolved.append((p, f"src/{p.name}"))

    archive_files: dict[str, str] = {}
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, archive_name in resolved:
            zf.write(file_path, archive_name)
            archive_files[archive_name] = _sha256(file_path)

        manifest = BundleManifest(
            name=name,
            version=version,
            author=author,
            srtk_min_version=srtk_min_version,
            python_deps=python_deps,
            files=archive_files,
        )
        zf.writestr("manifest.json", json.dumps(manifest.to_dict(), indent=2))

    if configs:
        for cfg_raw in configs:
            cfg_path = Path(cfg_raw).resolve()
            if not cfg_path.exists():
                raise FileNotFoundError(f"Config file not found: {cfg_path}")
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if "_bundle" in cfg or "_version" in cfg:
                raise ValueError(
                    f"{cfg_path.name} already contains '_bundle' or '_version' — "
                    "pass the original config, not an already-annotated one."
                )
            annotated = {"_bundle": name, "_version": version, **cfg}
            out = cfg_path.parent / (cfg_path.stem + ".srtk.json")
            out.write_text(json.dumps(annotated, indent=2), encoding="utf-8")
