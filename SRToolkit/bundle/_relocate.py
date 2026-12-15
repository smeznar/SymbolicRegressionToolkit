"""Rewrite and resolve the ``*_class`` paths of serialized configs against installed bundles."""

from __future__ import annotations

import ast
import copy
import importlib
import os
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar, overload

from . import _store


def bundle_class_index(srtk_path: str | os.PathLike) -> dict[str, list[str]]:
    """Return ``{class_name: [module_stem, ...]}`` for the top-level classes in a ``.srtk`` file's sources.

    Only top-level ``src/`` files count; the stems are in archive order and ``__init__.py`` is skipped. Nothing is imported or
    executed, and files that do not parse are skipped.

    Raises:
        FileNotFoundError: If ``srtk_path`` does not exist.
        zipfile.BadZipFile: If ``srtk_path`` is not a zip file.
    """
    index: dict[str, list[str]] = {}
    with zipfile.ZipFile(srtk_path) as zf:
        for entry in zf.namelist():
            if not entry.startswith("src/") or not entry.endswith(".py") or entry.count("/") != 1:
                continue
            stem = Path(entry).stem
            if stem == "__init__":
                continue
            try:
                tree = ast.parse(zf.read(entry).decode("utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    index.setdefault(node.name, []).append(stem)
    return index


def _scan_classes(base_dir_path: Path) -> dict[str, list[str]]:
    """Map each top-level class name in the ``.py`` files of ``base_dir_path`` to the stems defining it.

    Returns:
        ``{class_name: [module_stem, ...]}``, found with ``ast`` without importing the files.
    """
    index: dict[str, list[str]] = {}
    root = Path(base_dir_path).resolve()
    for file_path in sorted(root.iterdir()):
        if file_path.suffix != ".py" or file_path.name == "__init__.py":
            continue
        try:
            tree = ast.parse(file_path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        module_stem = file_path.stem
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                index.setdefault(node.name, []).append(module_stem)
    return index


def _is_custom(class_path: str) -> bool:
    """Return whether ``class_path`` names a custom class: a dotted path outside ``SRToolkit.``."""
    return "." in class_path and not class_path.startswith("SRToolkit.")


def _rewrite_one(class_path: str, base_dir: str, index: dict[str, list[str]]) -> str:
    if not _is_custom(class_path):
        return class_path
    original_module, cls_name = class_path.rsplit(".", 1)
    candidates = index.get(cls_name)
    if not candidates:
        raise LookupError(f"Class {cls_name!r} (from {class_path!r}) not found under bundle directory.")
    original_stem = original_module.rsplit(".", 1)[-1]
    if original_stem in candidates:
        chosen = original_stem
    elif len(candidates) == 1:
        chosen = candidates[0]
    else:
        raise LookupError(
            f"Class {cls_name!r} (from {class_path!r}) is defined in several bundle files "
            f"({', '.join(c + '.py' for c in candidates)}); name the module in the class path."
        )
    return f"{base_dir}.{chosen}.{cls_name}"


def _walk(obj: Any, base_dir: str, index: dict[str, list[str]]) -> Any:
    if isinstance(obj, dict):
        if "_bundle" in obj:  # bound by its own from_dict
            return copy.deepcopy(obj)
        return {
            k: (
                _rewrite_one(v, base_dir, index)
                if isinstance(v, str) and k.endswith("_class")
                else _walk(v, base_dir, index)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_walk(v, base_dir, index) for v in obj]
    return obj


def _class_refs(obj: Any, notes: tuple = ()) -> Iterator[tuple[str, tuple[tuple[str, str | None], ...]]]:
    """Yield every string under a ``*_class`` key in ``obj`` with the ``(_bundle, _version)`` pairs around it.

    Built-in ``SRToolkit.`` paths and dotless aliases are yielded too. The pairs come from
    the dicts with a truthy ``_bundle`` that hold or contain the path, outermost first
    (``_version`` is ``None`` when missing).
    """
    if isinstance(obj, list):
        for v in obj:
            yield from _class_refs(v, notes)
    elif isinstance(obj, dict):
        if obj.get("_bundle"):
            notes = (*notes, (obj["_bundle"], obj.get("_version")))
        for k, v in obj.items():
            if isinstance(v, str) and k.endswith("_class"):
                yield v, notes
            else:
                yield from _class_refs(v, notes)


def _auto_bind(config: dict) -> dict:
    """Return ``bind_config(config)`` if ``config`` has a top-level ``_bundle`` key, else ``config`` itself (not copied)."""
    if "_bundle" not in config:
        return config
    return bind_config(config)


_T = TypeVar("_T")


# Callable rather than type[_T]: mypy rejects abstract classes (every base here) for type[_T].
@overload
def _import_class(path: str, kind: str, base: Callable[..., _T]) -> type[_T]: ...


@overload
def _import_class(path: str, kind: str, base: None = None) -> type: ...


def _import_class(path: str, kind: str, base: Any = None) -> type:
    """Import the class a saved dict names by its ``"module.Class"`` path.

    Args:
        path: The class path.
        kind: What the class is (``"sampler"``, ``"ranking"``, ...), used in error messages.
        base: If given, the class must be a subclass of it.

    Returns:
        The imported class.

    Raises:
        ImportError: If the class cannot be imported.
        TypeError: If ``base`` is given and the class is not a subclass of it, or is ``base``
            itself.
    """
    module_path, _, name = path.rpartition(".")
    try:
        cls = getattr(importlib.import_module(module_path), name)
    except (ImportError, AttributeError, ValueError, TypeError):  # no dot: ValueError, leading dot: TypeError
        raise ImportError(
            f"Cannot import {kind} class {path!r}. "
            "If this is a bundle class, install the bundle first. "
            "If the config has no '_bundle' key, call bind_config(config) manually."
        ) from None
    if base is not None and not (isinstance(cls, type) and issubclass(cls, base)):
        raise TypeError(f"{kind.capitalize()} class {path!r} is not a subclass of {base.__name__}.")
    if cls is base:
        raise TypeError(f"{kind.capitalize()} class {path!r} is the base class, not a concrete {kind} class.")
    return cls


def bind_config(
    config: dict,
    bundle_name: str | None = None,
    version: str | None = None,
) -> dict:
    """Rewrite the ``*_class`` paths in ``config`` to point at an installed bundle.

    Each class is found by its **name** among the bundle's top-level classes, so the
    author's package layout does not matter. Built-in paths (``SRToolkit.``) and aliases
    without a dot are left unchanged. A nested dict with its own ``_bundle`` key is left
    for its own ``from_dict`` to bind. ``from_dict`` calls this automatically when
    ``config`` has a ``_bundle`` key; call it yourself for a config without one.

    Args:
        config: JSON-style config, optionally with the ``_bundle`` and ``_version`` keys
            added by [pack][SRToolkit.bundle.pack].
        bundle_name: Name of an installed bundle. If ``None``, ``config["_bundle"]`` is used.
        version: Version to bind to. If ``None``, ``config["_version"]`` is used when
            ``bundle_name`` is ``None`` or equals ``config["_bundle"]``; otherwise the
            latest installed version (PEP 440 order).

    Returns:
        A new dict with rewritten paths and without the top-level ``_bundle`` and
        ``_version`` keys. ``config`` is not modified.

    Raises:
        ValueError: If ``bundle_name`` is ``None`` and ``config`` has no ``_bundle`` key.
        KeyError: If the bundle, or the requested version, is not installed.
        LookupError: If a class is not found in the bundle, or several of its files define
            it and none has the module name of the original path.

    See Also:
        - [install][SRToolkit.bundle.install]: the bundle must be installed first.
        - [pack][SRToolkit.bundle.pack]: ``configs=`` adds the keys that make binding automatic.
    """
    resolved_name = bundle_name or config.get("_bundle")
    if not resolved_name:
        raise ValueError(
            "bundle_name must be provided or the config must contain a '_bundle' key "
            "(added automatically by pack(..., configs=[...]))."
        )
    if version is None and resolved_name == config.get("_bundle"):
        version = config.get("_version")

    entry = _store.lookup(resolved_name, version)
    stripped = {k: v for k, v in config.items() if k not in ("_bundle", "_version")}
    return _walk(stripped, entry["import_prefix"], _scan_classes(Path(entry["path"])))
