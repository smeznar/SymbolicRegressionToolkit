"""BundleManifest dataclass and checksum verification."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from SRToolkit.utils.serialization import _slug


def _install_name(name: str, version: str) -> str:
    """Return ``<name>_<version>`` with ``-`` and ``.`` replaced by ``_``: the install directory and import name."""
    return _slug(f"{name}_{version}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


@dataclass
class BundleManifest:
    """Metadata of a ``.srtk`` bundle, stored as ``manifest.json`` in the archive.

    Attributes:
        name: Bundle name.
        version: PEP 440 version string.
        author: Author identifier, ``""`` if not given.
        srtk_min_version: Minimum ``SRToolkit`` version, ``""`` for no minimum.
        python_deps: PEP 508 dependency specifiers, e.g. ``["torch>=2.0"]``.
        files: ``{path: sha256 hex digest}`` of every packed file, with paths relative to the
            archive root, e.g. ``src/approach.py``.

    See Also:
        - [read_manifest][SRToolkit.bundle.read_manifest]: read the manifest of a ``.srtk`` file.
    """

    name: str
    version: str
    author: str = ""
    srtk_min_version: str = ""
    python_deps: list[str] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)

    @property
    def import_prefix(self) -> str:
        """Import path of the installed bundle: ``srtk_bundles.<name>_<version>``, ``-`` and ``.`` replaced by ``_``."""
        return f"srtk_bundles.{_install_name(self.name, self.version)}"

    def to_dict(self) -> dict:
        """Return the manifest as a JSON-serializable dict."""
        return {
            "name": self.name,
            "version": self.version,
            "author": self.author,
            "srtk_min_version": self.srtk_min_version,
            "python_deps": self.python_deps,
            "files": self.files,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BundleManifest":
        """Return a manifest built from a dict produced by [to_dict][SRToolkit.bundle.BundleManifest.to_dict].

        Raises:
            ValueError: If ``d`` is not a dict or lacks one of the manifest's keys.
        """
        keys = ("name", "version", "author", "srtk_min_version", "python_deps", "files")
        missing = [k for k in keys if not isinstance(d, dict) or k not in d]
        if missing:
            raise ValueError(f"Bundle manifest is missing {', '.join(missing)}.")
        return cls(**{k: d[k] for k in keys})

    def verify(self, extracted_dir: Path) -> None:
        """Check that every file listed in ``files`` exists under ``extracted_dir`` with its checksum.

        Args:
            extracted_dir: Directory the archive was extracted to; the ``files`` paths are
                resolved against it.

        Raises:
            ValueError: If a listed file is missing or its checksum does not match.
        """
        for rel, expected in self.files.items():
            p = extracted_dir / rel
            if not p.exists():
                raise ValueError(f"Bundle file missing: {rel}")
            actual = _sha256(p)
            if actual != expected:
                raise ValueError(f"Checksum mismatch for {rel}: expected {expected[:12]}..., got {actual[:12]}...")
