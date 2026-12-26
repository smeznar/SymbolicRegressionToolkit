"""
Pack the approaches in ``bundles/`` into the ``.srtk`` files that the Approaches page links to.

Run it after every change to a bundle's code, which its tests check. Raise the version when a changed
bundle is released.

Usage:
    python scripts/build_bundles.py            # writes bundles/dsr/dsr.srtk
"""

from pathlib import Path

from SRToolkit.bundle import pack

ROOT = Path(__file__).resolve().parent.parent / "bundles"

# Per bundle, named like its folder: the files and the options of pack.
BUNDLES = {
    "dsr": (["dsr.py"], {"version": "0.1.0", "python_deps": ["torch>=2.0"], "srtk_min_version": "2.1.0"}),
}

if __name__ == "__main__":
    for name, (files, options) in BUNDLES.items():
        path = ROOT / name / f"{name}.srtk"
        pack([ROOT / name / file for file in files], path, name, **options)
        print(f"Wrote {path}")
