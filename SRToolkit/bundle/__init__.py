"""Pack, install and use bundles of custom Python code.

A bundle is a ``.srtk`` file: a zip of your ``.py`` files (an approach, a sampler, a
constraint, ...) plus a manifest with the name, version, dependencies and file checksums.
It carries code only; configs travel separately as JSON. Once installed, a bundle's
classes import as ``srtk_bundles.<name>_<version>.<module>.<Class>`` (``-`` and ``.``
replaced by ``_``), which ``import SRToolkit`` makes importable. A config written on the
author's machine names classes by the author's paths (``my_approach.approach.MyGP``);
binding rewrites them to the installed paths.

To ship code, configs and data in one archive, use [share.save][SRToolkit.share.save] and
[share.load][SRToolkit.share.load] instead; they install the bundles on load.

## Lifecycle

**Author**: pack the code and annotate the configs that use it:

```python
from SRToolkit.bundle import pack

pack(
    files=["my_approach/approach.py", "my_approach/ops.py"],
    out_path="alice_gp.srtk",
    name="alice-gp",
    version="0.1.0",
    python_deps=["torch>=2.0"],
    configs=["benchmark.json"],  # writes benchmark.srtk.json
)
```

Share ``alice_gp.srtk`` and ``benchmark.srtk.json``.

**Recipient**: install the bundle once, then load the config:

```python
from SRToolkit.bundle import install
from SRToolkit.dataset import Benchmark

install("alice_gp.srtk")  # asks for confirmation
benchmark = Benchmark.from_dict("benchmark.srtk.json")
```

Every ``from_dict`` binds a config that carries a ``_bundle`` key. For a config without
one, call ``bind_config(raw, "alice-gp")`` first. Binding finds each class by its **name**
among the bundle's top-level classes, so the author's package layout does not matter.

## Writing bundle code

Files are installed flat, as sibling modules named by their basenames, so:

- basenames must be unique;
- files import each other relatively (``from .ops import f``), not through the author's
  package;
- only top-level classes can be bound to.

## Managing installed bundles

```python
from SRToolkit.bundle import list_installed, uninstall

for entry in list_installed():
    print(entry["name"], entry["version"])
uninstall("alice-gp", version="0.1.0")
```

Bundles are installed in a per-user folder; set the environment variable ``SRTOOLKIT_DATA_DIR`` to
move it (see [data_root][SRToolkit.dataset.data_cache.data_root]).
"""

from ._install import install, list_installed, read_manifest, uninstall
from ._manifest import BundleManifest
from ._pack import pack
from ._relocate import bind_config

__all__ = [
    "pack",
    "install",
    "uninstall",
    "list_installed",
    "read_manifest",
    "bind_config",
    "BundleManifest",
]
