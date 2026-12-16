---
title: Sharing Tasks, Grids and Code
---

# Sharing Tasks, Grids and Code

There are two ways to give a dataset, benchmark or experiment grid to someone else:

| Share | What the recipient gets | Use it when |
|---|---|---|
| **An archive** ([share.save][SRToolkit.share.save]) | One `.zip` with the config, the data and your custom code | You want it to work on their machine with one call |
| **A config** (`to_dict`, as JSON) | The settings only; the data is downloaded or regenerated, custom code comes separately | A small, readable file to commit, email or put in a paper's supplement |

Custom code (an approach, ranking, constraint, sampler, ...) travels as a **bundle**, a `.srtk`
file packed from your `.py` files. An archive carries the bundles it needs; with a plain config
you send the bundle next to it.

The example below shares a task that uses the `Increasing` constraint from
[Extending SRToolkit](extending.md#an-expression-constraint), defined in `my_extensions.py`:

```python
import numpy as np

from SRToolkit.dataset import Dataset
from SRToolkit.dataset.sampling import UniformSampling

from my_extensions import Increasing

task = Dataset.from_samplers(
    ["X_0", "^2", "+", "X_0"], [UniformSampling(-3, 3)], n_samples=200, seed=0,
    dataset_name="parabola", benchmark="my_project", version="1.0.0",
    advisory_constraints=[Increasing(np.linspace(0, 3, 20).reshape(-1, 1))],
)
```

A shared dataset needs a `benchmark` and `version`: they name its place in the recipient's
[data cache](custom-dataset.md#where-the-data-comes-from).

## Sharing an archive

Pack the custom code into a bundle, then save the task with it:

```python
from SRToolkit import share
from SRToolkit.bundle import pack

pack(files=["my_extensions.py"], out_path="my_extensions.srtk", name="my-extensions", version="0.1.0")
share.save(task, "parabola.zip", bundles=["my_extensions.srtk"])
```

Without `bundles=`, `save` warns that the recipient cannot load `my_extensions.Increasing`
(`strict=True` makes it an error). Bundles already installed on your machine are added
automatically. The recipient loads the archive from a path or a URL:

```python
from SRToolkit import share

task = share.load("parabola.zip", install_bundles=True)
```

```text
Bundle 'my-extensions' v0.1.0 contains user-defined code that will run when loaded.
Install? [y/N] y
Installed 'my-extensions' v0.1.0 -> .../SRToolkit/srtk_bundles/my_extensions_0_1_0
```

`load` never runs shipped code on its own: without `install_bundles=True` it only warns about
bundles that are not installed, and installing asks for confirmation. The constraint is then
the bundle's class, `srtk_bundles.my_extensions_0_1_0.my_extensions.Increasing`.

**Data.** By default (`data="all"`) the archive holds all the data, so the recipient needs no
network. `data="auto"` leaves out data the recipient can reproduce (a download URL, or samplers
with a seed); `data="none"` ships only the config and code.

**Grids.** `share.save(grid, "run.zip", results=True)` also ships the finished runs; see
[Experiments](experiments.md#saving-and-sharing-a-grid).

## Sharing a config

Every dataset, benchmark and grid has `to_dict`, whose result is plain JSON, and `from_dict`,
which rebuilds the object from the dict or from a JSON file:

```python
import json

with open("parabola.json", "w") as f:
    json.dump(task.to_dict(), f, indent=2)
```

The config holds the data's *source*, not the data: here the samplers and the seed, so the
recipient's `Dataset.from_dict("parabola.json")` samples the same 200 points. Built-in
benchmarks download their data instead. Without a fixed seed the recipient gets different
points; to be sure everyone evaluates on the same numbers, share an archive.

The config names custom classes by their paths on your machine (`my_extensions.Increasing`).
The recipient installs your bundle and binds the config to it, which rewrites those paths:

```python
from SRToolkit.bundle import bind_config, install
from SRToolkit.dataset import Dataset

install("my_extensions.srtk")
with open("parabola.json") as f:
    task = Dataset.from_dict(bind_config(json.load(f), "my-extensions"))
```

`pack(..., configs=["parabola.json"])` writes `parabola.srtk.json`, a copy that names its bundle,
and `from_dict` binds it without `bind_config`.

!!! danger "Load only configs and bundles you trust"
    `from_dict` imports and builds the classes a config names, and a bundle is code that runs
    when it is loaded.

## Writing code to share

- Define classes in a named `.py` file, never in a script run directly or a notebook cell:
  their path would be `__main__.MyClass`, which means nothing on another machine.
- A class with constructor arguments implements `to_dict` and `from_dict` (see
  [Extending SRToolkit](extending.md)).
- `pack` installs the files side by side, so files of one bundle import each other relatively
  (`from .ops import f`), and basenames must be unique.
- Put all your classes in one bundle, and raise its version when the code changes.

## Managing bundles

```python
from SRToolkit.bundle import list_installed, read_manifest, uninstall

print(read_manifest("my_extensions.srtk").name)  # inspect a .srtk file before installing it
for entry in list_installed():
    print(entry["name"], entry["version"])
uninstall("my-extensions", version="0.1.0")
```

The [bundle reference][SRToolkit.bundle] and the [share reference][SRToolkit.share] describe the
file formats.

## Next steps

- Complete script: [`examples/sharing.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/sharing.py), with the shared code in
  [`examples/my_extensions.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/my_extensions.py).
