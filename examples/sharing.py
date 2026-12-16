"""Share a task, with its data and custom code, as an archive or as a config.

The runnable version of the "Sharing Tasks, Grids and Code" guide (docs/guides/sharing.md). The task uses the
Increasing constraint from my_extensions.py, which travels as a bundle. Writes my_extensions.srtk, parabola.zip and
parabola.json to examples/out/; the recipient's part installs the bundle and uninstalls it at the end.
"""

import json
from pathlib import Path

import numpy as np
from my_extensions import Increasing

from SRToolkit import share
from SRToolkit.bundle import bind_config, install, list_installed, pack, read_manifest, uninstall
from SRToolkit.dataset import Dataset
from SRToolkit.dataset.sampling import UniformSampling

HERE = Path(__file__).parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

# A shared dataset needs a benchmark and a version: they name its place in the recipient's data cache.
task = Dataset.from_samplers(
    ["X_0", "^2", "+", "X_0"],
    [UniformSampling(-3, 3)],
    n_samples=200,
    seed=0,
    dataset_name="parabola",
    benchmark="my_project",
    version="1.0.0",
    advisory_constraints=[Increasing(np.linspace(0, 3, 20).reshape(-1, 1))],
)

# ------------------------------------------------- Sharing an archive -------------------------------------------
# Pack the custom code into a bundle, then save the task with it: one .zip with the config, the data and the code.
pack(files=[HERE / "my_extensions.py"], out_path=OUT / "my_extensions.srtk", name="my-extensions", version="0.1.0")
share.save(task, OUT / "parabola.zip", bundles=[OUT / "my_extensions.srtk"])

# ---------------------------------------------------- Sharing a config ------------------------------------------
# The config holds the data's source (samplers and seed), not the data: the recipient samples the same 200 points.
# It names custom classes by their paths here (my_extensions.Increasing); the bundle is sent next to it.
with open(OUT / "parabola.json", "w") as f:
    json.dump(task.to_dict(), f, indent=2)

# ------------------------------------------------- On the recipient's side --------------------------------------
# The custom code must be installed before the task loads. load never runs shipped code on its own:
# share.load(..., install_bundles=True) installs the archive's bundles after asking; install does it for a .srtk file.
print("Bundle:", read_manifest(OUT / "my_extensions.srtk").name)
install(OUT / "my_extensions.srtk", yes=True)  # yes=True skips the confirmation prompt

received = share.load(OUT / "parabola.zip")  # from a path or a URL
print("From the archive:", received.X.shape)

# A config is bound to the installed bundle, which rewrites the class paths to the installed copy.
with open(OUT / "parabola.json") as f:
    received = Dataset.from_dict(bind_config(json.load(f), "my-extensions"))
print("From the config:", received.X.shape, type(received.background_knowledge.constraints[0]).__module__)

# ---------------------------------------------------- Managing bundles ------------------------------------------
print("Installed bundles:", [(entry["name"], entry["version"]) for entry in list_installed()])
uninstall("my-extensions", version="0.1.0")
