"""Turn your data or a formula into a task, and collect tasks into a benchmark of your own.

The runnable version of the "Creating a Custom Dataset" guide (docs/guides/custom-dataset.md). The task is the
kinetic energy of a body, E = 0.5 m v^2. Writes mechanics.json to examples/out/.
"""

import json
from pathlib import Path

import numpy as np

from SRToolkit.dataset import Benchmark, Dataset, data_cache
from SRToolkit.dataset.sampling import LogUniformSampling, UniformSampling
from SRToolkit.utils import SymbolLibrary

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------ A task from your data -----------------------------------------
rng = np.random.default_rng(0)
X = rng.uniform([0.1, 0.0], [10.0, 20.0], size=(500, 2))  # mass in kg, speed in m/s
y = 0.5 * X[:, 0] * X[:, 1] ** 2 + rng.normal(0, 0.01, 500)  # kinetic energy, with noise
X_heavy = rng.uniform([50.0, 0.0], [100.0, 20.0], size=(100, 2))  # heavier bodies, measured separately

library = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "C"], num_variables=2)
dataset = Dataset(
    X[:400],
    library,
    y=y[:400],
    dataset_name="kinetic_energy",
    ground_truth=["C", "*", "X_0", "*", "X_1", "^2"],
    success_threshold=0.02,  # near the noise level: the default 1e-7 suits exact data only
    max_evaluations=5000,
    seed=0,
    # Data the search never sees: a test split, and extra data for measures of your own.
    test_X=X[400:],
    test_y=y[400:],
    aux_data={"heavy": {"X": X_heavy, "y": 0.5 * X_heavy[:, 0] * X_heavy[:, 1] ** 2}},
)
print(dataset)
print("Test split:", dataset.test.X.shape, "aux splits:", list(dataset.aux_data))

# ----------------------------------------------- A task from a formula ------------------------------------------
# from_samplers draws X from one sampler per variable and computes y; n_test adds a test split drawn the same way.
dataset = Dataset.from_samplers(
    ["0.5", "*", "X_0", "*", "X_1", "^2"],
    [UniformSampling(0.1, 10), UniformSampling(0, 20)],
    symbol_library=library,
    n_samples=500,
    n_test=200,
    seed=0,
    dataset_name="kinetic_energy",
)
print("\n", dataset.X.shape, dataset.test_X.shape, dataset.original_equation)

# The dataset remembers how its data was made: resample draws fresh data from the same distribution.
X_new, y_new = dataset.resample(100, seed=1)
print("Fresh data:", X_new.shape, y_new.shape)

# An extrapolation test: a copy whose test split is drawn from wider ranges ((a, b) stands for UniformSampling(a, b)).
# The copy is named after its new test data, since saving never replaces data cached under a name.
wider = dataset.resample_test(samplers=[(10, 20), (20, 40)], seed=1)
print("Extrapolation test:", wider.dataset_name, wider.test_X.shape)


# ---------------------------------------------- A benchmark of your own -----------------------------------------
# Tasks are only built, and their data only generated (then cached), when create_dataset asks for one.
class Mechanics(Benchmark):
    def __init__(self):
        super().__init__("mechanics", version="1.0.0")  # raise the version when a task's definition changes
        library = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "C"], num_variables=2)
        self.add_from_samplers(
            ["0.5", "*", "X_0", "*", "X_1", "^2"],
            [UniformSampling(0.1, 10), UniformSampling(0, 20)],
            symbol_library=library,
            dataset_name="kinetic_energy",
            n_samples=1000,
            seed=0,
            max_evaluations=10000,
        )
        self.add_from_samplers(
            ["X_0", "*", "X_1"],
            [LogUniformSampling(0.1, 100), UniformSampling(0, 10)],
            symbol_library=library,
            dataset_name="momentum",
            n_samples=1000,
            seed=0,
            max_evaluations=10000,
        )


benchmark = Mechanics()
print()
benchmark.list_datasets()
dataset = benchmark.create_dataset("kinetic_energy")

# to_dict saves the definition (no data, no class): from_dict builds the benchmark again, and the data is
# regenerated from the seeded samplers.
with open(OUT / "mechanics.json", "w") as f:
    json.dump(benchmark.to_dict(), f, indent=2)
rebuilt = Benchmark.from_dict(OUT / "mechanics.json")
print("Rebuilt from JSON:", rebuilt.create_dataset("momentum").X.shape)

# ----------------------------------------------- Where the data comes from --------------------------------------
# Generated data is cached in a per-user folder, by benchmark and version.
print("\nCached data of the benchmark:")
for entry in data_cache.list():
    if entry["benchmark"] == "mechanics":
        print(" ", entry["version"], entry["key"], entry["size_bytes"], "bytes")
