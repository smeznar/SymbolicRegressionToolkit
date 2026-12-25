---
title: Creating a Custom Dataset
---

# Creating a Custom Dataset

A [Dataset][SRToolkit.dataset.dataset.Dataset] is one symbolic regression task: the data, the
symbols expressions may use, and how expressions are scored. This guide makes one from your own
data and from a formula, adds held-out data, and groups tasks into a benchmark. To tell approaches
more about a task (units, hints, constant priors), see [Describing a Task](describing-a-task.md).

## A task from your data

Give the inputs `X` (one column per variable), the targets `y`, and a
[SymbolLibrary][SRToolkit.utils.symbol_library.SymbolLibrary] with the symbols expressions may
use. Variables are called `X_0`, `X_1`, ... in column order; `C` is a free constant, fitted for
each expression.

```python
import numpy as np

from SRToolkit.dataset import Dataset
from SRToolkit.utils import SymbolLibrary

rng = np.random.default_rng(0)
X = rng.uniform([0.1, 0.0], [10.0, 20.0], size=(500, 2))  # mass in kg, speed in m/s
y = 0.5 * X[:, 0] * X[:, 1] ** 2 + rng.normal(0, 0.01, 500)  # kinetic energy, with noise

library = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "C"], num_variables=2)
dataset = Dataset(
    X, library, y=y,
    dataset_name="kinetic_energy",
    ground_truth=["C", "*", "X_0", "*", "X_1", "^2"],
    success_threshold=0.02,
    budget=5000,
    seed=0,
)
print(dataset)
```

```text
Dataset for target expression y = C*X_0*X_1^2.
Expressions are ranked based on the RMSE ranking function.
Expressions are deemed successful if the root mean squared error is less than 0.02. However, we advise that you check the best performing expressions manually to ensure they are correct.
Symbols: +, -, *, /, sqrt, ^2, C, X_0, X_1
Free constants are fitted in [-5.0, 5.0].
Enforced constraints (expressions that break them are rejected):
  - at most 8 free constants
```

The main arguments:

| Argument | Meaning |
|---|---|
| `ground_truth` | the answer, as tokens, if known; used for reporting and by BED ranking |
| `ranking_function` | how expressions are scored: `"rmse"` (default) or `"bed"` |
| `success_threshold` | error below which an expression counts as found. The default `1e-7` suits exact data; with noisy data, set it near the noise level, as here |
| `budget` | when each run ends: the most calls to `evaluate_expr`, or a [Budget][SRToolkit.utils.types.Budget] with other limits, e.g. on time; `None` (default) for no limit |
| `max_constants` | most free constants an expression may have; expressions with more are rejected. Default 8 (the "at most 8 free constants" above); negative for no limit |
| `max_expr_length` | most symbols an expression may have, brackets not counted; default and negative: no limit |
| `seed` | the default seed of runs on this dataset |

The dataset is ready to run, e.g. `dataset.evaluate_approach(ProGED())` (see
[Benchmarking](benchmarking.md)). The available symbols are listed in
[SymbolLibrary.default_symbols][SRToolkit.utils.symbol_library.SymbolLibrary.default_symbols];
symbols of your own are added as shown in
[Expression Manipulation](expression-manipulation.md).

## A task from a formula

When the task is a known formula, [Dataset.from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers]
draws `X` from one sampler per variable and computes `y`:

```python
from SRToolkit.dataset.sampling import UniformSampling

dataset = Dataset.from_samplers(
    ["0.5", "*", "X_0", "*", "X_1", "^2"],
    [UniformSampling(0.1, 10), UniformSampling(0, 20)],
    symbol_library=library,
    n_samples=500,
    n_test=200,
    seed=0,
    dataset_name="kinetic_energy",
)
print(dataset.X.shape, dataset.test_X.shape, dataset.original_equation)
```

```text
(500, 2) (200, 2) y = 0.5*X_0*X_1^2
```

The dataset remembers how its data was made, so it can be regenerated, and
`dataset.resample(n, seed)` draws fresh data from the same distribution. The samplers:

| Sampler | Draws |
|---|---|
| [UniformSampling(a, b)][SRToolkit.dataset.sampling.UniformSampling] | uniformly from $[a, b]$ |
| [LogUniformSampling(a, b)][SRToolkit.dataset.sampling.LogUniformSampling] | uniformly on a log scale, for values spanning orders of magnitude |
| [IntegerUniformSampling(a, b)][SRToolkit.dataset.sampling.IntegerUniformSampling] | integers from $a$ to $b$ |

With $a \ge 0$, `mirror=True` also draws from the negated interval ($[-b, -a] \cup [a, b]$). Other
distributions are a subclass of [Sampler][SRToolkit.dataset.sampling.Sampler] away (see
[Samplers, data sources and the cache](../concepts/data.md)). A pair `(a, b)` stands for
`UniformSampling(a, b)`, so `[(0.1, 10), (0, 20)]` gives the samplers above.

## Held-out and extra data

A dataset can carry data the search never sees:

- **a test split**, `test_X` and `test_y` (or `n_test` with `from_samplers`). It is available as
  `dataset.test`, and every finished run is scored on it automatically (see
  [Adding information after the run](analysing-results.md#adding-information-after-the-run));
- **auxiliary splits**, `aux_data={"name": {"X": ..., "y": ...}}`, for measures of your own, e.g.
  measurements under other conditions.

A test split drawn like the search data shows how well the models interpolate. To see how they
extrapolate, draw it from other ranges: pass `test_samplers` to `from_samplers`, or call
[resample_test][SRToolkit.dataset.dataset.Dataset.resample_test] on an existing dataset, which
returns a copy with a new test split:

```python
wider = dataset.resample_test(samplers=[(10, 20), (20, 40)], seed=1)
print(wider.dataset_name, wider.test_X.shape)
```

```text
kinetic_energy_test_a47c462a (200, 2)
```

The copy is named after its data because data cached under a name is never replaced:
saving a dataset whose data differs from what the cache holds under its name raises. Give
`dataset_name` to choose the name yourself.

## Noisy targets

[with_noise][SRToolkit.dataset.dataset.Dataset.with_noise] returns a copy with noise on the `y`
the search runs on, with standard deviation `level * std(y)`, so a level means the same
signal-to-noise ratio on every dataset. `X` and the test split stay as they are, so every run is still scored on clean
test data. For a noise axis in an experiment, give `noise_levels` to the grid instead (see
[Running Experiments](experiments.md#noise-levels)); a copy is for runs of your own:

```python
for level in [0.001, 0.01, 0.1]:
    noisy = dataset.with_noise(level, seed=1)
    print(noisy.dataset_name, noisy.dataset_metadata["noise"]["level"])
```

```text
kinetic_energy_noise0.001_9d023388 0.001
kinetic_energy_noise0.01_3e8c63b8 0.01
kinetic_energy_noise0.1_ef13778e 0.1
```

`kind` picks `"gaussian"` (default), `"uniform"` or `"laplace"` noise, or `"srbench"`: Gaussian
noise scaled by `sqrt(mean(y**2))` as SRBench does, so levels compare with SRBench's. The success
threshold is
not changed: the default `1e-7` is out of reach on noisy targets, so set one near the noise level,
or judge success by the test scores.

## A benchmark of your own

A [Benchmark][SRToolkit.dataset.benchmark.Benchmark] is a named, versioned collection of tasks.
Subclass it and add each task; the tasks are only built, and their data only generated, when
`create_dataset` asks for one:

```python
from SRToolkit.dataset import Benchmark
from SRToolkit.dataset.sampling import LogUniformSampling


class Mechanics(Benchmark):
    def __init__(self):
        super().__init__("mechanics", version="1.0.0")
        library = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "C"], num_variables=2)
        self.add_from_samplers(
            ["0.5", "*", "X_0", "*", "X_1", "^2"],
            [UniformSampling(0.1, 10), UniformSampling(0, 20)],
            symbol_library=library, dataset_name="kinetic_energy", n_samples=1000, seed=0,
            budget=10000,
        )
        self.add_from_samplers(
            ["X_0", "*", "X_1"],
            [LogUniformSampling(0.1, 100), UniformSampling(0, 10)],
            symbol_library=library, dataset_name="momentum", n_samples=1000, seed=0,
            budget=10000,
        )


benchmark = Mechanics()
benchmark.list_datasets()
dataset = benchmark.create_dataset("kinetic_energy")
```

```text
kinetic_energy: 2 variables, Expression: y = 0.5*X_0*X_1^2
momentum:       2 variables, Expression: y = X_0*X_1
```

- [add_from_samplers][SRToolkit.dataset.benchmark.Benchmark.add_from_samplers] adds a task made
  from a formula, as above;
- [add_dataset][SRToolkit.dataset.benchmark.Benchmark.add_dataset] adds one from arrays or from a
  data source (below); its arguments are those of `Dataset`;
- [add_dataset_instance][SRToolkit.dataset.benchmark.Benchmark.add_dataset_instance] adds a
  `Dataset` you already built.

Generated data is stored in the data cache under the benchmark's name and version. When a task's
definition changes, raise the `version`, so old and new data are not mixed.
`benchmark.to_dict()` saves the benchmark's definition as JSON, and `Benchmark.from_dict` builds
it again from that file, without your class; [share.save][SRToolkit.share.save] adds the data and
your code (see [Sharing](sharing.md)).

## Where the data comes from

Each task's `data_source` says how its data is obtained when it is not in the cache yet:

| Source | Gets the data by |
|---|---|
| [SampleSource][SRToolkit.dataset.data_source.SampleSource]`(n_samples, seed)` | sampling the task's samplers and computing the ground truth (what `add_from_samplers` uses) |
| [UrlSource][SRToolkit.dataset.data_source.UrlSource]`(url)` | downloading an archive, e.g. one written by `share.save` |
| [FallbackSource][SRToolkit.dataset.data_source.FallbackSource]`([...])` | trying sources in order, e.g. download, and sample if that fails (as Nguyen does) |
| [NoisySource][SRToolkit.dataset.data_source.NoisySource]`(...)` | adding noise to another task's data (what a seeded `with_noise` uses) |
| none | nothing: the arrays were given directly and are kept in the cache |

A source of your own (a simulator, a database) is a subclass of
[DataSource][SRToolkit.dataset.data_source.DataSource] with `materialize`, `to_dict` and
`from_dict`.

The cache lives in a per-user data folder ([data_root][SRToolkit.dataset.data_cache.data_root]);
set the environment variable `SRTOOLKIT_DATA_DIR` to move it.
[data_cache][SRToolkit.dataset.data_cache] lists and cleans it:

```python
from SRToolkit.dataset import data_cache

for entry in data_cache.list():
    print(entry["benchmark"], entry["version"], entry["key"], entry["size_bytes"])
data_cache.gc()  # delete all but the newest version of each benchmark
```

If a task's definition changes but its version does not, loading it warns that the cached data
no longer matches; `dataset.refresh()` regenerates it.

## Next steps

- Units, hints and constant priors that approaches can use: [Describing a Task](describing-a-task.md).
- Hand the benchmark, with its data and code, to someone else: [Sharing](sharing.md).
- Complete script: [`examples/custom_dataset.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/custom_dataset.py).
