---
title: Quickstart
---

# Quickstart

## Installation

=== "pip"

    Install the latest stable release:

    ```bash
    pip install symbolic-regression-toolkit
    ```

=== "From GitHub"

    Install the development version, with the latest features:

    ```bash
    pip install git+https://github.com/smeznar/SymbolicRegressionToolkit
    ```

=== "With approaches"

    Also install PyTorch and pymoo, which EDHiE needs:

    ```bash
    pip install 'symbolic-regression-toolkit[approaches]'
    ```

!!! note "Python 3.10 and 3.14 on macOS, 3.14 on Windows and ARM Linux"
    SRToolkit's simplifier depends on egglog, which has no prebuilt package for these
    platforms, so pip compiles it from source. Install a Rust compiler first
    ([rustup.rs](https://rustup.rs)), or use Python 3.11–3.13.

## Your first run

Run ProGED, a grammar-based approach that ships with SRToolkit, on the first task of the
Nguyen benchmark:

```python
from SRToolkit.approaches import ProGED
from SRToolkit.dataset import Nguyen
from SRToolkit.utils import simplify

dataset = Nguyen().create_dataset("NG-1")  # y = x + x^2 + x^3
dataset.max_evaluations = 5000  # budget: expressions evaluated per run

results = dataset.evaluate_approach(ProGED(), num_experiments=3, initial_seed=0)

for result in results:
    best = simplify(result.top_models()[0].expr, dataset.symbol_library)
    print(f"{best}  error={result.min_error:.1e}  success={result.success}")
```

It takes about ten seconds and prints:

```text
Running experiment 1/3
Running experiment 2/3
Running experiment 3/3
X_0+X_0^2+X_0^3  error=3.4e-13  success=True
X_0+(X_0^2+X_0^3)  error=3.2e-13  success=True
X_0^2+X_0+X_0^3  error=3.4e-13  success=True
```

All three runs found the equation.

## What happened

- `Nguyen()` is a **benchmark**, a collection of tasks. `create_dataset("NG-1")` builds one task, a
  [Dataset][SRToolkit.dataset.dataset.Dataset]: the data, the symbols expressions may use, and how
  expressions are scored (RMSE by default). `print(dataset)` describes it.
- `evaluate_approach` ran three **experiments** with seeds 0, 1 and 2. In each one, ProGED proposed
  expressions, the dataset's evaluator fitted and scored them, and the run stopped when an
  expression's error fell below the success threshold or the budget ran out.
- `results` holds one [EvalResult][SRToolkit.utils.types.EvalResult] per experiment: the best
  expression, its error, whether it counts as a success, the top models and more.
  `results.print_results()` prints a full report.
- ProGED's expressions come unsimplified (`X_0*exp(X_0-X_0)*X_0*X_0`);
  [simplify][SRToolkit.utils.expression_simplifier.simplify] rewrites them.

## Next steps

- Follow a whole study, from your own task to shared results: [Tutorial](tutorial.md).
- Compare approaches on the built-in benchmarks (Nguyen, Feynman, SRSD-Feynman):
  [Benchmarking](benchmarking.md).
- Run many datasets, approaches and seeds, locally or on a cluster, including EDHiE:
  [Running Experiments](experiments.md).
- Bring your own data: [Creating a Custom Dataset](custom-dataset.md).
- Add your own method: [Implementing a Custom Approach](custom-approach.md).
- Work with expressions directly: [Expression Manipulation](expression-manipulation.md).
- See how the parts fit together in [Concepts](../concepts/index.md), or find the right class for a
  task in the [API reference](../references/index.md#SRToolkit--where-to-start).
