---
title: "Tutorial: A Small Study"
---

# Tutorial: A Small Study

This tutorial goes through a whole study on one task: define it, run an approach, use what is known
about the task to do better, compare the two setups properly, and hand the study to someone else.
Each step is short and links to the guide that covers it in full. Everything runs locally in a minute
or two; no download is needed.

The task: the period $T$ of a pendulum of length $L$, measured on planets with different
gravitational accelerations $g$. The law to find is $T = 2\pi\sqrt{L/g}$.

## 1. Define the task

[Dataset.from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers] samples the inputs and
computes the target from a formula; the formula is hidden from the approaches. The rest describes
the task: what the variables are, their units, and a hint that the answer should be dimensionally
consistent. `n_test` keeps 200 extra points aside to check the models on later.

```python
from SRToolkit.dataset import Dataset, VariableInfo
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils import units as u
from SRToolkit.utils.expression_constraints import ConsistentUnits

library = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "exp", "sin", "C"], num_variables=2)

task = Dataset.from_samplers(
    ["6.283", "*", "sqrt", "(", "X_0", "/", "X_1", ")"],  # 2*pi*sqrt(L/g)
    [UniformSampling(0.1, 2), UniformSampling(1, 25)],
    symbol_library=library, n_samples=300, n_test=200, seed=0, max_evaluations=2000,
    dataset_name="pendulum", benchmark="tutorial", version="1.0.0",
    description="Period of small swings of a pendulum, measured on several planets.",
    variables={
        "X_0": VariableInfo("L", "length of the pendulum", u.m),
        "X_1": VariableInfo("g", "gravitational acceleration", u.m / u.s**2),
    },
    target=VariableInfo("T", "period", u.s),
    advisory_constraints=[ConsistentUnits({"X_0": u.m, "X_1": u.m / u.s**2}, u.s)],
)
print(task.describe())
```

```text
Task: Period of small swings of a pendulum, measured on several planets.
Target: T: period [s]
Variables:
  X_0: L: length of the pendulum [m]
  X_1: g: gravitational acceleration [m s^-2]
Symbols: +, -, *, /, sqrt, sin, exp, ^2, C, X_0, X_1
Free constants are fitted in [-5.0, 5.0].
Input distribution:
  X_0: uniform on [0.1, 2]
  X_1: uniform on [1, 25]
Enforced constraints (expressions that break them are rejected):
  - at most 8 free constants
Hints (advisory, may be ignored):
  - dimensionally consistent, with unit s
```

`max_evaluations=2000` is the budget of one run: the number of expressions an approach may
evaluate. More: [Creating a Custom Dataset](custom-dataset.md),
[Describing a Task](describing-a-task.md).

## 2. A first run

ProGED samples expressions from a grammar built from the task's symbols, fits their constants
and keeps the best. Two runs, with seeds 0 and 1:

```python
from SRToolkit.approaches import ProGED

results = task.evaluate_approach(ProGED(), num_experiments=2, initial_seed=0, verbose=False)
for result in results:
    best = result.top_models(1)[0]
    print(result.best_expr, f"{result.min_error:.2g}", [v.message for v in best.advisory_violations])
```

```text
X_0-exp(C*X_1)*C+(X_0/(C))/C 0.36 ['exp(C*X_1): argument has unit m s^-2']
C+X_0/(C/X_1-C/X_1*X_1)^2/X_1 0.18 ['C/X_1-C/X_1*X_1: operands have units m^-1 s^2 and 1']
```

Neither run found the law: the best expressions have an RMSE of 0.2 to 0.4 s, and the unit hint
shows they make no physical sense. Nine symbols allow far too many expressions for 2000
evaluations. More: [Benchmarking SR Approaches](benchmarking.md).

## 3. Use what you know

The units already say a lot: from a length in m and an acceleration in m/s², the only way to make
seconds is $\sqrt{L/g}$, times a number. So a grammar with just `*`, `/`, `sqrt` and a constant
should be enough. ProGED takes it as `grammar`; `name` tells this setup apart from the first:

```python
small = ProGED(grammar=SymbolLibrary.from_symbol_list(["*", "/", "sqrt", "C"], num_variables=2), name="ProGED-small")

results = task.evaluate_approach(
    small, num_experiments=2, initial_seed=0, verbose=False, checkpoint_dir="runs", keep_checkpoint=True
)
for result in results:
    print(result.best_expr, f"{result.min_error:.2g}", result.success, result.evaluation_calls)
```

```text
sqrt(X_0*C/C*X_0/X_1/X_0) 0.39 False 2000
sqrt(X_0/X_0/X_0)*X_0/C/sqrt(X_1) 5.9e-08 True 758
```

The second run found the law after 758 evaluations and stopped (`success` means the error fell
below the task's threshold). The first ran out of budget. Because it was run with a checkpoint,
it can be continued with a larger budget instead of started again:

```python
extended = task.extend_run(small, results[0].checkpoint["path"], max_evaluations=6000)
print(extended[0].best_expr, f"{extended[0].min_error:.2g}", extended[0].success, extended[0].evaluation_calls)
```

```text
(X_0*C/X_1*X_0*sqrt(C*(X_1)/X_0)/X_0/C) 6e-09 True 2215
```

More: [checkpoints](benchmarking.md#checkpoints-surviving-crashes-and-extending-runs),
[Grammar-Guided Generation](grammars.md).

## 4. Compare the two setups

Two runs each say little. An [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]
runs every combination of datasets, approaches and seeds as separate jobs, each saved to its own
file, so the comparison can be stopped and resumed, or spread over a cluster:

```python
from SRToolkit.experiments import ExperimentGrid

grid = ExperimentGrid(datasets=[task], approaches=[ProGED(), small], num_experiments=5, results_dir="runs/pendulum")
for job in grid.create_jobs():
    job.run()
grid.progress()

for approach in ["ProGED", "ProGED-small"]:
    results = grid.load_results("pendulum", approach)
    print(approach, sum(result.success for result in results), "of", len(results), "found the law")
```

```text
Dataset           ProGED  ProGED-small
--------------------------------------
pendulum             5/5           5/5
ProGED 1 of 5 found the law
ProGED-small 4 of 5 found the law
```

More: [Running Experiments](experiments.md).

## 5. Check the models

A small error on the data a model was fitted to is not the whole story. Augmenters add
information to finished results; here a simpler form of each best expression and its $R^2$ on the
200 held-out points:

```python
from SRToolkit.evaluation.result_augmentation import ExpressionSimplifier, HoldoutMetric

results = grid.load_results("pendulum", "ProGED-small")
results.augment([
    ExpressionSimplifier(task.symbol_library),
    HoldoutMetric(task.test, metric="r2", background_knowledge=task.background_knowledge),
])
for result in results:
    print(result.augmentations["ExpressionSimplifier"]["simplified_best_expr"],
          f"{result.augmentations['HoldoutMetric']['best_value']:.4f}")
```

```text
sqrt(X_0*(C/C/X_1)) 0.8713
X_0/C*sqrt(1/X_0/X_1) 1.0000
C/C*C*(C/sqrt(X_1/X_0)/C) 1.0000
sqrt(X_0*X_1)/X_1*(C/C) 1.0000
C*sqrt(X_1*X_0)/(X_1*C) 1.0000
```

The four runs that found the law predict the held-out points perfectly; the first, which did
not, explains 87 % of their variance. Simplifying keeps every fitted constant, so a `C/C` stays: two
fitted parameters that stand for one number, such as the $2\pi$ of the law. More: [Analysing Results](analysing-results.md),
[Expression Manipulation](expression-manipulation.md#rewriting-constants).

## 6. Share the study

[share.save][SRToolkit.share.save] writes the grid into one archive: the task, its data, both
approach setups and, with `results=True`, the finished runs:

```python
from SRToolkit import share

share.save(grid, "pendulum.zip", results=True)
```

A colleague loads it with `share.load("pendulum.zip")`, checks the results, and can rerun or extend
any job. More: [Sharing Tasks, Grids and Code](sharing.md).

## Where to go next

- Run the built-in benchmarks: [Benchmarking SR Approaches](benchmarking.md).
- Bring your own method: [Implementing a Custom Approach](custom-approach.md).
- The ideas behind the classes: [Concepts](../concepts/index.md).
