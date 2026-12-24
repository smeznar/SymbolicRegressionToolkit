---
title: Benchmarking SR Approaches
---

# Benchmarking SR Approaches

This guide runs an approach on the built-in benchmarks: choosing a task, setting the budget,
watching a run, and keeping runs safe with checkpoints. To read the results, see
[Analysing Results](analysing-results.md); to run many datasets and approaches at once, see
[Running Experiments](experiments.md).

## Loading a benchmark

SRToolkit ships with three benchmarks. Their data is fetched on first use and kept in the
[data cache](../concepts/data.md), so later runs start at once.

```python
from SRToolkit.dataset import Feynman, Nguyen, SRSD_Feynman

nguyen = Nguyen()          # 10 polynomial and trigonometric equations
feynman = Feynman()        # 100 physics equations, ~35 MB on first use
srsd = SRSD_Feynman()      # 120 physics equations with realistic input ranges, ~37 MB on first use
```

## Choosing a task

`list_datasets` prints the tasks of a benchmark and returns their names; `create_dataset` builds
one as a [Dataset][SRToolkit.dataset.dataset.Dataset]:

```python
print(nguyen.list_datasets(num_variables=2, verbose=False))

dataset = nguyen.create_dataset("NG-5")
print(dataset.X.shape, dataset.y.shape, dataset.original_equation)
print(dataset.describe())
```

```text
['NG-9', 'NG-10']
(10000, 1) (10000,) y = sin(x^2)*cos(x)-1
Symbols: +, -, *, /, sqrt, sin, cos, exp, ln, ^2, ^3, X_0
Input distribution:
  X_0: uniform on [-20, 20]
Enforced constraints (expressions that break them are rejected):
  - at most 8 free constants
```

`describe()` is what an approach may know about the task, without the answer; `print(dataset)`
adds the answer and how expressions are scored. Both are shown in [Datasets](../concepts/datasets.md).

To run on fresh data from the same input distribution, pass `n_samples` (and a `seed`). The
stored data is not changed: the new dataset is named `NG-5_<hash>`, after the data it holds, so
its cached data and results stay apart from those of `NG-5`:

```python
small = nguyen.create_dataset("NG-5", n_samples=500, seed=1)
print(small.X.shape)
```

```text
(500, 1)
```

Each dataset also has a test set, 2000 other rows from the same input ranges, in `dataset.test_X`
and `dataset.test_y`. The search never sees it; finished runs are scored on it, as `test_rmse`
(see [Analysing Results](analysing-results.md)). To see how expressions behave outside the training
range, replace it with rows from another range:

```python
wider = dataset.resample_test(2000, samplers=[(20, 40)], seed=1)  # trained on [-20, 20]
print(wider.test_X.shape, wider.test_X.min() >= 20)
```

```text
(2000, 1) True
```

## Running an approach

[evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach] runs independent
experiments, seeded `initial_seed`, `initial_seed + 1`, ... Each one stops when an expression's
error falls below the dataset's `success_threshold` or its `budget` runs out
(100 000 for Nguyen):

```python
from SRToolkit.approaches import ProGED

dataset = dataset.replace(budget=2000)
results = dataset.evaluate_approach(ProGED(), num_experiments=5, initial_seed=0, top_k=20)
```

`top_k` is the number of best expressions kept per experiment. Every evaluated expression is kept
too (`keep_all_models=True`), which the analysis methods use; pass `keep_all_models=False` for
long runs (several days) that would not fit in memory.

An `int` budget limits the calls to `evaluate_expr`, repeats included. A
[Budget][SRToolkit.utils.types.Budget] can limit other things too, and ends the run at the first
limit it reaches:

```python
from SRToolkit.utils.types import Budget

dataset = dataset.replace(budget=Budget(scored=2000, time=3600))
```

This stops a run after 2000 distinct expressions were scored, or after an hour. Compare approaches
under the same budget, and prefer a count to a time limit, which makes runs impossible to reproduce
exactly. The counts are explained in [What is counted][SRToolkit.utils.types].

To change how expressions are scored, make a copy with
[replace][SRToolkit.dataset.dataset.Dataset.replace]. This one is ranked by
[BED](../concepts/measures.md), which compares the behavior of expressions instead of fitting them:

```python
bed_dataset = dataset.replace(ranking_function="bed", budget=500)
bed_results = bed_dataset.evaluate_approach(ProGED(), num_experiments=1, initial_seed=0)
```

A new ranking also resets the success threshold to its own default, because the benchmark's threshold
is an RMSE. `replace` takes a `success_threshold` and `settings` as well.

## Watching and stopping a run

Callbacks receive an event for each evaluated expression and each new best one, and can stop the
run. Pass them to `evaluate_approach`:

```python
from SRToolkit.evaluation.callbacks import EarlyStoppingCallback, LoggingCallback, ProgressBarCallback
from SRToolkit.utils.types import Budget

results = dataset.evaluate_approach(
    ProGED(),
    num_experiments=5,
    callbacks=[
        ProgressBarCallback(),
        EarlyStoppingCallback(budget=Budget(time=600)),  # 10 minutes
        LoggingCallback("logs/{dataset_name}_{seed}.log"),
    ],
)
```

| Callback | What it does |
|---|---|
| [ProgressBarCallback][SRToolkit.evaluation.callbacks.ProgressBarCallback] | shows a progress bar over the budget |
| [EarlyStoppingCallback][SRToolkit.evaluation.callbacks.EarlyStoppingCallback] | stops each experiment at a threshold or budget of its own, e.g. a time limit |
| [LoggingCallback][SRToolkit.evaluation.callbacks.LoggingCallback] | writes each new best expression to a file or the terminal |

For anything else, subclass [Callback][SRToolkit.evaluation.callbacks.Callback] and override the
events you need. This one prints every improvement:

```python
from SRToolkit.evaluation.callbacks import BestExpressionFound, Callback


class PrintEveryImprovement(Callback):
    def on_best_expression(self, event: BestExpressionFound):
        print(f"  [{event.evaluation_number}] {event.expression}  error={event.error:.3g}")


results = dataset.evaluate_approach(
    ProGED(), num_experiments=1, initial_seed=0, verbose=False, callbacks=[PrintEveryImprovement()]
)
```

```text
  [1] X_0  error=11.7
  [2] X_0/X_0  error=2.04
  [11] X_0-X_0  error=1.1
  [39] X_0-X_0/X_0-X_0  error=0.49
```

To stop the run, return a reason (a string) from `on_expr_evaluated`, `on_best_expression` or
`on_skip`; it is saved as the result's `stop_reason`. The events and their order are described in
[Callbacks](../concepts/callbacks.md).

## Checkpoints: surviving crashes and extending runs

With `checkpoint_dir`, each experiment writes what it evaluates to a file as it goes, at
`checkpoint_dir/{dataset}/{approach}/exp_{seed}.sqlite`:

```python
results = dataset.evaluate_approach(
    ProGED(), num_experiments=2, initial_seed=0, checkpoint_dir="runs", keep_checkpoint=True
)
```

- **Interrupted or crashed run:** call `evaluate_approach` again with the same arguments and
  `resume=True`. Finished experiments are read back, an interrupted one continues from its last
  snapshot (taken every 5 minutes, `snapshot_interval`), and the rest run. Ctrl-C stops a run
  cleanly and keeps its checkpoints.
- **Results from a checkpoint alone**, e.g. of a run that was killed:
  `Results.from_checkpoint("runs/NG-5/ProGED/exp_0.sqlite")`.
- **A larger budget afterwards:** with `keep_checkpoint=True`, the checkpoints of finished
  experiments are kept, and [extend_run][SRToolkit.dataset.dataset.Dataset.extend_run] continues
  one with new limits. The result is the same as a run that had them from the start:

```python
path = results[0].checkpoint["path"]
extended = dataset.extend_run(ProGED(), path, budget=4000)
print(results[0].evaluation_calls, "->", extended[0].evaluation_calls)
```

```text
2000 -> 4000
```

Resuming and extending continue from a snapshot, which needs an approach with the step interface
(as ProGED has; see [Approaches](../concepts/approaches.md)). What a resume must match, and why, is
in [The evaluator](../concepts/evaluator.md).

## Next steps

- Read, compare and post-process what the runs found: [Analysing Results](analysing-results.md).
- Run every dataset of a benchmark with several approaches and seeds, locally or on a cluster:
  [Running Experiments](experiments.md).
- Complete script: [`examples/benchmarking.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/benchmarking.py).
