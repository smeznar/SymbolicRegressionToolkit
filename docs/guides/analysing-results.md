---
title: Analysing Results
---

# Analysing Results

[evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach] returns a
[Results][SRToolkit.evaluation.results.Results]: one
[EvalResult][SRToolkit.utils.types.EvalResult] per experiment. This guide reads them: the best
expressions, how fast they were found, how many proposals were valid, and how the found models do
on new data. The examples use three runs of ProGED on Nguyen-6:

```python
from SRToolkit.approaches import ProGED
from SRToolkit.dataset import Nguyen

dataset = Nguyen().create_dataset("NG-6").replace(budget=2000)  # y = sin(x) + sin(x + x^2)
results = dataset.evaluate_approach(ProGED(), num_experiments=3, initial_seed=0, verbose=False)
```

## One result per experiment

```python
for result in results:
    print(f"{result.best_expr}  error={result.min_error:.3g}  stop={result.stop_reason}")
```

```text
sin(X_0+(sin(X_0+X_0/X_0))/(X_0+X_0))  error=0.694  stop=budget:proposed
sin(X_0)  error=0.697  stop=budget:proposed
sin(X_0*X_0/(X_0))  error=0.697  stop=budget:proposed
```

Each result also has `success`, `evaluation_calls`, `num_evaluated` and `wall_time`.
`results.print_results()` prints them all, and `detailed=True` adds the models on the
Pareto front (see below).

## The best models

`top_models(k)` returns the `k` best [ModelResult][SRToolkit.utils.types.ModelResult]s, each
with its tokens, error, fitted constants and status:

```python
result = results[0]
for model in result.top_models(3):
    print("".join(model.expr), f"{model.best_error:.3g}", model.best_parameters, model.status)
```

```text
sin(X_0+(sin(X_0+X_0/X_0))/(X_0+X_0)) 0.694 [] ok
sin(X_0) 0.697 [] ok
sin((X_0)) 0.697 [] ok
```

`by=` sorts them by something else: the name of an augmentation, such as the score on a test split, a
function of the model, or a list of these. The result itself stays as it is.

```python
result.top_models(3, by="test_rmse")                    # needs a dataset with a test split
result.top_models(3, by=lambda model: len(model.expr))  # the shortest models
```

`pareto_front()` trades error against length: each model on it is the best of its length and
better than every shorter one.

```python
for model in result.pareto_front():
    print(len(model.expr), "".join(model.expr), f"{model.best_error:.3g}")
```

```text
1 X_0 11.6
3 X_0-X_0 0.979
4 sin(X_0) 0.697
21 sin(X_0+(sin(X_0+X_0/X_0))/(X_0+X_0)) 0.694
```

These are the errors after the run: once a search ends, its best expressions are fitted again more
thoroughly than the search can afford, which can change their order and turn the run into a success
(see [RefitSettings][SRToolkit.utils.settings.RefitSettings]). `error` and `parameters` stay what the
search found, `refitted_error` and `refitted_parameters` hold the better fit (`None` without one), and
`best_error` and `best_parameters` give the refitted values if there are any.

## How fast the search improved

Every evaluation is numbered, so a run can be read as an anytime curve, which uses the errors the
search found:

```python
print(result.best_so_far()[:4])         # (call, model index) at each improvement
print(result.best_error_within([10, 100, 1000]))
print(result.calls_to_threshold(0.7))   # first call below an error of 0.7
```

```text
[(1, 0), (2, 1), (11, 10), (29, 28)]
[1.37529066 0.69791272 0.69700209]
29
```

`calls_to_threshold()` without an argument uses the success threshold. It returns `None` when
the run never got there: when averaging over runs, treat that as "more than the budget", not as
missing.

By default these methods count the calls to `evaluate_expr`. `counts` gives the length of the run
in every count, and `count=` chooses another one:

```python
print(result.counts)
print(result.calls_to_threshold(0.7, count="generated"))
```

```text
{'generated': 4357, 'proposed': 2000, 'unique': 2000, 'scored': 2000, 'steps': 4357}
50
```

ProGED generated 4357 samples for its 2000 evaluations and skipped the rest, nearly all because it had
evaluated them before (`result.skips` counts them by reason). The error fell below 0.7 at the 29th evaluation, which was
the 50th sample. The counts are explained in [What is counted][SRToolkit.utils.types].

## How many proposals were valid

Each evaluated expression gets a status: `ok`, `invalid` (does not parse), `rejected` (breaks a
required constraint), `undefined` (no finite error, e.g. `log` of a negative number) or `error`
(the evaluation itself failed).

```python
counts = result.status_counts()
print(counts)
validity = 1 - counts["invalid"] / (sum(counts.values()) - counts["error"])
```

```text
{'ok': 1203, 'invalid': 0, 'rejected': 0, 'undefined': 797, 'error': 0}
```

ProGED samples from a grammar, so all its proposals parse and its validity is 1.
The statuses are explained in [The evaluator](../concepts/evaluator.md).

## Saving and loading

```python
from SRToolkit.evaluation import Results

results.save("ng6.json")
results = Results.load("ng6.json")
```

A run with a checkpoint can also be read from its checkpoint file with
[Results.from_checkpoint][SRToolkit.evaluation.results.Results.from_checkpoint] (see
[Benchmarking](benchmarking.md#checkpoints-surviving-crashes-and-extending-runs)).

## Adding information after the run

Result augmenters add data to finished results:

- [ExpressionSimplifier][SRToolkit.evaluation.result_augmentation.ExpressionSimplifier]: the
  simplified expressions;
- [ExpressionToLatex][SRToolkit.evaluation.result_augmentation.ExpressionToLatex]: their LaTeX;
- [HoldoutMetric][SRToolkit.evaluation.result_augmentation.HoldoutMetric]: their score on
  held-out data, e.g. fresh samples from the dataset's input distribution;
- [ConstraintFilter][SRToolkit.evaluation.result_augmentation.ConstraintFilter]: whether they satisfy
  given constraints, checked from the best model down until enough have passed.

```python
from SRToolkit.evaluation.result_augmentation import ExpressionSimplifier, ExpressionToLatex, HoldoutMetric

X_test, y_test = dataset.resample(1000, seed=123)
results.augment([
    ExpressionSimplifier(),
    ExpressionToLatex(),
    HoldoutMetric((X_test, y_test), metric="r2", background_knowledge=dataset.background_knowledge),
])
results.print_results(experiment_number=0)
```

```text
Dataset: NG-6
Approach: ProGED
Best expression: sin(X_0+(sin(X_0+X_0/X_0))/(X_0+X_0))
Error: 0.6944745824926785
Evaluated: 2000 expressions | Calls: 2000 | Success: False
Stopped: budget:proposed
Wall time: 3.770s

--- ExpressionSimplifier ---
Simplified: sin(X_0+sin(X_0+1)/(X_0+X_0))
--- ExpressionToLatex ---
LaTeX of the best expression: $\sin (X_{0} + \frac{\sin (X_{0} + \frac{X_{0}}{X_{0}})}{X_{0} + X_{0}})$
--- HoldoutMetric ---
Holdout r2 (best): 0.47015945143841986
```

The data is stored in each result's `augmentations`, by augmenter name, and saved with the
results. By default an augmenter covers the best expression and the top models (`scope="top"`), and
`HoldoutMetric` and `ConstraintFilter` also those on the Pareto front; `scope="pareto"` covers the models on the Pareto front and `scope="all"` every evaluated model. A
dataset with a test split scores every finished run on it automatically, under `test_<metric>`
(see [HoldoutSettings][SRToolkit.utils.settings.HoldoutSettings]);
[dataset.holdout_metric][SRToolkit.dataset.dataset.Dataset.holdout_metric] builds a
`HoldoutMetric` to score results again with other options.

For an augmenter of your own, see [Results](../concepts/results.md).

## Comparing many runs

[select][SRToolkit.analysis.runs.select] picks runs from an `ExperimentGrid` or from results,
[collect][SRToolkit.analysis.runs.collect] puts their values into rows, and
[iter_models][SRToolkit.analysis.runs.iter_models] goes through the models of one run. Results are read
one at a time, so a large grid does not have to fit in memory:

```python
from SRToolkit.analysis import collect, iter_models, select

runs = select(grid, approach=["ProGED", "DSR"], noise=[0, 0.01])
rows = collect(runs, ["success", "min_error", "num_evaluated"], length=lambda r: len(r.top_models(1)[0].expr))

with_exp = sum("exp" in model.expr for model in iter_models(runs[0].load(), ["top", "pareto"]))
```

Each row is a dict that starts with the dataset, approach, seed and noise of the run, so
`pandas.DataFrame(rows)` makes a table of them. Runs that are not finished are in `runs.missing`.

A grid keeps only the best models of each run. To go through all of them with `iter_models(result)`,
set `keep_checkpoint=True` or `keep_all_models=True` in the grid before running it.

## Drawing figures

[success_curve][SRToolkit.analysis.success.success_curve] shows how often each approach solves a dataset within
a budget. It reads the runs once and returns the curves, which hold the numbers and draw themselves:

```python
from SRToolkit.analysis import success_curve

curves = success_curve(grid)
figure = curves.plot("NG-6", noise=0)     # one dataset at one noise level
figure = curves.average().plot(noise=0)   # the average over all datasets
print(curves.average().caption(noise=0))  # what a reader has to know, for the figure's caption
curves[0].solved                          # the numbers of the first curve
```

`plot` returns a matplotlib figure that you can change further.

### Choosing what to show

- **One plot of an analysis:** the arguments of `plot`, i.e. `dataset`, `noise` and `noise_kind`. Leave out those
  with only one value.
- **Fewer runs:** `select` them before the analysis, e.g. some of the approaches, or the datasets to average over.
  `where` takes a function of a run's result, for anything else. Do not choose runs by how well they did, as that
  changes the share of solved runs.
- **Groups of your own:** make one analysis per group. Averages over easy and hard datasets, for example:

```python
from SRToolkit.analysis import make_style

groups = {"Easy": ["NG-1", "NG-2", "NG-3"], "Hard": ["NG-6", "NG-9", "NG-10"]}
runs = select(grid, noise=0)
style = make_style(runs, width=7)
with style.figure(columns=2) as (figure, axes):
    for ax, (name, datasets) in zip(axes, groups.items()):
        success_curve(select(runs, dataset=datasets)).average().plot(ax=ax)
        ax.set_title(name)
style.save(figure, "groups.pdf")
```

For anything that does not fit an analysis, `collect` gives the values as rows.

### The same look in every figure

[make_style][SRToolkit.analysis.style.make_style] sets the order, names and colours of the approaches and the size
and font of the figures. Make one style from all runs of a paper and pass it to every plot, so that an approach looks
the same everywhere:

```python
style = make_style(runs, order=["ProGED", "DSR"], labels={"DSR": "Deep SR"}, highlight=["ProGED"])
figure = curves.plot("NG-6", noise=0, style=style)
```

[style][SRToolkit.analysis.style] explains fonts, sizes and figures with several plots.

## Next steps

- Results of a whole grid of datasets and approaches:
  [Running Experiments](experiments.md).
- Complete script: [`examples/analysing_results.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/analysing_results.py).
