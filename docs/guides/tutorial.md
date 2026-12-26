---
title: "Tutorial: A Small Study"
---

# Tutorial: A Small Study

Results of symbolic regression approaches are often hard to compare: each paper uses its own
data, symbols, budget and way of fitting constants. In SRToolkit, all of these belong to the
**task**, and every approach run on a task gets exactly the same conditions. This tutorial goes
through a small study that way: define a task, write a simple approach of your own, compare it with
a built-in one, check the models, and hand the study to someone else.

Each step is short and links to the guide that covers it in full. Everything runs locally in a
minute or two; no download is needed.

The task: the period $T$ of a pendulum of length $L$, measured on planets with different
gravitational accelerations $g$. The law to find is $T = 2\pi\sqrt{L/g}$.

## 1. Define the task

[Dataset.from_samplers][SRToolkit.dataset.dataset.Dataset.from_samplers] samples the inputs and
computes the target from a formula; the formula is hidden from the approaches. The rest describes
the task:

- `symbol_library`: the symbols expressions may use, and `budget`, when each run ends (here after
  500 evaluations);
- what the variables are and their units, with a hint that the answer should be dimensionally
  consistent;
- a second hint, as a `reference_grammar`: a guess at the form of the answer. Dimensional analysis
  suggests that the period scales like $\sqrt{L/g}$, so the grammar keeps every symbol but makes
  `*`, `/` and `sqrt` more likely and `+`, `-`, `sin` and `exp` less likely. A guess can be wrong,
  which is why it is a hint and not a rule;
- `n_test`: 200 extra points kept aside to check the models on later.

The grammar has the structure of the one SRToolkit builds from the symbols
(`Grammar.from_symbol_library(library)`), with other probabilities in brackets: `E` is a sum, `F`
a product, `T` a factor, `R` a function application. [Grammar-Guided Generation](grammars.md)
explains the format.

```python
from SRToolkit.dataset import Dataset, VariableInfo
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils import units as u
from SRToolkit.utils.expression_constraints import ConsistentUnits
from SRToolkit.utils.grammar import Grammar

library = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "exp", "sin", "C"], num_variables=2)
likely_form = Grammar.from_grammar_string("""
E -> E '+' F [0.05] | E '-' F [0.05] | F [0.9]
F -> F '*' T [0.25] | F '/' T [0.25] | T [0.5]
T -> R [0.3] | K [0.2] | V [0.5]
K -> 'C' [1.0]
R -> 'sqrt' '(' E ')' [0.6] | 'sin' '(' E ')' [0.05] | 'exp' '(' E ')' [0.05] | '(' E ')' '^2' [0.05] | '(' E ')' [0.25]
V -> 'X_0' [0.5] | 'X_1' [0.5]
""", start="E")

task = Dataset.from_samplers(
    ["6.283", "*", "sqrt", "(", "X_0", "/", "X_1", ")"],  # 2*pi*sqrt(L/g)
    [UniformSampling(0.1, 2), UniformSampling(1, 25)],
    symbol_library=library, n_samples=300, n_test=200, seed=0, budget=500,
    dataset_name="pendulum", benchmark="tutorial", version="1.0.0",
    description="Period of small swings of a pendulum, measured on several planets.",
    variables={
        "X_0": VariableInfo("L", "length of the pendulum", u.m),
        "X_1": VariableInfo("g", "gravitational acceleration", u.m / u.s**2),
    },
    target=VariableInfo("T", "period", u.s),
    advisory_constraints=[ConsistentUnits({"X_0": u.m, "X_1": u.m / u.s**2}, u.s)],
    reference_grammar=likely_form,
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
Reference grammar: given
```

Hints are knowledge an approach *may* use; using them well is part of what makes an approach good.
More: [Creating a Custom Dataset](custom-dataset.md), [Describing a Task](describing-a-task.md).

## 2. Write a baseline

An approach gets the run's [Evaluator][SRToolkit.evaluation.evaluator.Evaluator], proposes
expressions to it, and stops when it says so. The evaluator fits the constants, scores each
expression, and counts the budget, the same way for every approach. A baseline that samples
random expressions from all of the task's symbols and ignores the hints takes a few lines. Put it
in its own file, `baseline.py`, so that grids and archives can import it later:

```python
# baseline.py
import numpy as np

from SRToolkit.approaches import Approach
from SRToolkit.utils.grammar import Grammar


class RandomSearch(Approach):
    """Samples expressions from all the task's symbols, ignoring the hints."""

    def __init__(self, name: str = "RandomSearch"):
        super().__init__(name)

    def search(self, evaluator, seed=None):
        np.random.seed(seed)  # the grammar samples with NumPy's global generator
        grammar = Grammar.from_symbol_library(evaluator.background_knowledge.symbol_library)
        while not evaluator.should_stop:
            expr = grammar.generate_one()
            if expr is None:  # the grammar gave up on this sample
                evaluator.count_skip("not_expression")
            elif evaluator.get_model(expr) is not None:  # evaluated before
                evaluator.count_skip("evaluated")
            else:
                evaluator.evaluate_expr(expr)
```

The baseline builds its grammar at the start of every run, which is cheap here. An approach that
prepares something costly for a task, such as a trained model, does it once in `adapt`; see
[Adapting before the search](custom-approach.md#adapting-before-the-search).

Two runs, with seeds 0 and 1:

```python
from baseline import RandomSearch

results = task.evaluate_approach(RandomSearch(), num_experiments=2, initial_seed=0, verbose=False)
for result in results:
    print(f"{result.best_expr}  (error {result.min_error:.2g})")
    for violation in result.top_models(1)[0].advisory_violations:
        print("  breaks a hint:", violation.message)
```

```text
exp((C-X_0*X_1-X_1*X_0*C)/X_1-C)/X_0/X_1*X_0  (error 0.42)
  breaks a hint: C-X_0*X_1: operands have units 1 and m^2 s^-2
X_0/X_1*C/exp((X_0+(C))*X_0)+(X_0/X_1)/X_0+X_0/X_0*C*X_0/X_0  (error 0.37)
  breaks a hint: X_0+C: operands have units m and 1
```

Neither run found the law: the best expressions miss by about 0.4 s, and the unit hint shows
they make no physical sense. Nine symbols allow far too many expressions for 500 evaluations.
More: [Implementing a Custom Approach](custom-approach.md).

## 3. Run a built-in approach

ProGED also samples from a grammar, but when the task has a reference grammar, it uses that one:

```python
from SRToolkit.approaches import ProGED

results = task.evaluate_approach(
    ProGED(), num_experiments=2, initial_seed=0, verbose=False, checkpoint_dir="runs", keep_checkpoint=True
)
for result in results:
    print(f"{result.best_expr}  (error {result.min_error:.2g}, {result.evaluation_calls} evaluations)")
```

```text
C*exp(X_0*C+C)*X_0*sqrt(X_1/sqrt(C))/X_1  (error 0.15, 500 evaluations)
sqrt(X_0/C/C)/sqrt(X_1)/C  (error 2.8e-16, 358 evaluations)
```

The second run found the law and stopped after 358 evaluations: its three constants together stand
for $2\pi$. The first used up its budget, but came closer than the baseline. Because the runs had a
checkpoint, it can be continued with a larger budget instead of started again:

```python
extended = task.extend_run(ProGED(), results[0].checkpoint["path"], budget=2000)
result = extended[0]
print(f"{result.best_expr}  (error {result.min_error:.2g}, {result.evaluation_calls} evaluations, success: {result.success})")
```

```text
X_0*X_1/X_1*sqrt(C/C/X_1/X_0*X_0/X_0)  (error 2.9e-16, 713 evaluations, success: True)
```

It found the law after 713 evaluations and stopped: `success` means the error fell below the
task's threshold.

A larger budget is a different condition, though: to compare approaches, keep the task's
`budget`. More: [Benchmarking SR Approaches](benchmarking.md),
[Grammar-Guided Generation](grammars.md).

## 4. Compare the approaches

Two runs each say little. An [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid]
runs every combination of datasets, approaches and seeds as a separate job, saved to its own file,
so a comparison can be stopped and resumed, or spread over a cluster:

```python
from SRToolkit.experiments import ExperimentGrid

baseline, proged = RandomSearch(), ProGED()
grid = ExperimentGrid(datasets=[task], approaches=[baseline, proged], num_experiments=5, results_dir="runs/pendulum")
for job in grid.jobs(state="remaining"):
    job.run()
grid.progress()

print()

for approach in [baseline, proged]:
    results = grid.load_results("pendulum", approach.name)
    print(approach.name, sum(result.success for result in results), "of", len(results), "found the law")
```

```text
10 jobs: 1 dataset × 2 approaches × 5 seeds
done 10 (100%)

Dataset   RandomSearch  ProGED
------------------------------
pendulum           5/5     5/5

RandomSearch 0 of 5 found the law
ProGED 4 of 5 found the law
```

Both approaches had the same data, symbols, budget and constant fitting, so the difference comes
from the approaches themselves, here mostly from ProGED using the hint. More: [Running Experiments](experiments.md).

## 5. Check the models

A small error on the data a model was fitted to is not the whole story. Every run was already
scored on the 200 held-out points (its RMSE is under `test_rmse`). Augmenters add more information
to finished results; here a simpler form of each best expression and its $R^2$ on the held-out
points:

```python
from SRToolkit.evaluation.result_augmentation import ExpressionSimplifier

results = grid.load_results("pendulum", proged.name)
results.augment([ExpressionSimplifier(), task.holdout_metric(metric="r2")])
for result in results:
    simplified = result.augmentations["ExpressionSimplifier"]["simplified_best_expr"]
    print(f"{simplified}  (held-out R² {result.augmentations['test_r2']['best_value']:.4f})")
```

```text
C*exp(X_0*C+C)*X_0*sqrt(X_1/sqrt(C))/X_1  (held-out R² 0.9848)
sqrt(X_0/C/C/X_1)/C  (held-out R² 1.0000)
C*sqrt(X_1/(X_1*C)^2/X_0)*X_0  (held-out R² 1.0000)
C/X_1/C*sqrt(X_0/C*X_1*C)  (held-out R² 1.0000)
sqrt((sqrt(X_0/(sqrt(sqrt(sqrt(C^2*X_1)*C*X_1/exp(X_0^2*(sqrt(X_0)/C))*X_0)*C)*X_1))+C*X_0/X_1)*(C/C))  (held-out R² 1.0000)
```

The four runs that found the law predict the held-out points perfectly. The first one explains 98.5 %
of their variance, although it looks nothing like the law: a good fit is not the same as the right
equation. The last one is the law plus a long term that its fitted constants make vanish, so look at
the expression too, not only at `success`. Simplifying keeps every fitted constant, so `C/X_1/C*sqrt(X_0/C*X_1*C)`
still has four fitted parameters that stand for one number, the $2\pi$ of the law. More:
[Analysing Results](analysing-results.md),
[Expression Manipulation](expression-manipulation.md#rewriting-constants).

## 6. Share the study

[share.save][SRToolkit.share.save] writes the grid into one archive: the task, its data, the
approaches and, with `results=True`, the finished runs. Your baseline is code, so it travels as a
bundle, packed from `baseline.py`:

```python
from SRToolkit import share
from SRToolkit.bundle import pack

pack(files=["baseline.py"], out_path="baseline.srtk", name="pendulum-baseline", version="0.1.0")
share.save(grid, "pendulum.zip", bundles=["baseline.srtk"], results=True)
```

A colleague loads it with `share.load("pendulum.zip", install_bundles=True)`, checks the
results, and can rerun any job or add an approach of their own under the same conditions. More:
[Sharing Tasks, Grids and Code](sharing.md).

## Where to go next

- Run the built-in benchmarks: [Benchmarking SR Approaches](benchmarking.md).
- A step-by-step approach that can be checkpointed and extended:
  [Implementing a Custom Approach](custom-approach.md).
- The ideas behind the classes: [Concepts](../concepts/index.md).
