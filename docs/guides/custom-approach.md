---
title: Implementing a Custom Approach
---

# Implementing a Custom Approach

An approach is a subclass of [Approach][SRToolkit.approaches.approach.Approach]. It proposes
expressions; the framework scores them, keeps the results, enforces the budget and saves
checkpoints. There are three ways to write the search. Two of them search step by step:

| | `search` | step interface: `start`, `ask`, `tell` |
|---|---|---|
| You write | the whole loop | one step: propose expressions, learn from their errors |
| Good for | wrapping a library that runs its own loop; simple searches | searches with a state you can name (a population, a best-so-far) |
| A stopped run | starts again from the beginning | continues from its last snapshot, also with a larger budget ([extend_run][SRToolkit.dataset.dataset.Dataset.extend_run]) |

The third is for methods that compute their answer from the data at once, such as sparse regression
or a pretrained transformer: they implement only `propose` (see
[A single-pass approach](#a-single-pass-approach)).

The details are in [Approaches](../concepts/approaches.md); this guide builds one of each.

## A search loop

`search` gets the run's [Evaluator][SRToolkit.evaluation.evaluator.Evaluator] and a seed. It
calls `evaluate_expr` for each expression until `evaluator.should_stop` is `True`, which happens
when the budget is used up or an expression reaches the success threshold. This one samples
expressions from a grammar:

```python
import numpy as np

from SRToolkit.approaches import Approach


class RandomSearch(Approach):
    def __init__(self, name: str = "RandomSearch"):
        super().__init__(name)

    def search(self, evaluator, seed=None):
        np.random.seed(seed)  # the grammar samples with NumPy's global generator
        grammar = evaluator.background_knowledge.sampling_grammar()
        while not evaluator.should_stop:
            expr = grammar.generate_one()
            if expr is None:  # the grammar gave up on this sample
                evaluator.count_skip("not_expression")
            elif evaluator.get_model(expr) is not None:
                evaluator.count_skip("evaluated")
            else:
                evaluator.evaluate_expr(expr)
```

```python
from SRToolkit.dataset import Nguyen

dataset = Nguyen().create_dataset("NG-8").replace(budget=2000)  # y = sqrt(x)
results = dataset.evaluate_approach(RandomSearch(), num_experiments=3, initial_seed=0, verbose=False)
for result in results:
    print(result.best_expr, result.evaluation_calls, result.skips)
```

```text
X_0/sqrt(X_0)/X_0*X_0 110 {'evaluated': 65}
sqrt(X_0) 256 {'evaluated': 184}
sqrt(X_0) 140 {'evaluated': 89}
```

What the evaluator offers a search:

- `evaluate_expr(expr)` fits the constants, scores the expression and returns its
  [ModelResult][SRToolkit.utils.types.ModelResult]. Every call counts toward the budget, also for
  an expression evaluated before.
- `get_model(expr)` returns the result of an expression evaluated before, or `None`, without
  using budget. `check_constraints(expr)` tells, also for free, whether the expression would be
  rejected.
- `count_skip(reason, expr)` records an expression the approach threw away without evaluating it, as
  above, and returns its earlier result, if it has one. Only a budget's `generated` limit counts skips,
  but after 10 000 in a row the run stops (the
  `evaluator.max_consecutive_skips` setting), so a search that has nothing new to propose cannot
  loop forever.
- `stop(reason)` ends the search early, e.g. when the search space is exhausted; the reason is
  saved as the result's `stop_reason`.

Evaluate expressions only through `evaluate_expr`, so that the budget and the run's history cover all
of them. The approach must not read the answer, `evaluator.ground_truth`. Reading the targets
`evaluator.y` is allowed but discouraged, because the budget does not limit what the approach computes
from them. It is recorded: the result then has `targets_accessed=True` and `print_results` says so.
Report such runs separately.

## A step approach

With the step interface, the framework runs the loop and the approach writes three methods:

- `start(evaluator, seed)` returns a new search state: everything the run will learn, including
  its random generator;
- `ask(evaluator, state)` proposes the next expressions;
- `tell(evaluator, state, candidates, results)` updates the state from their results.

Because the state passes through the framework between two steps, it can be saved: a stopped run
continues from its last snapshot and finds the same expressions as a run that never stopped. This
approach grows an expression from the task's symbols. It starts from a random term (an operand, or
a function of one) and, at each step, tries appending an operator and another term. It keeps the
best extension if it at least halves the error, and starts again from a new term after `patience`
steps without such progress:

```python
from dataclasses import dataclass

from SRToolkit.approaches import Candidate
from SRToolkit.utils import FN_POSTFIX


@dataclass
class GrowState:
    rng: np.random.Generator
    expr: list[str] | None = None  # the expression being grown; None: start a new one
    error: float = np.inf
    steps_without_progress: int = 0


class Grow(Approach):
    def __init__(self, batch_size: int = 8, patience: int = 3, name: str = "Grow"):
        super().__init__(name)
        self.batch_size = batch_size
        self.patience = patience

    def start(self, evaluator, seed=None):
        return GrowState(rng=np.random.default_rng(seed))

    def ask(self, evaluator, state):
        library = evaluator.symbol_library
        operands = [[s] for s in library.get_symbols_of_type("var") + library.get_symbols_of_type("const")]
        terms = list(operands)
        for fn in library.get_symbols_of_type("fn"):
            postfix = library.symbols[fn].precedence == FN_POSTFIX  # e.g. ^2, written after its operand
            terms += [[*x, fn] if postfix else [fn, "(", *x, ")"] for x in operands]
        if state.expr is None:
            options = terms
        else:
            options = [state.expr + [op, *term] for op in library.get_symbols_of_type("op") for term in terms]
        chosen = state.rng.choice(len(options), size=min(self.batch_size, len(options)), replace=False)
        candidates = []
        for i in chosen:
            seen = evaluator.get_model(options[i]) is not None
            candidates.append(Candidate(options[i], skip="evaluated") if seen else options[i])
        return candidates

    def tell(self, evaluator, state, candidates, results):
        better = [result for result in results if result is not None and result.error < state.error / 2]
        if better:
            best = min(better, key=lambda result: result.error)
            state.expr, state.error, state.steps_without_progress = best.expr, best.error, 0
        else:
            state.steps_without_progress += 1
            if state.steps_without_progress == self.patience:  # stuck: start again
                state.expr, state.error, state.steps_without_progress = None, np.inf, 0
```

`ask` marks expressions it tried before as skips with
[Candidate][SRToolkit.approaches.approach.Candidate]: they are not evaluated again, and `tell`
gets their earlier result. It runs like any approach; here on a task made from a formula,
$y = 0.5\, x_0 x_1^2$, with a few symbols:

```python
from SRToolkit.dataset import Dataset
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.utils import SymbolLibrary

dataset = Dataset.from_samplers(
    ["0.5", "*", "X_0", "*", "X_1", "^2"],
    [UniformSampling(1, 5), UniformSampling(1, 5)],
    symbol_library=SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "sin", "C"], num_variables=2),
    n_samples=200, seed=0, budget=300,
)
results = dataset.evaluate_approach(Grow(), num_experiments=5, initial_seed=0, verbose=False)
for result in results:
    print(f"{result.best_expr}  ({result.evaluation_calls} evaluations, stopped by {result.stop_reason})")
```

```text
C*X_1^2*X_0  (151 evaluations, stopped by success_threshold)
C+X_1^2*sqrt(X_0)+X_0  (300 evaluations, stopped by budget:proposed)
C*X_1^2*X_0  (262 evaluations, stopped by success_threshold)
C+X_1^2*sqrt(X_0)-sin(X_0)  (300 evaluations, stopped by budget:proposed)
C*X_1^2*X_0  (258 evaluations, stopped by success_threshold)
```

Three runs find the formula, with `C` fitted to 0.5. The other two use up the budget on
expressions that fit roughly. A greedy search like this needs both rules: accepting any small
improvement makes it append term after term that each lower the error a little, and without
restarts it stays at the first dead end.

Keep everything the run learns in the state, not on the approach object, and draw random numbers
from a generator in the state: then a resumed run equals an uninterrupted one. `ask` must not call
`evaluate_expr`; it may use `get_model` and `check_constraints`.

## A single-pass approach

A [SinglePassApproach][SRToolkit.approaches.approach.SinglePassApproach] implements
`propose(X, y, seed)`, which returns a list of expressions; the framework scores them. This one fits
`y` as a sum of a few terms by least squares, dropping terms with small coefficients, in the style
of SINDy. The terms depend on the task's symbols, so it builds them in `adapt` (see
[below](#adapting-before-the-search)):

```python
import itertools

import numpy as np

from SRToolkit.approaches import Candidate, SinglePassApproach
from SRToolkit.utils import compile_expr


class SparseRegression(SinglePassApproach):
    """Fits y as a sum of a few terms: sequentially thresholded least squares, for several thresholds."""

    def __init__(self, thresholds=(0.5, 0.1, 0.02), name: str = "SparseRegression"):
        super().__init__(name)
        self.thresholds = thresholds

    @property
    def adaptation_scope(self):
        return "experiment"  # the terms depend on the task's symbols

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        library = background_knowledge.symbol_library
        variables = library.get_symbols_of_type("var")
        self._terms = [[v] for v in variables]
        self._terms += [[v, p] for v in variables for p in ("^2", "^3", "^4", "^5") if p in library.symbols]
        self._terms += [[f, "(", v, ")"] for v in variables for f in ("sin", "cos", "exp") if f in library.symbols]
        self._terms += [[a, "*", b] for a, b in itertools.combinations(variables, 2)]
        self._functions = [compile_expr(term, library) for term in self._terms]

    def propose(self, X, y, seed=None):
        columns = [np.broadcast_to(f(X, None), y.shape) for f in self._functions]
        A = np.column_stack([*columns, np.ones_like(y)])  # the last column is the intercept
        parts = [["C", "*", *term] for term in self._terms] + [["C"]]
        candidates = []
        for threshold in self.thresholds:
            active = np.arange(A.shape[1])
            while len(active):
                coefficients = np.linalg.lstsq(A[:, active], y)[0]
                keep = np.abs(coefficients) > threshold
                if keep.all():
                    tokens = [token for i in active for token in ["+", *parts[i]]][1:]
                    # Least squares is already the best fit, so score these values as they are.
                    candidates.append(Candidate(tokens, values=coefficients, fixed=True))
                    break
                active = active[keep]
        return candidates
```

`Candidate(..., values=..., fixed=True)` scores the expression with the coefficients least squares
found. Without `fixed=True`, the evaluator starts its own fit from them, within the bounds of the
task's constants.

```python
from SRToolkit.dataset import Dataset
from SRToolkit.utils import SymbolLibrary

dataset = Dataset.from_samplers(
    ["1.5", "*", "X_0", "-", "0.7", "*", "X_0", "*", "X_1", "+", "12", "*", "sin", "(", "X_1", ")"],
    [(-3, 3), (-3, 3)],
    symbol_library=SymbolLibrary.default_symbols(2),
    n_samples=500,
    seed=0,
    max_constants=20,
)
result = dataset.evaluate_approach(SparseRegression(), num_experiments=1)[0]
print(result.best_expr, result.success, result.single_pass)
```

```
C_0*X_0+C_1*sin(X_1)+C_2*X_0*X_1 True True
```

An expression may have at most 8 constants by default, fixed ones included, so raise the dataset's `max_constants`
for approaches that return long sums. The task's symbols must also include `C`, which those of the
Nguyen benchmark do not. The results are marked with `single_pass=True` (and
`targets_accessed=True`). The budget does not cover what `propose` computes, so do not compare these
runs with those of other approaches by the number of evaluations. Compare their final error, success
and wall time, and state that they are single-pass.

## Using what the task tells

Besides the data, an approach gets the task's
[background knowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge] in
`evaluator.background_knowledge`:

- `symbol_library`: the symbols expressions may use (also `evaluator.symbol_library`);
- `samplers`: the input distribution of each variable;
- `variables`, `target`, `named_constants` and `description`: names, descriptions and physical
  units;
- `constraints`: advisory hints about the answer's form, which an approach may use or ignore;
- `reference_grammar` and `sampling_grammar()`: a grammar to sample from, if the task has one,
  else a generic one for the symbol library.

`evaluator.describe()` gives all of it as text, without the answer, e.g. for a prompt to a
language model. [Background knowledge](../concepts/background-knowledge.md) explains each part.

## Adapting before the search

Some approaches prepare for a task before searching, e.g. train a model on the symbol library.
Put that in `adapt`, which gets the inputs `X` (not the targets), the background knowledge and the
required constraints, and say when it runs with `adaptation_scope`:

| `adaptation_scope` | `adapt` runs |
|---|---|
| `"never"` (default) | never |
| `"experiment"` | before every experiment |
| `"once"` | once per `evaluate_approach` call or grid job; the result can be saved and reused |

If adapting is random, seed it with `seed`: the run's seed, or the first one if several seeds share
the adapted state.

For `"once"`, `save_adapted_state` and `load_adapted_state` write and read the adapted state, so
it is reused instead of adapted again:

```python
import json

from SRToolkit.utils.grammar import Grammar


class GrammarSearch(Approach):
    def __init__(self, name: str = "GrammarSearch"):
        super().__init__(name)

    @property
    def adaptation_scope(self):
        return "once"

    def adapt(self, X, background_knowledge, required_constraints, seed=None):
        self._grammar = background_knowledge.sampling_grammar()

    def save_adapted_state(self, path):
        with open(path, "w") as f:
            json.dump(self._grammar.to_dict(), f)

    def load_adapted_state(self, path):
        with open(path) as f:
            self._grammar = Grammar.from_dict(json.load(f))

    def search(self, evaluator, seed=None):
        np.random.seed(seed)
        while not evaluator.should_stop:
            expr = self._grammar.generate_one()
            if expr is not None:
                evaluator.evaluate_expr(expr)
```

```python
dataset = Nguyen().create_dataset("NG-8").replace(budget=500)
results = dataset.evaluate_approach(GrammarSearch(), num_experiments=2, adaptation_path="grammar.json")
```

The first call adapts and writes `grammar.json`; later calls load it. Write exactly to `path`
(`np.save` and `torch.save` can add an extension). In a grid, `adapted_states` names the files
(see [Running Experiments](experiments.md#approaches-that-adapt-once)).

## Hyperparameters and saving

A grid saves each approach as a small dictionary and rebuilds it from that in the process that
runs the job, possibly on another machine. The dictionary holds the class's import path and the
constructor arguments:

```python
config = Grow(batch_size=16, name="Grow-16").to_dict()
print(config)
print(Approach.from_dict(config).batch_size)
```

```text
{'name': 'Grow-16', 'approach_class': '__main__.Grow', 'batch_size': 16, 'patience': 3}
16
```

For this to work, an approach follows two rules:

1. **Store each constructor argument unchanged, on an attribute of the same name**
   (`self.batch_size = batch_size`): `to_dict` reads the attributes named like the parameters.
   Keep what is computed from them or learned on other attributes (`self._grammar`).
2. **Define the class in a module** (`grow.py`), not in the script that runs it or in a notebook.
   Here, `Grow` was defined in the script, so its path is `__main__.Grow`: that works within this
   process, but a job started from the command line or on a cluster cannot import it.

`name` is a constructor argument too, so one grid can run two variants of an approach, e.g.
`Grow()` and `Grow(batch_size=16, name="Grow-16")`. A hyperparameter that is an object, such as a
`Grammar`, is saved with its own `to_dict`; to rebuild it, override `from_dict`, as shown in
[Approaches](../concepts/approaches.md).

## Optional dependencies

If the approach needs a library that SRToolkit does not depend on, check for it in the constructor,
so a missing library fails before any experiment starts, with an install hint:

```python
from SRToolkit.approaches import check_dependencies


class MyNeuralSearch(Approach):
    def __init__(self, name: str = "MyNeuralSearch"):
        check_dependencies(["torch"])
        super().__init__(name)
```

## Next steps

- Run it next to the built-in approaches on whole benchmarks: [Running Experiments](experiments.md).
- Sample expressions from your own grammar: [Grammar-Guided Generation](grammars.md).
- Give the approach to others as a bundle: [Sharing](sharing.md).
- Have it listed with the others: [Approaches](../approaches.md#add-an-approach).
- Complete scripts: [`examples/custom_approach_random_search.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/custom_approach_random_search.py),
  [`examples/custom_approach_step_interface.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/custom_approach_step_interface.py)
  and [`examples/custom_approach_single_pass.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/custom_approach_single_pass.py).
