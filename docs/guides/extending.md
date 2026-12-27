---
title: Extending SRToolkit
---

# Extending SRToolkit

Most parts of a run can be replaced by a class of your own: the ranking that scores expressions,
the estimator that fits their constants, callbacks that watch a run, augmenters that post-process
results, and constraints on expressions.
Each recipe below is a complete, working class.

Put these classes in a module (here `my_extensions.py`), not in the script that uses them.
SRToolkit saves each one by its import path (`my_extensions.PenalisedRMSE`) with the results and
configs, and imports it again when it is needed, e.g. in a grid job started from the command
line. No registration is needed. To give the module to others, pack it as a bundle (see
[Sharing](sharing.md)).

## A ranking function

A ranking turns an expression into one number, lower is better. This one adds a penalty per
token to the RMSE, a simple way to prefer shorter expressions. Its option, the penalty, lives in a
[settings section][SRToolkit.utils.settings.SettingsSection], because a ranking is rebuilt from
its class alone and its constructor takes no arguments:

```python
# my_extensions.py
from dataclasses import dataclass

from SRToolkit.evaluation import estimator_class
from SRToolkit.evaluation.ranking import RankingFunction, RankingResult
from SRToolkit.utils.settings import SettingsSection


@dataclass(frozen=True, eq=False)
class PenalisedRMSESettings(SettingsSection):
    name = "penalised_rmse"
    alpha: float = 0.01  # penalty per token


class PenalisedRMSE(RankingFunction):
    name = "penalised_rmse"
    needs_targets = True
    needs_ground_truth = False

    def setup(self, X, y, ground_truth, background_knowledge, seed, settings):
        self.alpha = settings.get(PenalisedRMSESettings).alpha
        # The estimator the settings choose (LevenbergMarquardt by default), bound to the data.
        self.estimator = estimator_class(settings.estimation.estimator_class)(
            X, y, background_knowledge.symbol_library, seed=seed, settings=settings,
            default_constant=background_knowledge.default_constant,
        )

    def score(self, expr):
        error, parameters = self.estimator.estimate_parameters(expr)
        return RankingResult(error + self.alpha * len(expr.tokens), parameters=parameters)
```

`setup` runs once per evaluator, with the data and the task; `score` runs once per new
expression. A dataset uses it by its import path, with its settings:

```python
from SRToolkit.approaches import ProGED
from SRToolkit.dataset import Dataset
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.utils.settings import Settings

from my_extensions import PenalisedRMSESettings

task = Dataset.from_samplers(
    ["X_0", "^2", "+", "X_0"], [UniformSampling(-3, 3)], n_samples=200, seed=0, budget=1000,
    ranking_function="my_extensions.PenalisedRMSE",
    settings=Settings(penalised_rmse=PenalisedRMSESettings(alpha=0.05)),
)
results = task.evaluate_approach(ProGED(), num_experiments=1, initial_seed=0, verbose=False)
for model in results[0].top_models(2):
    print("".join(model.expr), round(model.best_error, 3))
```

```text
X_0+X_0*X_0 0.25
X_0*X_0+X_0 0.25
```

The exact fit scores 0.05 × 5 tokens. A ranking that rejects an expression returns
`RankingResult(..., status="rejected")`; one that cannot score it returns a non-finite score. How
rankings are seeded and configured is in [Ranking and settings](../concepts/ranking-and-settings.md).

## A parameter estimator

An estimator fits an expression's constants. Subclass
[ParameterEstimator][SRToolkit.evaluation.parameter_estimator.ParameterEstimator] and implement
`fit_one`: it gets the fitting problem (the expression, the data, the bounds and the RMSE as
`problem.objective`), a starting point and a random generator, and returns the constants it found
with the loss it minimised, by which the best start is chosen.
The base class does the rest (specs, fixed values, seeding, starting points, several starts) and
scores what you return, so every estimator reports the same RMSE. This one tries random points
around the starting point, within the bounds:

```python
# my_extensions.py
import numpy as np

from SRToolkit.evaluation import ParameterEstimator, StartResult


class RandomSearch(ParameterEstimator):
    def fit_one(self, problem, x0, rng):
        # 500 random steps from the starting point, clipped to the bounds.
        steps = rng.normal(0, 3, (500, problem.n_free))
        points = [x0, *np.clip(x0 + steps, problem.lower, problem.upper)]
        best = min(points, key=problem.objective)
        return StartResult(best, problem.objective(best), {"evaluations": len(points)})
```

Choose it by its import path in the `estimation` settings; rankings and held-out scoring then fit
with it:

```python
import numpy as np

from SRToolkit.evaluation import Evaluator
from SRToolkit.utils.settings import Settings

X = np.random.default_rng(0).uniform(-3, 3, size=(200, 1))
y = 2.0 * X[:, 0] ** 2 + X[:, 0]
settings = Settings(estimation={"estimator_class": "my_extensions.RandomSearch", "num_starts": 3})
evaluator = Evaluator(X, y, seed=0, settings=settings)
model = evaluator.evaluate_expr(["C", "*", "X_0", "^2", "+", "X_0"])
print(round(model.error, 4), model.parameters, model.ranking_data)
```

```text
0.0463 [1.98946097] {'evaluations': 1503, 'best_start': 1}
```

Draw random numbers only from `rng`, so fits stay reproducible, and keep no state between
fits; read options from your own settings section in `prepare`. To minimise a loss of your own
(e.g. the RMSE plus a sparsity penalty), return that loss instead of `problem.objective(best)`: the
best start is then chosen by it, and the RMSE of its constants is still what is reported.
Prefer `problem.objective`, `problem.residuals` and the bounds over `problem.X` and `problem.y`,
so the estimator also works on other kinds of problems later. To fit with gradients, use
`problem.jacobian(c)`, the derivatives of the residuals with one row per constant; it is `None` for
some expressions, e.g. with a custom symbol without a derivative rule. To fit on a GPU, compile
`problem.expr` yourself, or override `fit` to handle all starts at once. The built-in
estimators are `"levenberg_marquardt"` (the default), `"thorough"`, `"minimize"` and `"least_squares"`; see the
[module][SRToolkit.evaluation.parameter_estimator] for the details.

## A callback

This callback stops a run that has not improved for `patience` evaluations:

```python
# my_extensions.py
from SRToolkit.evaluation.callbacks import Callback


class StopOnStagnation(Callback):
    def __init__(self, patience: int = 500):
        self.patience = patience
        self.last_improvement = 0

    def on_best_expression(self, event):
        self.last_improvement = event.evaluation_number

    def on_expr_evaluated(self, event):
        if event.evaluation_number - self.last_improvement >= self.patience:
            return f"no improvement in {self.patience} evaluations"

    def to_dict(self):
        return {**super().to_dict(), "patience": self.patience}

    @classmethod
    def from_dict(cls, d):
        return cls(patience=d["patience"])

    def get_state(self):
        return {"last_improvement": self.last_improvement}

    def set_state(self, state):
        self.last_improvement = state["last_improvement"]
```

Returning a string stops the run, and the string is saved as its `stop_reason`. `to_dict` and
`from_dict` save the configuration (with the results, and in a grid); `get_state` and
`set_state` carry what the callback has seen through a checkpoint, so a resumed run continues
counting:

```python
from SRToolkit.dataset import Nguyen

from my_extensions import StopOnStagnation

dataset = Nguyen().create_dataset("NG-6").replace(budget=3000)
results = dataset.evaluate_approach(
    ProGED(), num_experiments=1, initial_seed=0, verbose=False, callbacks=[StopOnStagnation(patience=300)]
)
print(results[0].evaluation_calls, results[0].stop_reason)
```

```text
423 no improvement in 300 evaluations
```

The events and what they carry are in [Callbacks](../concepts/callbacks.md).

## A result augmenter

An augmenter adds data to finished results. This one records the length of the best expression
and of each top model:

```python
# my_extensions.py
from SRToolkit.evaluation.results import ResultAugmenter


class ExpressionLength(ResultAugmenter):
    def __init__(self, name: str = "ExpressionLength"):
        super().__init__(name)

    def write_results(self, results):
        models = results.top_models()
        if models:
            results.add_augmentation(self.name, {"best_length": len(models[0].expr)}, self._type)
        for model in models:
            model.add_augmentation(self.name, {"length": len(model.expr)}, self._type)
```

```python
from my_extensions import ExpressionLength

results.augment(ExpressionLength())
print(results[0].augmentations["ExpressionLength"]["best_length"])
```

```text
4
```

The data is saved with the results and shown by `print_results`; override `format_eval_result`
and `format_model_result` to change how. Add a `sort_key` that returns `data["length"]` to sort models
with `top_models(by="ExpressionLength")`. See [Results](../concepts/results.md).

## An expression constraint

A constraint checks an expression before it is scored (`pre_check`, from its tokens) or after
(`post_check`, from the fitted model). This one requires the fitted model to increase along given
points, a typical prior from physics:

```python
# my_extensions.py
import numpy as np

from SRToolkit.utils import compile_expr
from SRToolkit.utils.expression_constraints import ExpressionConstraint
from SRToolkit.utils.serialization import from_json_safe, to_json_safe
from SRToolkit.utils.types import CheckResult


class Increasing(ExpressionConstraint):
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)  # inputs, in the order to check

    def post_check(self, model):
        f = compile_expr(model.expr, self.symbol_library)
        output = f(self.points, model.parameters)
        drops = int(np.sum(np.diff(output) < 0))
        if drops:
            return CheckResult(passed=False, message=f"decreases at {drops} of the points", amount=drops)
        return CheckResult()

    def describe(self):
        return "increases along the given points"

    def to_dict(self):
        return {**super().to_dict(), "points": to_json_safe(self.points)}

    @classmethod
    def from_dict(cls, d):
        return cls(from_json_safe(d["points"]))
```

`self.symbol_library` is set by the evaluator (`setup`). Used as a hint, it records which models
break it:

```python
import numpy as np

from my_extensions import Increasing

task = Dataset.from_samplers(
    ["X_0", "^2", "+", "X_0"], [UniformSampling(-3, 3)], n_samples=200, seed=0,
    advisory_constraints=[Increasing(np.linspace(0, 3, 20).reshape(-1, 1))],
)
evaluator = task.create_evaluator()
print(evaluator.evaluate_expr(["C", "-", "X_0"]).advisory_violations[0].message)
print(evaluator.evaluate_expr(["X_0", "^2"]).advisory_violations)
```

```text
decreases at 19 of the points
[]
```

As a required constraint (`required_constraints=`), it rejects them instead. The roles, checks and
`summary` records are in [Expression constraints](../concepts/expression-constraints.md).

## Other extension points

- **Grammar constraints**, which restrict what a grammar generates while it generates:
  [Grammar-Guided Generation](grammars.md#custom-constraints).
- **Samplers** (an input distribution) and **data sources** (where a dataset's data comes from):
  [Samplers, data sources and the cache](../concepts/data.md).
- **Approaches**: [Implementing a Custom Approach](custom-approach.md).
