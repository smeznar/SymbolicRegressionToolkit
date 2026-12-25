---
title: Describing a Task
---

# Describing a Task

Besides the data, a task can tell approaches what the variables mean, their physical units, hints
about the form of the answer, and what the constants are likely to be. Together this is the task's
[background knowledge][SRToolkit.dataset.background_knowledge.BackgroundKnowledge]. Approaches may
use it (a grammar-based search can restrict its grammar, a language model can read it as text) or
ignore it. The answer itself is never part of it.

This guide describes the kinetic-energy task from [Creating a Custom Dataset](custom-dataset.md),
$E = \tfrac12 m v^2$.

## The task in one call

```python
from SRToolkit.dataset import Dataset, VariableInfo
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.utils import SymbolLibrary
from SRToolkit.utils import units as u
from SRToolkit.utils.expression_constraints import ConsistentUnits, NoNesting, RequiredVariables
from SRToolkit.utils.free_constants import Constant

library = SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "sin", "C"], num_variables=2)

dataset = Dataset.from_samplers(
    ["0.5", "*", "X_0", "*", "X_1", "^2"],
    [UniformSampling(0.1, 10), UniformSampling(0, 20)],
    symbol_library=library, n_samples=500, seed=0, dataset_name="kinetic_energy", budget=3000,
    # what the task is about
    description="Energy of a moving body, measured in a lab.",
    variables={
        "X_0": VariableInfo("m", "mass of the body", u.kg),
        "X_1": VariableInfo("v", "speed of the body", u.m / u.s),
    },
    target=VariableInfo("E", "kinetic energy", u.J),
    # rules every expression must follow
    required_constraints=[RequiredVariables(["X_0", "X_1"])],
    max_expr_length=15,
    # hints an approach may use
    advisory_constraints=[ConsistentUnits({"X_0": u.kg, "X_1": u.m / u.s}, u.J), NoNesting(["sin"])],
    # what free constants are likely to be
    default_constant=Constant(prior=UniformSampling(0, 1), bounds=(0, 10)),
)
print(dataset.describe())
```

```text
Task: Energy of a moving body, measured in a lab.
Target: E: kinetic energy [kg m^2 s^-2]
Variables:
  X_0: m: mass of the body [kg]
  X_1: v: speed of the body [m s^-1]
Symbols: +, -, *, /, sqrt, sin, ^2, C, X_0, X_1
Free constants without a spec: uniform on [0, 1], fitted in [0.0, 10.0].
Input distribution:
  X_0: uniform on [0.1, 10]
  X_1: uniform on [0, 20]
Enforced constraints (expressions that break them are rejected):
  - at most 8 free constants
  - at most 15 tokens
  - uses each of X_0, X_1
Hints (advisory, may be ignored):
  - dimensionally consistent, with unit kg m^2 s^-2
  - no sin inside another sin
```

`describe()` is the task as an approach sees it, without the answer, ready for a prompt; an
approach gets the same text from `evaluator.describe()`. `dataset.priors()` gives the constraints
as records instead of text. The parts are explained below.

## Variables, target and units

[VariableInfo][SRToolkit.dataset.background_knowledge.VariableInfo] gives a variable, the target
or a named constant (`named_constants=`) a name, a description and a physical
[unit][SRToolkit.utils.units.Unit]. Units are built from the SI units in `SRToolkit.utils.units`:

```python
velocity = u.m / u.s
print(u.J == u.kg * u.m**2 / u.s**2)
```

```text
True
```

A unit is a dimension, not a scale: state the scale (km, ms) in the description. Stating units
constrains nothing by itself; a unit check is a constraint, below. Units of your own (bits,
money) are covered in [Units](../concepts/units.md).

## Required and advisory constraints

A constraint checks a candidate expression. The same constraint can play two roles:

- **required** (`required_constraints`, plus `max_constants`, 8 by default, and
  `max_expr_length`): part of the objective. An expression that breaks one is rejected with an
  infinite error, whichever approach proposed it. Use them to compare approaches on the same search
  space.
- **advisory** (`advisory_constraints`): hints. The evaluator records which ones a model breaks,
  in its `advisory_violations`, but does not change its score.

In a run of ProGED on this task, the models that fit the data are dimensionally consistent, and
the worse ones break the unit hint:

```python
from SRToolkit.approaches import ProGED

results = dataset.evaluate_approach(ProGED(), num_experiments=1, initial_seed=0, verbose=False)
for model in results[0].top_models(9):
    hints = [violation.message for violation in model.advisory_violations]
    print("".join(model.expr), f"{model.error:.3g}", hints)
```

```text
X_1/C*X_0*X_1 1.49e-08 []
X_1*X_1/C*X_0 1.4e-07 []
X_1*X_0*X_1*(C)*C 3.05e-07 []
(X_1*X_0)/C*X_1 4.53e-07 []
X_1*X_0*C/X_1*X_1*X_1 2.51e-06 []
X_1/X_0*X_1*X_0*X_0*C+X_1 6.13 ['X_1/X_0*X_1*X_0*X_0*C+X_1: operands have units kg m^2 s^-2 and m s^-1']
X_1*X_1*X_0*X_0*C 129 ['result has unit kg^2 m^2 s^-2, target kg m^2 s^-2']
X_0*X_1*X_0*X_1*C 129 ['result has unit kg^2 m^2 s^-2, target kg m^2 s^-2']
(X_1*X_0*C-C) 130 ['X_1*X_0*C-C: operands have units kg m s^-1 and 1']
```

The best one, `X_1/C*X_0*X_1`, has `C` fitted to 2.

Approaches can check a candidate for free before evaluating it, with
`evaluator.check_constraints(expr)`, and skip the ones that would be rejected or break a hint.

The built-in constraints:

| Constraint | Requires |
|---|---|
| [MaxTreeSize][SRToolkit.utils.expression_constraints.MaxTreeSize], [MaxTreeDepth][SRToolkit.utils.expression_constraints.MaxTreeDepth] | a limit on the number of symbols (brackets not counted) or on the depth of the expression tree |
| [MaxConstants][SRToolkit.utils.expression_constraints.MaxConstants] | at most this many free constants |
| [MaxSymbolCount][SRToolkit.utils.expression_constraints.MaxSymbolCount] | a symbol, or a group of symbols, at most this often |
| [NoNesting][SRToolkit.utils.expression_constraints.NoNesting] | no symbol of a group inside another of the group (e.g. no `sin(sin(...))`) |
| [RequiredVariables][SRToolkit.utils.expression_constraints.RequiredVariables] | the given variables occur in the expression; with `max_size`, also a limit on the number of symbols |
| [ConsistentUnits][SRToolkit.utils.expression_constraints.ConsistentUnits] | dimensional consistency, with the target's unit |
| [OutputBounds][SRToolkit.utils.expression_constraints.OutputBounds] | the fitted model's output stays within bounds at given points |

`ConsistentUnits.from_background_knowledge(dataset.background_knowledge)` builds the unit check
from the units stated above. A constraint of your own is a subclass of
[ExpressionConstraint][SRToolkit.utils.expression_constraints.ExpressionConstraint]; see
[Expression constraints](../concepts/expression-constraints.md).

## What the constants are likely to be

Each free constant `C` is fitted within bounds, starting from a draw from a prior. By default the
prior is uniform on `constant_bounds` (−5 to 5), which are also the bounds. `default_constant`
sets both for all constants, as above: a [Constant][SRToolkit.utils.free_constants.Constant]
with a `prior` (a sampler) and fitting `bounds`. A constant in the ground truth can have a spec of
its own, given with an [Expression][SRToolkit.utils.expression.Expression]; see
[Free constants and fitting](../concepts/constants.md).

## A grammar for the task

`reference_grammar=` gives the task a grammar, e.g. one with weights from earlier work, which
grammar-based approaches sample from. See
[Grammar-Guided Generation](grammars.md#grammars-in-the-rest-of-srtoolkit).

## Next steps

- Use the background knowledge in an approach: [Implementing a Custom Approach](custom-approach.md#using-what-the-task-tells).
- Everything background knowledge holds, and what it leaves out: [Background knowledge](../concepts/background-knowledge.md).
