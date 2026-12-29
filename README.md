# SRToolkit: Symbolic Regression / Equation Discovery Benchmark Toolkit

![SRToolkit logo](https://raw.githubusercontent.com/smeznar/SymbolicRegressionToolkit/refs/heads/master/docs/assets/imgs/logo.png)

[![CI](https://github.com/smeznar/SymbolicRegressionToolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/smeznar/SymbolicRegressionToolkit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/symbolic-regression-toolkit)](https://pypi.org/project/symbolic-regression-toolkit/)
[![Python](https://img.shields.io/pypi/pyversions/symbolic-regression-toolkit)](https://pypi.org/project/symbolic-regression-toolkit/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://smeznar.github.io/SymbolicRegressionToolkit/)

**Documentation:** [https://smeznar.github.io/SymbolicRegressionToolkit](https://smeznar.github.io/SymbolicRegressionToolkit/)

<!-- --8<-- [start:body] -->
## What is SRToolkit?

SRToolkit is shared infrastructure for **symbolic regression** (SR) and **equation discovery**
research: benchmarks, a common way to evaluate approaches, tools for working with expressions, and
reproducible experiments. Write an approach once and compare it with others on the same tasks,
budgets and scoring, or use the expression tools on their own.

## Features

- **Benchmarks:** Nguyen, Feynman and SRSD-Feynman built in, or your own tasks from data or from a
  formula, grouped into versioned benchmarks.
- **Evaluation:** every approach gets the same budget, constant fitting and scoring (RMSE or
  BED), with callbacks, checkpoints, and runs that can be resumed or extended.
- **Background knowledge:** variables with physical units, required and advisory constraints,
  priors on constants, and a text description of the task for LLM-based approaches.
- **Approaches:** a small interface, as one `search` method or step by step; ProGED,
  genetic programming and EDHiE are included, and the
  [Approaches page](https://smeznar.github.io/SymbolicRegressionToolkit/latest/approaches/) lists
  them with their status.
- **Experiments:** grids of datasets × approaches × seeds, run locally or on a cluster from the
  command line, resumed after crashes.
- **Results:** top models, Pareto fronts, anytime curves, held-out scores and other post-hoc
  analysis.
- **Expressions:** parse, compile to fast NumPy functions, simplify with e-graphs, differentiate,
  render as LaTeX, fit constants, compare (edit distance, BED), and generate from grammars.
- **Sharing:** one archive with a task or a whole study, its data and your custom code.

## Installation

```bash
pip install symbolic-regression-toolkit
```

EDHiE needs PyTorch and pymoo: `pip install 'symbolic-regression-toolkit[approaches]'`. The
development version: `pip install git+https://github.com/smeznar/SymbolicRegressionToolkit`.
SRToolkit needs Python 3.12 or newer.

## Example

Run ProGED three times on the first Nguyen task:

```python
from SRToolkit.approaches import ProGED
from SRToolkit.dataset import Nguyen
from SRToolkit.utils import simplify

# y = x + x^2 + x^3; each run ends after 5000 evaluations at the latest
dataset = Nguyen().create_dataset("NG-1").replace(budget=5000)

results = dataset.evaluate_approach(ProGED(), num_experiments=3, initial_seed=0)

for result in results:
    best = simplify(result.best_expression)
    print(f"{best}  error={result.min_error:.1e}  success={result.success}")
```

```text
X_0+X_0^2+X_0^3  error=3.4e-13  success=True
X_0+(X_0^2+X_0^3)  error=3.2e-13  success=True
X_0^2+X_0+X_0^3  error=3.4e-13  success=True
```

The [Quickstart](https://smeznar.github.io/SymbolicRegressionToolkit/latest/guides/quickstart/) explains each line, and the
[Tutorial](https://smeznar.github.io/SymbolicRegressionToolkit/latest/guides/tutorial/) follows a whole study from your own task to shared results.

## Built in

| | Name | Reference |
|---|---|---|
| Benchmark | Nguyen (10 tasks) | Uy et al., *Genetic Programming and Evolvable Machines*, 2011 |
| Benchmark | Feynman (100 tasks) | Udrescu and Tegmark, *Science Advances*, 2020 |
| Benchmark | SRSD-Feynman (120 tasks) | Matsubara et al., *Journal of Data-centric Machine Learning Research*, 2024 |
| Approach | ProGED: probabilistic grammars | Brence et al., *Knowledge-Based Systems*, 2021 |
| Approach | GeneticProgramming: evolved expression trees | Koza, *Genetic Programming*, MIT Press, 1992 |
| Approach | EDHiE: search in a learned latent space | Mežnar et al., *Machine Learning*, 2023 |

Other approaches are shared as bundles, so far DSR (Petersen et al., *ICLR*, 2021): see the
[Approaches page](https://smeznar.github.io/SymbolicRegressionToolkit/latest/approaches/).
BibTeX entries are on the [Citations page](https://smeznar.github.io/SymbolicRegressionToolkit/latest/citations/).

## Documentation

[smeznar.github.io/SymbolicRegressionToolkit](https://smeznar.github.io/SymbolicRegressionToolkit/)

- [Guides](https://smeznar.github.io/SymbolicRegressionToolkit/latest/guides/), grouped by what you want to do: compare approaches, bring your own task,
  write an approach, work with expressions, share your work.
- [Concepts](https://smeznar.github.io/SymbolicRegressionToolkit/latest/concepts/): the ideas behind the classes.
- [API reference](https://smeznar.github.io/SymbolicRegressionToolkit/latest/references/), starting from an overview of which function to use for what.

## What's next

**Version 2.1** is in development. The development version (the latest commit on GitHub) already
has the ticked items:

```bash
pip install git+https://github.com/smeznar/SymbolicRegressionToolkit
```

- [x] After each run, the best expressions are refitted more thoroughly, re-ranked and scored on the test
  split automatically.
- [x] Resample the test data with different samplers, e.g. wider ranges to test extrapolation.
- [x] Noisy targets: noisy copies of a dataset, and noise levels as an axis of experiment grids.
- [x] Better constant fitting and custom optimisers: the default finds good constants more often.
- [x] Symbolic derivatives of expressions (also works with custom symbols).
- [x] Whole run history, and flexible budgets: limit runs by evaluations, scored expressions, steps or time.
- [x] A simpler interface for approaches that propose all their candidates at once (SinglePassApproach).
- [x] Constraints that guide approaches while they write an expression, custom constraints included.
- [x] More built-in approaches (genetic programming and DSR added, might add additional ones).
- [x] Visualisations of results and of comparisons between approaches (set up the base design, API, base functionality, ..., and added the success_curve).

**Version 2.2 and later**

- Differential equations (ODEs, and later PDEs), likely in version 2.2.

## Citing SRToolkit

If you use SRToolkit in your research, please cite:

```bibtex
@inproceedings{Meznar2026SRToolkit,
  title     = {{SRToolkit: Shared Infrastructure for Symbolic Regression Research}},
  author    = {Me{\v{z}}nar, Sebastian and Todorovski, Ljup{\v{c}}o and D{\v{z}}eroski, Sa{\v{s}}o},
  booktitle = {IEEE WCCI 2026 Workshop on Symbolic Regression (SymReg 2026)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=du21XftP2Q}
}
```

## Publications using SRToolkit

* T. Drnovšek. *Equation discovery with Monte Carlo tree search* (in Slovenian). Master's thesis, University of Ljubljana, 2026. [[link]](http://hdl.handle.net/20.500.12556/RUL-187297) Implements the Grams approach (grammar-based Monte Carlo tree search) on SRToolkit.
* G. Morales and A. Ekárt. *Exhaustive Canonical Skeletons Generation: A Formal Dataset for Decomposable Symbolic Regression*. IEEE Computational Intelligence Letters, 2026. [[link]](https://doi.org/10.1109/LCI.2026.3753204) Uses SRToolkit as the infrastructure for evaluating 13 SR methods on the ExCaUS-Bench benchmark.

See the [Citations page](https://smeznar.github.io/SymbolicRegressionToolkit/latest/citations/#cite-using-srtoolkit) for BibTeX entries. Using SRToolkit in your work? Open an issue or a PR to have it listed.

## Contributing

Contributions are welcome: benchmarks and datasets, approaches, bug fixes and documentation. Open
an issue or a pull request; the [contribution guide](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/CONTRIBUTING.md)
explains the workflow. SRToolkit is released under the GPL-3.0 licence.

## Acknowledgements

The e-graph expression simplifier was created by [Martin Perčinić](https://github.com/mpercinic) and adapted for SRToolkit by Sebastian Mežnar.
<!-- --8<-- [end:body] -->
