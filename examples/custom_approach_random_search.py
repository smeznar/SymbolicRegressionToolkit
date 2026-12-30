"""A custom approach written as a search loop: random search over a grammar, and a variant that adapts once.

The runnable version of the first half of the "Implementing a Custom Approach" guide
(docs/guides/custom-approach.md); custom_approach_step_interface.py is the second half. Writes the adapted grammar
and the grid results to examples/out/.
"""

import json
from pathlib import Path

import numpy as np

from SRToolkit.approaches import Approach, ProGED
from SRToolkit.dataset import Nguyen
from SRToolkit.experiments import ExperimentGrid
from SRToolkit.utils.grammar import Grammar

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)


# ----------------------------------------------------- A search loop --------------------------------------------
# search submits expressions to the evaluator until it says to stop (budget used up, or success). The evaluator
# fits the constants, scores the expression and keeps the results.
class RandomSearch(Approach):
    def __init__(self, name: str = "RandomSearch"):
        super().__init__(name)

    def search(self, evaluator, seed=None):
        np.random.seed(seed)  # the grammar samples with NumPy's global generator
        grammar = evaluator.background_knowledge.sampling_grammar()  # the task's grammar, or a generic one
        while not evaluator.should_stop:
            expr = grammar.generate_one()
            if expr is None:  # the grammar gave up on this sample
                evaluator.count_skip("not_expression")
            elif evaluator.get_model(expr) is not None:  # tried before: skip it, but count it
                evaluator.count_skip("evaluated")
            else:
                evaluator.evaluate_expr(expr)


dataset = Nguyen().create_dataset("NG-8").replace(budget=2000)  # y = sqrt(x)
results = dataset.evaluate_approach(RandomSearch(), num_experiments=3, initial_seed=0, verbose=False)
for result in results:
    print(result.best_expr, result.evaluation_calls, result.skips)


# ----------------------------------------------- Adapting before the search -------------------------------------
# An approach can learn from the task once, before its runs, and save what it learned to a file.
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


# The first call adapts and writes the file; later calls load it.
dataset = dataset.replace(budget=500)
results = dataset.evaluate_approach(
    GrammarSearch(), num_experiments=2, adaptation_path=str(OUT / "ng8_grammar.json"), verbose=False
)
print("\nGrammarSearch:", [result.best_expr for result in results])

# ------------------------------------------------- Comparing in a grid ------------------------------------------
# A grid runs the approaches under the same conditions: same data, budget, fitting and seeds. It rebuilds each
# approach from its to_dict, so constructor arguments must be stored on attributes of the same name. RandomSearch is
# defined in this script (__main__.RandomSearch), which works in this process; for jobs started from the command line
# or on a cluster, define it in a module.
grid = ExperimentGrid(
    datasets=dataset, approaches=[RandomSearch(), ProGED()], num_experiments=3, results_dir=str(OUT / "random_search")
)
for job in grid.jobs(state="remaining"):  # finished jobs are not run again
    job.run()
grid.progress()
