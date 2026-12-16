"""A custom approach written with the step interface, whose runs can be stopped, resumed and extended.

The runnable version of the second half of the "Implementing a Custom Approach" guide
(docs/guides/custom-approach.md); custom_approach_random_search.py is the first half. Writes checkpoints to
examples/out/.

Instead of the whole loop, a step approach implements three methods and the framework runs the loop:

- start: create the search state, everything the run learns;
- ask: propose a few expressions;
- tell: look at their errors and update the state.

Grow builds an expression one term at a time. It starts from a single term, and every step tries a few ways to
extend the current expression with an operator and a term. It keeps an extension that halves the error and starts
again after a few steps without one.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from SRToolkit.approaches import Approach, Candidate
from SRToolkit.dataset import Dataset
from SRToolkit.dataset.sampling import UniformSampling
from SRToolkit.utils import FN_POSTFIX, SymbolLibrary

OUT = Path(__file__).parent / "out"


# The state is kept apart from the approach, so the framework can save it between steps. The random generator
# belongs here too, so a resumed run draws the same numbers as one that was never stopped.
@dataclass
class GrowState:
    rng: np.random.Generator
    expr: list[str] | None = None  # the expression being grown; None: start a new one
    error: float = np.inf
    steps_without_progress: int = 0


class Grow(Approach):
    def __init__(self, batch_size: int = 8, patience: int = 3, name: str = "Grow"):
        super().__init__(name)
        self.batch_size = batch_size  # hyperparameters are stored on attributes of the same name (see to_dict below)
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
            # An expression tried before is a skip: it is not evaluated again, and tell gets its earlier result.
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


# ------------------------------------------------------- Running it ---------------------------------------------
# The kinetic energy of a body, y = 0.5 x_0 x_1^2, with a few symbols.
dataset = Dataset.from_samplers(
    ["0.5", "*", "X_0", "*", "X_1", "^2"],
    [UniformSampling(1, 5), UniformSampling(1, 5)],
    symbol_library=SymbolLibrary.from_symbol_list(["+", "-", "*", "/", "^2", "sqrt", "sin", "C"], num_variables=2),
    n_samples=200,
    seed=0,
    max_evaluations=300,
)
results = dataset.evaluate_approach(Grow(), num_experiments=5, initial_seed=0, verbose=False)
for result in results:
    print(f"{result.best_expr}  ({result.evaluation_calls} evaluations, stopped by {result.stop_reason})")

# -------------------------------------------------- Stopping and extending a run --------------------------------
# With checkpoint_dir, each run is saved as it goes. After Ctrl-C or a crash, the same call with resume=True
# continues it; with keep_checkpoint=True, a finished run can be extended with a larger budget.
shutil.rmtree(OUT / "checkpoints", ignore_errors=True)  # an existing checkpoint is never overwritten: start afresh
dataset.max_evaluations = 20  # too small on purpose: the run stops before it finds the formula
results = dataset.evaluate_approach(
    Grow(), initial_seed=0, checkpoint_dir=OUT / "checkpoints", keep_checkpoint=True, verbose=False
)
print(f"\nAfter {results[0].evaluation_calls} evaluations: {results[0].best_expr}")

# The extended run continues where it stopped; its result equals that of a run with the larger budget from the start.
results = dataset.extend_run(Grow(), results[0].checkpoint["path"], max_evaluations=300)
print(f"After {results[0].evaluation_calls} evaluations: {results[0].best_expr}")

# ------------------------------------------------ Hyperparameters and saving ------------------------------------
# A grid saves an approach as its class path and constructor arguments, and rebuilds it from them.
config = Grow(batch_size=16, name="Grow-16").to_dict()
print("\nSaved as:", config)
print(Approach.from_dict(config).batch_size)
