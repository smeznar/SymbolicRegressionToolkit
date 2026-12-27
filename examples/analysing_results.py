"""Read what a run found: the best models, how fast the search improved, validity, and scores on new data.

The runnable version of the "Analysing Results" guide (docs/guides/analysing-results.md). Writes ng6.json to
examples/out/.
"""

from pathlib import Path

from SRToolkit.approaches import ProGED
from SRToolkit.dataset import Nguyen
from SRToolkit.evaluation import Results
from SRToolkit.evaluation.result_augmentation import ExpressionSimplifier, ExpressionToLatex, HoldoutMetric

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

dataset = Nguyen().create_dataset("NG-6").replace(budget=2000)  # y = sin(x) + sin(x + x^2)
results = dataset.evaluate_approach(ProGED(), num_experiments=3, initial_seed=0, verbose=False)

# ---------------------------------------------- One result per experiment ---------------------------------------
for result in results:
    print(f"{result.best_expr}  error={result.min_error:.3g}  stop={result.stop_reason}")

# --------------------------------------------------- The best models --------------------------------------------
result = results[0]
print("\nTop models:")
for model in result.top_models(3):
    print(" ", "".join(model.expr), f"{model.best_error:.3g}", model.best_parameters, model.status)

# The Pareto front trades error against length: each model is the best of its length and beats every shorter one.
print("Pareto front:")
for model in result.pareto_front():
    print(" ", len(model.expr), "".join(model.expr), f"{model.best_error:.3g}")

# -------------------------------------------- How fast the search improved --------------------------------------
print("\nImprovements (call, model index):", result.best_so_far()[:4])
print("Best error within 10, 100, 1000 calls:", result.best_error_within([10, 100, 1000]))
print("First call below an error of 0.7:", result.calls_to_threshold(0.7))  # None if never reached
# The same measured in other counts: "generated" also counts the samples ProGED skipped as repeats.
print("Length of the run in each count:", result.counts)
print("First sample below an error of 0.7:", result.calls_to_threshold(0.7, count="generated"))

# -------------------------------------------- How many proposals were valid -------------------------------------
counts = result.status_counts()
print("\nStatuses:", counts)
print("Validity:", 1 - counts["invalid"] / (sum(counts.values()) - counts["error"]))

# ------------------------------------------------- Saving and loading -------------------------------------------
results.save(OUT / "ng6.json")
results = Results.load(OUT / "ng6.json")

# -------------------------------------------- Adding information after the run ----------------------------------
# Augmenters add data to the best expression and the top models of each result, saved with the results.
X_test, y_test = dataset.resample(1000, seed=123)  # fresh samples from the input distribution
results.augment(
    [
        ExpressionSimplifier(),
        ExpressionToLatex(),
        HoldoutMetric((X_test, y_test), metric="r2", background_knowledge=dataset.background_knowledge),
    ]
)
print()
results.print_results(experiment_number=0)
