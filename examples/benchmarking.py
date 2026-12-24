"""Run an approach on a benchmark task, watch and stop the run, and extend it from a checkpoint.

The runnable version of the "Benchmarking SR Approaches" guide (docs/guides/benchmarking.md). Writes logs and
checkpoints to examples/out/.
"""

import shutil
from pathlib import Path

from SRToolkit.approaches import ProGED
from SRToolkit.dataset import Nguyen
from SRToolkit.evaluation.callbacks import (
    BestExpressionFound,
    Callback,
    EarlyStoppingCallback,
    LoggingCallback,
    ProgressBarCallback,
)
from SRToolkit.utils.types import Budget

OUT = Path(__file__).parent / "out"

# --------------------------------------------- Loading a benchmark and a task -----------------------------------
nguyen = Nguyen()  # 10 polynomial and trigonometric equations
print(nguyen.list_datasets(num_variables=2, verbose=False))

dataset = nguyen.create_dataset("NG-5")
print(dataset.X.shape, dataset.y.shape, dataset.original_equation)
print(dataset.describe())  # what an approach may know about the task, without the answer

# Fresh data from the same input distribution; the stored data is not changed.
print("Fresh data:", nguyen.create_dataset("NG-5", n_samples=500, seed=1).X.shape)

# ------------------------------------------------- Running an approach ------------------------------------------
# Each experiment stops at the success threshold or when the budget runs out (100 000 for Nguyen; lowered here).
dataset = dataset.replace(budget=2000)
results = dataset.evaluate_approach(ProGED(), num_experiments=3, initial_seed=0, top_k=20)
results.print_results()

# The same task ranked by BED: a copy, whose success threshold is BED's default instead of the benchmark's RMSE.
bed_dataset = dataset.replace(ranking_function="bed", budget=500)
bed_dataset.evaluate_approach(ProGED(), num_experiments=1, initial_seed=0).print_results()

# -------------------------------------------------- Watching and stopping a run ---------------------------------
results = dataset.evaluate_approach(
    ProGED(),
    num_experiments=1,
    initial_seed=0,
    callbacks=[
        ProgressBarCallback(),
        EarlyStoppingCallback(budget=Budget(time=600)),  # 10 minutes
        LoggingCallback(str(OUT / "logs" / "{dataset_name}_{seed}.log")),
    ],
)


# A callback of your own overrides the events it needs; returning a string from an event stops the run.
class PrintEveryImprovement(Callback):
    def on_best_expression(self, event: BestExpressionFound):
        print(f"  [{event.evaluation_number}] {event.expression}  error={event.error:.3g}")


print("\nImprovements of one run:")
dataset.evaluate_approach(
    ProGED(), num_experiments=1, initial_seed=0, verbose=False, callbacks=[PrintEveryImprovement()]
)

# --------------------------------------------------- Checkpoints ------------------------------------------------
# Each experiment writes what it evaluates to out/runs/{dataset}/{approach}/exp_{seed}.sqlite. After a crash or
# Ctrl-C, the same call with resume=True continues; keep_checkpoint=True keeps the files of finished experiments.
shutil.rmtree(OUT / "runs", ignore_errors=True)  # an existing checkpoint is never overwritten: start afresh
results = dataset.evaluate_approach(
    ProGED(), num_experiments=2, initial_seed=0, checkpoint_dir=OUT / "runs", keep_checkpoint=True, verbose=False
)

# A larger budget afterwards: the result is the same as a run that had it from the start.
path = results[0].checkpoint["path"]
extended = dataset.extend_run(ProGED(), path, budget=4000)
print("\nExtended:", results[0].evaluation_calls, "->", extended[0].evaluation_calls)
