"""Run a grid of datasets x approaches x seeds, track its progress, adapt approaches once, and prepare a cluster run.

The runnable version of the "Running Experiments" guide (docs/guides/experiments.md). Writes results, the adapted
EDHiE model and the job commands to examples/out/grid/. Finished jobs are never run again: run the script a second
time and it only reports progress and results.

The EDHiE part needs ``pip install 'symbolic-regression-toolkit[approaches]'``.
"""

from pathlib import Path

from SRToolkit.approaches import EDHiE, ProGED
from SRToolkit.dataset import Nguyen
from SRToolkit.experiments import ExperimentGrid

OUT = Path(__file__).parent / "out" / "grid"

# ---------------------------------------------------- Setting up a grid -----------------------------------------
nguyen = Nguyen()
datasets = [nguyen.create_dataset(name) for name in ["NG-1", "NG-8"]]
for dataset in datasets:
    dataset.max_evaluations = 2000

# The approaches of a grid need different names: two variants of one approach are told apart by name.
proged, noskip = ProGED(), ProGED(skip_evaluated=False, name="ProGED-noskip")
grid = ExperimentGrid(
    datasets=datasets, approaches=[proged, noskip], num_experiments=2, results_dir=str(OUT / "nguyen")
)

# ---------------------------------------------- Running jobs and tracking progress ------------------------------
# jobs(state="remaining") returns the jobs that are neither done nor running; an interrupted or crashed job
# resumes from its checkpoint.
for job in grid.jobs(state="remaining"):
    print("Running", job)
    job.run()

grid.progress()
for result in grid.load_results("NG-8", proged.name):
    print(result.best_expr, result.min_error, result.success)

# ------------------------------------------------- Approaches that adapt once -----------------------------------
# EDHiE trains a model on the symbol library before it searches. Each (approach, dataset) pair gets a state file;
# these two datasets share their symbols, so they share one trained model, adapted once.
two_variables = [nguyen.create_dataset(name) for name in nguyen.list_datasets(num_variables=2, verbose=False)]
for dataset in two_variables:
    dataset.max_evaluations = 2000

edhie = EDHiE(
    num_expressions=5000, epochs=5, verbose=False
)  # a smaller model than the default, to keep the example fast
grid = ExperimentGrid(
    datasets=two_variables,
    approaches=[ProGED(), edhie],
    num_experiments=2,
    results_dir=str(OUT / "edhie"),
    adapted_states={edhie.name: {ds.dataset_name: str(OUT / "edhie" / "edhie_2v.pt") for ds in two_variables}},
)
grid.adapt_if_missing()  # does nothing once the state file exists

# ------------------------------------------------- Running on a cluster -----------------------------------------
# save_commands writes the grid to grid.json, fetches the data into the cache, and writes one command per job that
# is not done, to run with e.g. GNU Parallel (parallel -j 8 < commands.txt) or a SLURM array (see the guide).
grid.save_commands(str(OUT / "edhie" / "commands.txt"))
commands = [line for line in (OUT / "edhie" / "commands.txt").read_text().splitlines() if not line.startswith("#")]
print(f"\n{len(commands)} commands to run", *commands[:1], sep="\n")

# Here they run in this process instead.
for job in grid.jobs(state="remaining"):
    job.run()
grid.progress()

# --------------------------------------------------- Saving a grid ----------------------------------------------
# The saved grid.json builds the grid again, e.g. on the cluster or later for the analysis.
reloaded = ExperimentGrid.from_dict(str(OUT / "edhie" / "grid.json"))
print("\nReloaded grid, EDHiE on NG-9:", reloaded.load_results("NG-9", edhie.name)[0].best_expr)
