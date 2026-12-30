---
title: Running Experiments
---

# Running Experiments

An [ExperimentGrid][SRToolkit.experiments.experiment_grid.ExperimentGrid] runs every
combination of datasets × approaches × seeds. Each combination is a job with its own result
file, so a grid can run in one process, in parallel on a cluster, or a bit at a time: finished
jobs are never run again, and interrupted ones resume.

## Setting up a grid

```python
from SRToolkit.approaches import GeneticProgramming, ProGED
from SRToolkit.dataset import Nguyen
from SRToolkit.experiments import ExperimentGrid

nguyen = Nguyen()
datasets = [nguyen.create_dataset(name).replace(budget=2000) for name in ["NG-1", "NG-8"]]

proged = ProGED()
grid = ExperimentGrid(
    datasets=datasets,
    approaches=[proged, GeneticProgramming(), GeneticProgramming(population_size=50, name="GP-50")],
    num_experiments=2,
    results_dir="runs/nguyen",
)
```

`datasets` also takes a whole benchmark (`datasets=Nguyen()`). The approaches of a grid need
different names. To compare settings of one approach, give each variant its own `name`, as for the
genetic programming with a population of 50 above. Seeds run from `initial_seed` (default 0). `callbacks`, `top_k`, `keep_all_models` and
the checkpoint options of [evaluate_approach][SRToolkit.dataset.dataset.Dataset.evaluate_approach]
apply to every job.

By default a grid saves only the `top_k` best models of each run, its Pareto front and a summary, so
that result files stay small. To look at every model later, set `keep_checkpoint=True` (one SQLite file
per run) or `keep_all_models=True` (all models in the result file) before running the jobs.

## Running jobs and tracking progress

```python
for job in grid.jobs(state="remaining"):  # jobs that are neither done nor running
    job.run()

grid.progress()
```

```text
12 jobs: 2 datasets × 3 approaches × 2 seeds
done 12 (100%)

Dataset  ProGED   GP  GP-50
---------------------------
NG-1        2/2  2/2    2/2
NG-8        2/2  2/2    2/2
---------------------------
Total       4/4  4/4    4/4
```

A cell counts its done jobs out of all, then `▸n` running and `✗n` interrupted or crashed ones. A table
wider than the terminal, or `progress(by=None)`, gets one row per dataset, noise condition and
approach instead.
Below the table, `progress()` lists the running, interrupted and crashed jobs, with their
evaluations, best error and wall time so far, and the limit of the budget they are closest to. [jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.jobs]
and `progress` take the same filters, by state, dataset, approach, seed and noise:

```python
grid.progress(approach="ProGED", state="remaining", by="dataset")  # datasets in the columns
crashed = grid.jobs(state="crashed", dataset="NG-8")
```

`load_results` returns the [Results][SRToolkit.evaluation.results.Results] of one dataset and
approach (see [Analysing Results](analysing-results.md)):

```python
for result in grid.load_results("NG-8", proged.name):
    print(result.best_expr, result.min_error, result.success)
```

```text
X_0/sqrt(X_0)/X_0*X_0 9.14321669947941e-16 True
sqrt(X_0) 0.0 True
```

## Noise levels

`noise_levels` and `noise_kinds` add noise to the targets `y` the search runs on, so the grid
compares approaches across noise (see
[Dataset.with_noise][SRToolkit.dataset.dataset.Dataset.with_noise] for how it is scaled):

```python
grid = ExperimentGrid(
    datasets=datasets,
    approaches=[proged],
    num_experiments=2,
    results_dir="runs/nguyen-noise",
    noise_levels=[0, 0.001, 0.01, 0.1],
    noise_kinds=["gaussian"],  # the default; "uniform", "laplace" or "srbench" add conditions
)
results = grid.load_results("NG-8", proged.name, noise_level=0.01, noise_kind="gaussian")
```

Level 0 is the clean data; every kind is combined with every other level. Each job draws its
noise with its own seed, so the runs of one condition see different noise, and the test split
stays clean. `progress()` shows one row per dataset and condition, and `progress(by="noise")` puts
the conditions in the columns. The default success threshold (`1e-7` for RMSE) cannot be reached on
noisy data, so compare the conditions by the test scores, or give the datasets a threshold near
the noise level.

## Interrupted, crashed and repeated jobs

Each job keeps its files in `results_dir/{dataset}/{approach}/` (with noise,
`results_dir/{dataset}_{kind}{level}/{approach}/`):

| File | Meaning |
|---|---|
| `exp_{seed}.json` | the result; the job is done |
| `exp_{seed}.sqlite` | the checkpoint, while the job is unfinished |
| `exp_{seed}.lock` | the job is running, so no second process runs it |

`job.status` reads them: `"done"`, `"running"`, `"not started"`, `"interrupted"` (stopped by
Ctrl-C or SIGTERM) or `"crashed"`. Running an interrupted or crashed job again resumes it from its
checkpoint; nothing else is needed after a crash, a timeout or a killed process. To run a done
job again from scratch, use `job.run(rerun=True)`.

To give finished jobs a larger budget later, create the grid with `keep_checkpoint=True` and
extend them: `job.extend(budget=50_000)` continues the run where it stopped, as
[Dataset.extend_run][SRToolkit.dataset.dataset.Dataset.extend_run] does.

## Approaches that adapt once

Some approaches learn something from the task before they search. EDHiE, for example, trains a
model on the symbol library (it needs `pip install 'symbolic-regression-toolkit[approaches]'`).
An [AdaptedState][SRToolkit.experiments.experiment_grid.AdaptedState] names the file of a trained model
and the runs that use it. Adapt the missing ones before running:

```python
from SRToolkit.approaches import EDHiE
from SRToolkit.dataset import Feynman
from SRToolkit.experiments import AdaptedState

feynman = Feynman()
datasets = [feynman.create_dataset(n) for n in feynman.list_datasets(num_variables=2, verbose=False)[:4]]

edhie = EDHiE()
grid = ExperimentGrid(
    datasets=datasets,
    approaches=[ProGED(), edhie],
    num_experiments=5,
    results_dir="runs/feynman",
    # these datasets share their symbols, grammar and constraints, so they share one trained model
    adapted_states=AdaptedState("runs/feynman/edhie_2v.pt", approach=edhie.name),
)
grid.adapt_if_missing()
```

A missing state is adapted once, on the first dataset and with the first seed it is for (a job that
runs without this step adapts on its own dataset).
`grid.adapt_one(edhie.name, name, force=True)` adapts it again.

Here all seeds use the same model, so the spread over the seeds shows only the randomness of the
search. `approach`, `dataset` and `seed` choose the runs of a state: one value, a list, or all if left
out. One model for every two seeds of a grid with the seeds 0 to 9:

```python
adapted_states = [
    AdaptedState(f"runs/feynman/edhie_2v_{seed}.pt", approach=edhie.name, seed=[seed, seed + 1])
    for seed in range(0, 10, 2)
]
```

Runs that share a model are not independent, also across the datasets. If the datasets of a grid have
different symbols, give each group its own models with `dataset=`; the grid warns if one is shared.

## Running on a cluster

`save_commands` writes the grid to `results_dir/grid.json`, fetches every dataset into the
cache (so workers without network access only read it), and writes one command per job that is not
done:

```python
grid.save_commands("runs/feynman/commands.txt")
```

```bash
python -m SRToolkit.experiments run_job --grid /home/me/runs/feynman/grid.json --dataset I.12.1 --approach ProGED --seed 0
```

If these jobs need adapted states that are missing, it also writes `prepare_commands.txt`, one line
per state, which must finish before the jobs start. Run the lines with any tool, e.g. GNU Parallel:

```bash
parallel -j 8 < runs/feynman/prepare_commands.txt  # only if it exists
parallel -j 8 < runs/feynman/commands.txt
```

or as SLURM job arrays. This script runs the `$SLURM_ARRAY_TASK_ID`-th command of a file (the
files start with a `#` comment line, which it skips):

```bash
#!/bin/bash
#SBATCH --time=04:00:00 --mem=4G
grep -v '^#' "$1" | sed -n "${SLURM_ARRAY_TASK_ID}p" | bash
```

Save it as `run_line.sh`, then submit the prepare file and the jobs, the second waiting for the
first:

```bash
cd runs/feynman
prep=$(sbatch --parsable --array=1-$(grep -vc '^#' prepare_commands.txt) run_line.sh prepare_commands.txt)
sbatch --dependency=afterok:$prep --array=1-$(grep -vc '^#' commands.txt) run_line.sh commands.txt
```

Without a prepare file, submit only the second line, without `--dependency`.

The same steps are available from the shell, for a saved grid:

```bash
python -m SRToolkit.experiments commands --grid runs/feynman/grid.json --out runs/feynman/commands.txt
python -m SRToolkit.experiments adapt --grid runs/feynman/grid.json
python -m SRToolkit.experiments progress --grid runs/feynman/grid.json
```

A job that was cut off by the scheduler resumes when its line runs again: regenerate the file
with `commands` (by default it lists the jobs that are neither done nor running; `--state crashed`
lists only crashed ones) and submit it again. All options are in the
[command line reference](../references/experiments/cli.md).

## Saving and sharing a grid

`grid.save()` writes `results_dir/grid.json`, and `ExperimentGrid.from_dict("runs/feynman/grid.json")`
reads it back, with `results_dir` set to wherever the file now is. To hand a grid to someone else,
with its data, custom code and (optionally) results, use
[share.save][SRToolkit.share.save]; see [Sharing](sharing.md).

## Next steps

- Complete script: [`examples/experiments.py`](https://github.com/smeznar/SymbolicRegressionToolkit/blob/master/examples/experiments.py).
