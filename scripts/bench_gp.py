"""
Compare settings of ``GeneticProgramming`` with its defaults and with ProGED, to choose the defaults.

    python scripts/bench_gp.py run [--configs default retry ...] [--tasks NG-4 I.16.6 ...] [--seeds 10]
    python scripts/bench_gp.py report

``run`` continues where an earlier one stopped, and adds seeds, tasks or settings to it; results go to
``results/bench_gp/budget_<budget>/``, which git ignores. Run it memory-capped:

    systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=0 python scripts/bench_gp.py run

Every setting differs from the defaults in one thing and gets the same seeds and number of evaluations.
The refit after a run is turned off: it is slow and not part of the search. Feynman tasks get
1,000 freshly drawn rows. Reported per setting:

  - ``solved``: share of runs that reached the success threshold, with the standard error over runs;
  - ``better``/``worse``: tasks on which it solved more/fewer runs than the defaults or, if equal, had a
    median error at least 10% lower/higher;
  - ``evals``: mean evaluations used (a solved run stops early); ``seconds``: mean time of a run;
  - ``repeats``, ``rejected``: skipped children per evaluation;
  - ``length``: mean number of tokens of the best expression.
"""

# ruff: noqa: E402
import argparse
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before NumPy is imported: the runs already use all workers

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from SRToolkit.approaches import GeneticProgramming, ProGED
from SRToolkit.dataset import Feynman, Nguyen
from SRToolkit.experiments import ExperimentGrid

ROOT = Path(__file__).resolve().parent.parent / "results" / "bench_gp"
TASKS = ["NG-3", "NG-4", "NG-5", "NG-6", "NG-7", "NG-9"]
TASKS += ["I.6.2a", "I.16.6", "I.27.6", "I.30.5", "II.11.28", "III.15.12"]

ROWS = 1000  # of a Feynman task, instead of 10,000: fitting on all of them takes most of the time


class RelativeParsimony(GeneticProgramming):
    """GP with ``parsimony`` given relative to the standard deviation of the target."""

    def __init__(self, relative_parsimony: float = 0.0, retry_repeats: bool = False, *, name: str = "GP") -> None:
        super().__init__(retry_repeats=retry_repeats, name=name)
        self.relative_parsimony = relative_parsimony

    def start(self, evaluator, seed=None):
        self.parsimony = self.relative_parsimony * float(np.std(evaluator.y))
        return super().start(evaluator, seed)


CONFIGS: dict[str, dict] = {
    "default": {},
    "population_100": {"population_size": 100},
    "population_200": {"population_size": 200},
    "population_1000": {"population_size": 1000},
    "tournament_3": {"tournament_size": 3},
    "tournament_15": {"tournament_size": 15},
    "roulette": {"selection": "roulette"},
    "rank": {"selection": "rank"},
    "steady_state": {"replacement": "steady_state"},
    "elites_10": {"elites": 10},
    "mutation_0.3": {"p_crossover": 0.7, "p_subtree_mutation": 0.3},
    "mutation_0.5": {"p_crossover": 0.5, "p_subtree_mutation": 0.5},
    "all_mutations": {
        "p_crossover": 0.6,
        "p_subtree_mutation": 0.1,
        "p_point_mutation": 0.1,
        "p_hoist_mutation": 0.1,
        "p_shrink_mutation": 0.1,
    },
    "random_0.05": {"p_crossover": 0.85, "p_random": 0.05},
    "random_0.1": {"p_crossover": 0.8, "p_random": 0.1},
    "combine": {"combine_operations": True, "p_crossover": 0.9, "p_subtree_mutation": 0.3},
    "retry": {"retry_repeats": True},
    "half_and_half": {"init": "half_and_half"},
    "max_length_30": {"max_length": 30},
}


def approach(name: str):
    if name == "ProGED":
        return ProGED()
    if name.startswith("parsimony_"):
        return RelativeParsimony(float(name.split("_")[1]), retry_repeats=name.endswith("_retry"), name=name)
    return GeneticProgramming(**CONFIGS[name], name=name)


ALL = [*CONFIGS, "parsimony_0.0003", "parsimony_0.0003_retry", "parsimony_0.001_retry", "ProGED"]


def task(name: str, budget: int):
    dataset = Nguyen().create_dataset(name) if name.startswith("NG") else Feynman().create_dataset(name, ROWS, seed=0)
    return dataset.replace(budget=budget, settings=dataset.settings.replace(refit={"enabled": False}))


def make_grid(args: argparse.Namespace) -> ExperimentGrid:
    return ExperimentGrid(
        [task(name, args.budget) for name in args.tasks],
        [approach(name) for name in args.configs],
        num_experiments=args.seeds,
        results_dir=str(ROOT / f"budget_{args.budget}"),
        top_k=1,
        keep_all_models=False,
        snapshot_interval=None,
    )


def run(args: argparse.Namespace) -> None:
    jobs = make_grid(args).jobs(state="remaining")
    jobs.sort(key=lambda job: job.info.seed)  # so an interrupted run has complete seeds for every setting
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(job.run) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 20 == 0 or done == len(jobs):
                minutes = (time.time() - start) / 60
                left = minutes / done * (len(jobs) - done)
                print(f"{done}/{len(jobs)} runs, {minutes:.1f} min, about {left:.0f} min left", flush=True)


def report(args: argparse.Namespace) -> None:
    grid = make_grid(args)
    names = {t: task(t, args.budget).dataset_name for t in args.tasks}  # drawn data changes the name
    results = {c: {t: grid.load_results(names[t], c).results for t in args.tasks} for c in args.configs}
    counts = {len(runs) for by_task in results.values() for runs in by_task.values()}
    if len(counts) > 1:
        print(f"Unfinished: between {min(counts)} and {max(counts)} runs per task and setting.\n")
    results = {c: by_task for c, by_task in results.items() if all(by_task.values())}
    spread = {t: float(np.std(task(t, args.budget).y)) for t in args.tasks}

    def solved(c: str, t: str) -> float:
        return float(np.mean([r.success for r in results[c][t]]))

    def error(c: str, t: str) -> float:
        return float(np.median([r.min_error for r in results[c][t]])) / spread[t]

    print("| setting | solved | better | worse | evals | seconds | repeats | rejected | length |")
    print("|---|---|---|---|---|---|---|---|---|")
    for c in sorted(results, key=lambda c: -np.mean([solved(c, t) for t in args.tasks])):
        runs = [r for t in args.tasks for r in results[c][t]]
        share = np.mean([r.success for r in runs])
        better = worse = 0
        for t in args.tasks if "default" in results else []:
            ours, theirs = solved(c, t), solved("default", t)
            better += ours > theirs or (ours == theirs < 1 and error(c, t) < 0.9 * error("default", t))
            worse += ours < theirs or (ours == theirs < 1 and error("default", t) < 0.9 * error(c, t))
        evaluations = sum(r.evaluation_calls for r in runs)
        skips = [sum(r.skips.get(reason, 0) for r in runs) / evaluations for reason in ("evaluated", "rejected")]
        print(
            f"| {c} | {share:.0%} ± {np.sqrt(share * (1 - share) / len(runs)):.0%} | {better} | {worse} "
            f"| {evaluations / len(runs):.0f} | {np.mean([r.wall_time for r in runs]):.1f} "
            f"| {skips[0]:.2f} | {skips[1]:.2f} | {np.mean([len(r.top_models(1)[0].expr) for r in runs]):.0f} |"
        )
    print("\nSolved runs and median error / std(y) per task:\n")
    print("| setting | " + " | ".join(args.tasks) + " |")
    print("|---" * (len(args.tasks) + 1) + "|")
    for c in results:
        print(f"| {c} | " + " | ".join(f"{solved(c, t):.0%}, {error(c, t):.1g}" for t in args.tasks) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "report"])
    parser.add_argument("--configs", nargs="+", default=ALL)
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--budget", type=int, default=20_000, help="evaluations per run")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    {"run": run, "report": report}[arguments.command](arguments)
