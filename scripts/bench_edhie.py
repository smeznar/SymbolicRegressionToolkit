"""
Compare how the HVAE of ``EDHiE`` is trained: the loss, the number of training expressions and epochs.

    python scripts/bench_edhie.py train [--losses beta kl20 ...] [--sizes 20 40] [--epochs 20 40]
    python scripts/bench_edhie.py search [--seeds 1] [--first-seed 0] [--settings beta_20k_20ep_s0 ...]
    python scripts/bench_edhie.py report [same options]
    python -m SRToolkit.experiments progress --grid results/bench_edhie/budget_50000/grid.json

``train`` trains one HVAE per setting and number of variables; all Feynman datasets with the same number of
variables have the same symbol library, so they share it. ``search`` puts these HVAEs into an
``ExperimentGrid`` as adapted states, writes its command file and runs the commands in parallel, each in its
own process, as on a cluster; an interrupted search resumes from its checkpoints. Both continue where they
stopped; results go to ``results/bench_edhie/``, which git ignores. ``search`` limits its memory itself; run
``train`` memory-capped:

    systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 python scripts/bench_edhie.py train

Losses: ``beta`` is the default, ``kl<n>`` is ``kl_capacity=n``. Every setting gets the same evaluations and
search seeds. The refit after a run is off, and the tasks get 1,000 freshly drawn rows. ProGED is a reference.
"""

# ruff: noqa: E402
import argparse
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before NumPy is imported: the workers already use the cores

import contextlib
import itertools
import json
import shlex
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from SRToolkit.approaches import EDHiE, ProGED
from SRToolkit.dataset import Feynman
from SRToolkit.experiments import AdaptedState, ExperimentGrid

ROOT = Path(__file__).resolve().parent.parent / "results" / "bench_edhie"
# By number of variables. The last one of 2 and the last three of 3 are for the second round: drawn at random
# from the formulas that are not plain products of powers, before any search on them.
TASKS = {
    2: ["II.38.14", "II.11.28", "I.6.2", "I.26.2"],
    3: ["I.27.6", "I.16.6", "I.30.5", "II.24.17", "II.37.1", "I.6.2b"],
}
ROWS = 1000
SLICE = "bench_edhie.slice"  # systemd's name for the group of all runs


def settings(args: argparse.Namespace) -> list[tuple[str, int, int, int]]:
    """(loss, thousands of expressions, epochs, training seed) of every HVAE, the quickest first."""
    every = itertools.product(range(args.training_seeds), args.sizes, args.epochs, args.losses)
    found = [(loss, size, epochs, seed) for seed, size, epochs, loss in every]
    return [s for s in found if args.settings is None or label(*s) in args.settings]


def label(loss: str, size: int, epochs: int, seed: int) -> str:
    return f"{loss}_{size}k_{epochs}ep_s{seed}"


def approach(setting: tuple[str, int, int, int]) -> EDHiE:
    loss, size, epochs, _ = setting
    return EDHiE(
        num_expressions=1000 * size,
        epochs=epochs,
        kl_capacity=None if loss == "beta" else float(loss.removeprefix("kl")),
        verbose=False,
        name=label(*setting),
    )


def state(variables: int, setting: tuple[str, int, int, int]) -> Path:
    return ROOT / "hvae" / f"{variables}v_{label(*setting)}.pt"


def task(name: str, budget: int):
    dataset = Feynman().create_dataset(name, ROWS, seed=0)
    return dataset.replace(budget=budget, settings=dataset.settings.replace(refit={"enabled": False}))


def train(variables: int, setting: tuple[str, int, int, int]) -> float:
    """Train one HVAE; save it with its reconstruction of 1,000 freshly sampled expressions."""
    import importlib

    import torch

    from SRToolkit.utils import tokens_to_tree

    module = importlib.import_module("SRToolkit.approaches.EDHiE")
    knowledge = task(TASKS[variables][0], 1).background_knowledge
    model = approach(setting)
    start = time.time()
    model.adapt(None, knowledge, (), seed=setting[-1])
    seconds = time.time() - start

    library = knowledge.symbol_library
    np.random.seed(10_000)
    torch.manual_seed(0)
    probe = EDHiE(num_expressions=1000, verbose=False).training_expressions(knowledge, ())
    trees = [tokens_to_tree(expr, library) for expr in probe]
    batch = module._create_batch(trees, library.symbols2index())
    with torch.no_grad():
        mu, logvar, logits = model.model(batch)
        targets = torch.cat([level.symbols for level in batch])
        _, ce, kl = module._hvae_loss(logits, targets, mu, logvar, 0.0)
        decoded = model.model.decode(mu, 30)
        prior = model.model.decode(torch.randn(1000, model.latent_size), 30)

    def key(tree):
        return None if tree is None else tuple(tree.to_list(notation="prefix"))

    measured = {
        "seconds": seconds,
        "ce": ce.item(),
        "kl": kl.item(),
        "exact": float(np.mean([key(a) == key(b) for a, b in zip(trees, decoded)])),
        "distinct": len({key(tree) for tree in prior if tree is not None}) / 1000,
    }
    path = state(variables, setting)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps(measured))
    model.save_adapted_state(f"{path}.tmp")
    os.replace(f"{path}.tmp", path)  # last: its existence marks a finished training
    return seconds


def make_grid(args: argparse.Namespace) -> ExperimentGrid:
    chosen = [s for s in settings(args) if all(state(variables, s).exists() for variables in TASKS)]
    tasks = {name: task(name, args.budget) for name in args.tasks}
    return ExperimentGrid(
        list(tasks.values()),
        [ProGED(), *map(approach, chosen)],
        num_experiments=args.seeds,
        initial_seed=args.first_seed,
        results_dir=str(ROOT / f"budget_{args.budget}"),
        adapted_states=[
            AdaptedState(
                str(state(variables, s)),
                approach=label(*s),
                dataset=[tasks[name].dataset_name for name in names if name in tasks],
            )
            for s in chosen
            for variables, names in TASKS.items()
        ],
        top_k=1,
        keep_all_models=False,
    )


def work(function, jobs: list[tuple], workers: int) -> None:
    start = time.time()
    # Not forked: with NumPy's Intel OpenMP and PyTorch both loaded, forked workers are all pinned to one core.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(function, *job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            minutes = (time.time() - start) / 60
            left = minutes / done * (len(jobs) - done)
            if done % max(1, len(jobs) // 40) == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} done, {minutes:.1f} min, about {left:.0f} min left", flush=True)


def search(args: argparse.Namespace) -> None:
    grid = make_grid(args)
    commands = Path(grid.results_dir) / "commands.txt"
    grid.save_commands(str(commands))
    # Each run has its own memory limit, so one that needs too much is killed without the others; the slice
    # limits all of them together. A killed run is unfinished: the next search resumes its checkpoint.
    subprocess.run(["systemctl", "--user", "set-property", "--runtime", SLICE, f"MemoryMax={args.total_memory}"])
    limits = ["-p", f"MemoryMax={args.memory}", "-p", "MemorySwapMax=0"]
    scope = ["systemd-run", "--user", "--scope", "-q", f"--slice={SLICE}", *limits, "nice", "-n", "10"]
    workers = ["xargs", "-a", str(commands), "-d", "\n", "-P", str(args.workers), "-I{}"]
    # The runs import this copy, so changes to the repository do not reach a benchmark that is under way.
    code = ROOT / "code"
    package = ROOT.parent.parent / "SRToolkit"
    if not code.exists():
        shutil.copytree(package, code / "SRToolkit")
    changed = [
        str(file.relative_to(package))
        for file in sorted(package.rglob("*.py"))
        if not (copy := code / "SRToolkit" / file.relative_to(package)).exists()
        or copy.read_bytes() != file.read_bytes()
    ]
    if changed:
        print(f"Warning: the runs use the older copy in {code}. Changed since: {', '.join(changed)}", flush=True)
    # The outer shell survives a killed run; xargs would stop the whole benchmark.
    run_one = f'{shlex.join(scope)} sh -c "$1" || echo "Unfinished: $1"'
    environment = {**os.environ, "PYTHONPATH": str(code)}
    subprocess.run([*workers, "sh", "-c", run_one, "_", "{}"], cwd=code, env=environment)
    grid.progress()


def report(args: argparse.Namespace) -> None:
    print("HVAEs, on 1,000 freshly sampled expressions:\n")
    print("| variables | setting | minutes | cross-entropy | KL | exact reconstruction | distinct prior samples |")
    print("|---|---|---|---|---|---|---|")
    for variables in TASKS:
        for setting in settings(args):
            path = ROOT / "hvae" / f"{variables}v_{label(*setting)}.json"
            if path.exists():
                m = json.loads(path.read_text())
                print(
                    f"| {variables} | {label(*setting)} | {m['seconds'] / 60:.1f} | {m['ce']:.3f} | {m['kl']:.1f} "
                    f"| {m['exact']:.0%} | {m['distinct']:.0%} |"
                )

    grid = make_grid(args)
    names = ["ProGED", *(label(*s) for s in settings(args))]
    runs: dict[str, dict[str, list]] = {}  # by setting and task
    spread = {}
    for name in args.tasks:
        dataset = task(name, args.budget)
        spread[name] = float(np.std(dataset.y))
        for approach_name in names:
            with contextlib.suppress(KeyError):  # its HVAE is not trained yet
                if found := grid.load_results(dataset.dataset_name, approach_name).results:
                    runs.setdefault(approach_name, {})[name] = found

    print("\nSearches: solved runs, median error / std(y) per task:\n")
    print("| setting | solved | evaluations | repeats | seconds | " + " | ".join(spread) + " |")
    print("|---" * (len(spread) + 5) + "|")
    for approach_name, by_task in runs.items():
        every = [r for found in by_task.values() for r in found]
        evaluations = sum(r.evaluation_calls for r in every)
        cells = [
            f"{np.mean([r.success for r in by_task[t]]):.0%}, "
            f"{np.median([r.min_error for r in by_task[t]]) / spread[t]:.1g}"
            if t in by_task
            else ""
            for t in spread
        ]
        print(
            f"| {approach_name} | {sum(r.success for r in every)}/{len(every)} | {evaluations / len(every):.0f} "
            f"| {sum(r.skips.get('evaluated', 0) for r in every) / evaluations:.2f} "
            f"| {np.mean([r.wall_time for r in every]):.0f} | " + " | ".join(cells) + " |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "search", "report"])
    parser.add_argument("--losses", nargs="+", default=["beta", "kl10", "kl20", "kl35"])
    parser.add_argument("--sizes", nargs="+", type=int, default=[20, 40], help="thousands of training expressions")
    parser.add_argument("--epochs", nargs="+", type=int, default=[20, 40])
    parser.add_argument("--training-seeds", type=int, default=1)
    parser.add_argument("--tasks", nargs="+", default=[name for names in TASKS.values() for name in names])
    parser.add_argument("--seeds", type=int, default=1, help="searches per HVAE and task")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--settings", nargs="+", help="names of the settings to use; default: all")
    parser.add_argument("--budget", type=int, default=50_000, help="evaluations per search")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--memory", default="1200M", help="limit of one search")
    parser.add_argument("--total-memory", default="4G", help="limit of all searches together")
    arguments = parser.parse_args()
    if arguments.command == "train":
        todo = [
            (variables, setting)
            for setting in settings(arguments)
            for variables in TASKS
            if not state(variables, setting).exists()
        ]
        work(train, todo, arguments.workers)
    else:
        {"search": search, "report": report}[arguments.command](arguments)
