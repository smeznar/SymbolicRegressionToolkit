"""Command line for running a saved experiment grid: ``python -m SRToolkit.experiments``.

Every subcommand takes ``--grid PATH``, the ``grid.json`` written by
[ExperimentGrid.save][SRToolkit.experiments.experiment_grid.ExperimentGrid.save]. Run
``python -m SRToolkit.experiments <subcommand> --help`` for all options.

- ``run_job``: run one job, given by ``--dataset``, ``--approach`` and ``--seed`` (one of the
  grid's seeds), and in a grid with noise by ``--noise`` and ``--noise-kind`` (one of the grid's
  levels and kinds; defaults ``0``, no noise, and ``"gaussian"``). Running it again resumes an unfinished job from its
  checkpoint. For a done job the CLI prints "Already done" and exits with status 0, unless
  ``--rerun`` is given, which deletes its result and checkpoint and runs it afresh. For a job running in another process it prints a message
  and exits with status 1. If stopped by Ctrl-C or SIGTERM, it prints where the checkpoint is and
  exits with status 130.
- ``adapt``: pre-adapt ``"once"``-scoped approaches: every adapted state that is missing, or those
  of the one pair given by ``--dataset`` and ``--approach``. For a pair, ``--seed`` adapts only the
  state that the run with this seed uses, and ``--force`` overwrites existing states. Pairs whose
  approach does not adapt once are skipped.
- ``commands``: write ``--out``, a file of ``run_job`` lines, one per selected job; by default
  the jobs neither done nor running, so interrupted and crashed jobs resume. A done job's line
  does nothing unless ``--rerun`` is given, which makes it run afresh. It first re-saves
  ``grid.json`` to its results directory and fetches every dataset into the cache. If these jobs
  need adapted states that are missing, it also writes ``prepare_<name of out>`` next to it, which
  must be run to completion first.
- ``progress``: print the jobs' counts by state and a table of done and total jobs per approach
  (or per value of the axis ``--by`` names; one row per combination with ``--by none`` or when
  the table is wider than the terminal), then one line per job in ``--state`` (default:
  running, interrupted and crashed) with its evaluations, best error and wall time so far.

``commands`` and ``progress`` select jobs with ``--state``, ``--dataset``, ``--approach``,
``--seed``, ``--noise`` and ``--noise-kind``, each taking one or more values, as
[ExperimentGrid.jobs][SRToolkit.experiments.experiment_grid.ExperimentGrid.jobs] does; a state is
written ``not-started`` here, and ``--state all`` selects every state. In ``progress``, ``--state``
chooses only the listed jobs; the counts and table cover every selected job. ``progress`` shows dataset
names without the data hash at their end (``I.16.6_bbc1dafb`` as ``I.16.6``), and ``--dataset`` of both
takes these names too.

Usage errors (a missing or invalid option, ``--force`` or ``--seed`` without a pair) exit with status 2. Any
other error (an unknown name or seed, an invalid grid, a failing search) ends with a traceback
and exit status 1; a crashed job keeps its checkpoint and resumes when run again.

```bash
python -m SRToolkit.experiments commands --grid out/grid.json --out out/commands.txt
python -m SRToolkit.experiments adapt --grid out/grid.json
python -m SRToolkit.experiments run_job --grid out/grid.json --dataset NG-1 --approach ProGED --seed 42
python -m SRToolkit.experiments run_job --grid out/grid.json --dataset NG-1 --approach ProGED --seed 42 \
    --noise 0.01 --noise-kind gaussian
python -m SRToolkit.experiments progress --grid out/grid.json
python -m SRToolkit.experiments progress --grid out/grid.json --approach ProGED --by noise
python -m SRToolkit.experiments commands --grid out/grid.json --out out/rerun.txt --state crashed
```

See Also:
    - [ExperimentGrid.save_commands][SRToolkit.experiments.experiment_grid.ExperimentGrid.save_commands]:
      write the command files from Python.
    - [ExperimentJob.run][SRToolkit.experiments.experiment_grid.ExperimentJob.run]: what ``run_job``
      runs (resuming, rerunning, interruption).
    - [ExperimentGrid.adapt_one][SRToolkit.experiments.experiment_grid.ExperimentGrid.adapt_one]:
      what ``adapt`` runs for each pair.
    - [ExperimentGrid.progress][SRToolkit.experiments.experiment_grid.ExperimentGrid.progress]: what
      ``progress`` prints.
"""

import argparse
import os
import sys

from .experiment_grid import ExperimentGrid


def _cmd_run_job(args: argparse.Namespace) -> None:
    grid = ExperimentGrid.from_dict(args.grid)
    job = grid.build_job(args.dataset, args.approach, args.seed, args.noise, args.noise_kind)
    status = job.status
    if status == "running":
        print("[run_job] The job is running in another process; not started.")
        sys.exit(1)
    if status == "done" and not args.rerun:
        print(f"[run_job] Already done: {job.result_path}. Pass --rerun to run it again.")
        return
    try:
        job.run(rerun=args.rerun)
    except KeyboardInterrupt:
        if os.path.exists(job.checkpoint_path):
            print(
                f"[run_job] Interrupted; the checkpoint is kept at {job.checkpoint_path}. Run the job again to resume it."
            )
        else:
            print("[run_job] Interrupted before the search started; nothing was saved.")
        sys.exit(130)
    print(f"[run_job] Saved result to {job.result_path}")


def _cmd_adapt(args: argparse.Namespace) -> None:
    grid = ExperimentGrid.from_dict(args.grid)
    if args.dataset is not None:
        grid.adapt_one(args.approach, args.dataset, force=args.force, seed=args.seed)
        print(f"[adapt] Finished adapting {args.approach!r} on {args.dataset!r}.")
    else:
        grid.adapt_if_missing()
        print("[adapt] Finished adapting all approaches.")


def _filters(args: argparse.Namespace) -> dict:
    # The job filters of ExperimentGrid.jobs from the parsed options ("all" states: no filter).
    states = None if "all" in args.state else [s.replace("-", " ") for s in args.state]
    return {
        "state": states,
        "dataset": args.dataset,
        "approach": args.approach,
        "seed": args.seed,
        "noise": args.noise,
        "noise_kind": args.noise_kind,
    }


def _add_filters(parser: argparse.ArgumentParser, default_states: list[str]) -> None:
    # Add the job-filter options that _filters reads.
    parser.add_argument(
        "--state",
        nargs="+",
        default=default_states,
        choices=["done", "running", "not-started", "interrupted", "crashed", "unfinished", "remaining", "all"],
        metavar="STATE",
        help="Job states: done, running, not-started, interrupted, crashed, unfinished (interrupted and crashed), "
        f"remaining (not-started and unfinished) or all (default: {' '.join(default_states)}).",
    )
    parser.add_argument("--dataset", nargs="+", metavar="NAME", help="Only these datasets.")
    parser.add_argument("--approach", nargs="+", metavar="NAME", help="Only these approaches.")
    parser.add_argument("--seed", nargs="+", type=int, metavar="N", help="Only these seeds.")
    parser.add_argument("--noise", nargs="+", type=float, metavar="LEVEL", help="Only these noise levels (0: none).")
    parser.add_argument("--noise-kind", nargs="+", metavar="KIND", help="Only these noise kinds (of jobs with noise).")


def _cmd_commands(args: argparse.Namespace) -> None:
    grid = ExperimentGrid.from_dict(args.grid)
    prepare_path = grid.save_commands(
        path=args.out, jobs=grid.jobs(**_filters(args)), rerun=args.rerun, python_executable=args.python
    )
    if prepare_path is not None:
        print(f"[commands] Prepare commands written to {prepare_path} — run them to completion FIRST.")
    print(f"[commands] Experiment commands written to {args.out}")


def _cmd_progress(args: argparse.Namespace) -> None:
    ExperimentGrid.from_dict(args.grid).progress(**_filters(args), by=None if args.by == "none" else args.by)


def main() -> None:
    """Run the ``python -m SRToolkit.experiments`` command line."""
    parser = argparse.ArgumentParser(
        prog="python -m SRToolkit.experiments",
        description="Command line for running a saved experiment grid.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # ---- run_job ----
    p_run = subparsers.add_parser(
        "run_job",
        help="Run one job of the grid (resumes an unfinished one).",
    )
    p_run.add_argument("--grid", required=True, metavar="PATH", help="Path to the grid.json file.")
    p_run.add_argument("--dataset", required=True, metavar="NAME", help="Dataset name within the grid.")
    p_run.add_argument("--approach", required=True, metavar="NAME", help="Approach name within the grid.")
    p_run.add_argument("--seed", required=True, type=int, metavar="N", help="Seed of the job; one of the grid's seeds.")
    p_run.add_argument(
        "--noise",
        type=float,
        default=0.0,
        metavar="LEVEL",
        help="Noise level of the job; one of the grid's (default: 0, no noise).",
    )
    p_run.add_argument(
        "--noise-kind",
        default="gaussian",
        metavar="KIND",
        help='Noise kind of the job; one of the grid\'s (default: "gaussian"; unused without --noise).',
    )
    p_run.add_argument("--rerun", action="store_true", help="Delete the job's result and checkpoint and run it afresh.")
    p_run.set_defaults(func=_cmd_run_job)

    # ---- adapt ----
    p_adapt = subparsers.add_parser(
        "adapt",
        help='Pre-adapt "once"-scoped approaches: every missing adapted state, or those of one --dataset/--approach pair.',
    )
    p_adapt.add_argument("--grid", required=True, metavar="PATH", help="Path to the grid.json file.")
    p_adapt.add_argument("--dataset", metavar="NAME", help="Adapt only this dataset (requires --approach).")
    p_adapt.add_argument("--approach", metavar="NAME", help="Adapt only this approach (requires --dataset).")
    p_adapt.add_argument(
        "--force",
        action="store_true",
        help="Re-adapt and overwrite even if the state file exists (single --dataset/--approach pair only).",
    )
    p_adapt.add_argument(
        "--seed",
        type=int,
        metavar="N",
        help="Adapt only the state of this seed (single --dataset/--approach pair only; default: all its states).",
    )
    p_adapt.set_defaults(func=_cmd_adapt)

    # ---- commands ----
    p_cmds = subparsers.add_parser(
        "commands",
        help="Write a file of run_job lines, one per selected job (default: those not done or running).",
    )
    p_cmds.add_argument("--grid", required=True, metavar="PATH", help="Path to the grid.json file.")
    p_cmds.add_argument(
        "--out",
        required=True,
        metavar="PATH",
        help="Path of the commands file; a prepare_<name> file may be written next to it.",
    )
    p_cmds.add_argument(
        "--python",
        default="python",
        metavar="EXECUTABLE",
        help='Python executable to use in commands (default: "python").',
    )
    _add_filters(p_cmds, ["remaining"])
    p_cmds.add_argument(
        "--rerun",
        action="store_true",
        help="Add --rerun to the lines of done jobs, so they run afresh (default: those lines do nothing).",
    )
    p_cmds.set_defaults(func=_cmd_commands)

    # ---- progress ----
    p_prog = subparsers.add_parser(
        "progress",
        help="Print a summary and a table of the jobs' progress, then the jobs in --state.",
    )
    p_prog.add_argument("--grid", required=True, metavar="PATH", help="Path to the grid.json file.")
    _add_filters(p_prog, ["running", "unfinished"])
    p_prog.add_argument(
        "--by",
        default="approach",
        choices=["approach", "dataset", "noise", "none"],
        help="The axis in the table's columns, or none for one row per combination (default: approach).",
    )
    p_prog.set_defaults(func=_cmd_progress)

    args = parser.parse_args()
    if args.subcommand == "adapt":
        if (args.dataset is None) != (args.approach is None):
            p_adapt.error("--dataset and --approach must be given together (or neither)")
        if args.force and args.dataset is None:
            p_adapt.error("--force requires --dataset and --approach (it only applies to a single pair)")
        if args.seed is not None and args.dataset is None:
            p_adapt.error("--seed requires --dataset and --approach (it only applies to a single pair)")
    args.func(args)


if __name__ == "__main__":
    main()
