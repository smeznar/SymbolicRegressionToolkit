# SRToolkit.experiments.__main__

Tests: `tests/experiments/test_main.py`

Most tests call `main()` in-process with a patched `sys.argv`; the two subprocess tests are marked `slow`.
Not tested anywhere, on purpose: the wording of messages and of `--help` (tests match the key words a user
needs); what the four subcommands do beyond the CLI (tested in `tests/experiments/test_experiment_grid.py`).

## main

**Behaviour**
- `python -m SRToolkit.experiments run_job` runs one job and saves its result. → `python_m_runs_job`
- run_job resumes an interrupted job from its checkpoint. → `run_job_resumes_interrupted_job`
- run_job: running elsewhere exits 1; done prints "Already done", exits 0. → `run_job_running_or_done`
- run_job --rerun runs a done job afresh. → `run_job_rerun`
- Ctrl-C or SIGTERM prints the checkpoint path and exits 130. → `run_job_interrupted_exits_130`
- A crashing search propagates and keeps its checkpoint. → `run_job_crash_propagates_and_keeps_checkpoint`
- Unknown names or seeds, a noise condition not in the grid and an invalid grid raise, writing
  nothing. → `other_errors_propagate`
- An uncaught error ends in a traceback and exit status 1. → `uncaught_error_exits_1_with_traceback`
- adapt without a pair fills every missing state, and only those. → `adapt_all_missing_pairs`
- adapt with a pair adapts it alone; only --force overwrites its state. → `adapt_one_pair`
- adapt with --seed adapts only the state of that seed. → `adapt_one_seed`
- adapt skips a pair whose approach does not adapt once. → `adapt_skips_pair_not_adapting_once`
- commands writes one line per selected job (default: not done or running); --state / --seed filter; --rerun
  marks done ones. → `commands_lists_selected_jobs`
- commands writes prepare_<out> and a message naming it only when needed. → `commands_writes_prepare_file`
- commands fetches every dataset into the cache first. → `commands_fetches_datasets_into_cache`
- progress prints what grid.progress prints, with the same filters and --by (`none`: by=None). → `progress_prints_grid_progress`

**Guarantees**
- Each line written by commands is a run_job call that runs its job. → `commands_line_runs_its_job`
- A noisy job's line carries --noise / --noise-kind and runs that job. → `commands_line_runs_noisy_job`

**Edge cases**
- Ctrl-C before the search started exits 130 and names no checkpoint. → `run_job_interrupted_before_search_exits_130`

**Raises**
- SystemExit(2): a bad command line (no or unknown subcommand, a missing option, a non-integer
  seed, a non-number noise level, an unknown --state or --by choice). → `invalid_command_line_exits_2`
- ValueError: a --dataset, --approach, --seed, --noise or --noise-kind value not in the grid, in commands
  and progress (each option reaches the grid). → `filters_reach_the_grid`
- SystemExit(2): adapt with --force or --seed without a pair, or only one of --dataset / --approach; the
  message goes to stderr. → `adapt_usage_errors`

**Regressions**
- adapt's usage errors exited with status 1 (`SystemExit(msg)`), not 2 like argparse's. → `adapt_usage_errors`

**Not tested, on purpose**
- A job finishing in another process between the status check and the run ends in a traceback
  (decided: needs mocking SRToolkit classes).
- Status messages go to stdout, usage errors to stderr (decided; covered in part by `adapt_usage_errors`).
- commands re-saves grid.json to the results directory inside the file, not to --grid (decided: only
  differs for a moved folder).
- The "Finished adapting" and "Saved result" messages (wording).
