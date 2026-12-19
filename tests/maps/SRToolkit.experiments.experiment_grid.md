# SRToolkit.experiments.experiment_grid

Tests: `tests/experiments/test_experiment_grid.py`

The command-line interface (`SRToolkit.experiments.__main__`) is tested in `tests/experiments/test_main.py`.

Not tested anywhere, on purpose: the exact wording of messages (tests match the key words a user needs);
the `stacklevel` of warnings; the column padding of `progress`; the indentation of `grid.json`;
`already_compacted` in `extend` (only saves time).

## ExperimentInfo, ExperimentInfo.to_dict, ExperimentInfo.from_dict

**Behaviour**
- to_dict is JSON-safe and from_dict rebuilds an equal info. → `info_from_dict[json-round-trip]`

**Edge cases**
- A dict with only seed and result_path gets the documented defaults. → `info_from_dict[missing-defaults]`

**Not tested, on purpose**
- An unknown extra field raises TypeError. (decided: leave)

## ExperimentJob

**Behaviour**
- Dataset, approach and info may be objects, dicts or JSON paths. → `job_accepts_object_dict_or_json_path`
- A .json result_path, or a directory, gives the result and checkpoint paths. → `job_result_and_checkpoint_paths`
- Callbacks in any form run, each on fresh instances. → `job_callbacks_in_any_form_get_fresh_instances`

**Raises**
- ValueError: a result_path that is neither .json nor a directory, naming result_path. → `job_invalid_result_path_raises`

**Regressions**
- A new directory ending in a separator was not taken as a directory; the error did not name
  result_path. → `job_result_and_checkpoint_paths[new-dir-with-separator]`, `job_invalid_result_path_raises`

**Not tested, on purpose**
- A dataset or approach dict without a name raises KeyError (decided; the "unnamed" / "unknown"
  fallback was removed).

## ExperimentJob.status

**Behaviour**
- Status is the first state that applies: done, running, interrupted, crashed, not started; a result
  wins over a held lock; the latest attempt counts. → `status_from_files`
- Where files cannot be locked, a running job is never "running". → `status_without_locking_is_never_running`

**Guarantees**
- Reading the status creates no lock file. → `status_from_files`
- The lock of a killed process is free: its job shows as crashed and runs again. → `lock_of_a_killed_process_is_free`
- Reading the status of an unfinished job changes no file. → `status_read_changes_no_file`

**Regressions**
- Status inside the running process does not flock the lock file (on NFS that released the run's lock).
  → `status_during_the_run_does_not_lock`
- Reading the status left r.sqlite-wal and r.sqlite-shm behind. → `status_read_changes_no_file`

## ExperimentJob.run

**Behaviour**
- Saves what Dataset.evaluate_approach returns, full or compact. → `run_saves_same_result_as_evaluate_approach`
- Callback events carry the job's names, limits, seed and experiment id. → `run_events_describe_the_job`
- Adapts per adaptation_scope; "once" reuses a state path. → `run_adapts_as_scope_says`
- An "experiment" job adapts on the dataset's X, knowledge and constraints. → `run_adapts_on_the_dataset_task`
- The job's lock is held while it adapts and searches. → `lock_is_held_during_adaptation_and_search`
- A done job does nothing, even while locked. → `run_done_job_does_nothing`
- rerun runs a done or interrupted job from the start. → `rerun_runs_afresh`
- An interrupted job reports its end and resumes on the next run. → `resume_after_interrupt_equals_uninterrupted_run`
- An approach that cannot continue from a snapshot restarts with a UserWarning. → `unresumable_job_restarts_with_warning`
- A stopped run keeps checkpoint and lock file and saves no result. → `unfinished_run_keeps_checkpoint_and_lock_file`
- keep_checkpoint keeps one compacted file that the result refers to. → `kept_checkpoint_is_referenced_by_result`
- The saved result carries the test-split score (also from a finished checkpoint);
  the dataset dict's holdout section applies. → `saved_result_has_test_score`

**Guarantees**
- A failing rerun changes no file and searches nothing (locked, compact top_k < 1, failing setup).
  → `failed_rerun_changes_no_file`
- An error while saving the result keeps the checkpoint. → `failed_result_save_keeps_checkpoint`

**Raises**
- RuntimeError: another process runs the job. → `failed_rerun_changes_no_file[locked]`
- ValueError: compact results with top_k below 1, before anything changes. → `failed_rerun_changes_no_file[compact-top_k-0]`
- ValueError: the checkpoint is of other limits, seed or data; it is kept. → `run_checkpoint_of_other_settings_raises`

**Edge cases**
- A search that raises does not call on_experiment_end; its lock file stays. (decided)
  → `unfinished_run_keeps_checkpoint_and_lock_file[search-raises]`
- A finished checkpoint without a result gives the result and runs nothing. (decided)
  → `finished_checkpoint_gives_result_without_running`
- Another process finished the job while this one took the lock: run skips, rerun raises. (decided)
  → `job_finished_while_taking_the_lock`
- A rerun whose adaptation fails keeps the old result. (decided) → `failed_rerun_changes_no_file[failing-setup]`

## ExperimentJob.extend

**Behaviour**
- Continues a done or interrupted job to new limits, replaces its result, keeps the checkpoint
  compacted, without the job's callbacks. → `extend_continues_run_to_new_budget`
- A done job keeps its result until the extension finishes. → `interrupted_extension_keeps_done_result`
- run and extend use the saved "once" state and the snapshot interval. → `extend_uses_adapted_state_and_snapshot_interval`

**Raises**
- ValueError: no checkpoint (never started, or done without keep_checkpoint). → `extend_without_checkpoint_or_while_locked_raises`
- RuntimeError: another process holds the lock. → `extend_without_checkpoint_or_while_locked_raises[locked]`

**Not tested, on purpose**
- extend with no limits (None keeps the old limits, as Dataset.extend_run). (decided: covered by extend_run)
- extend while another process finishes the job. (decided: same locking as run)

## ExperimentGrid

**Behaviour**
- Datasets, benchmarks and approaches may be single objects or lists. → `grid_accepts_single_list_or_benchmark`
- Documented defaults: seeds from 0, top_k 20, no checkpoint, 300 s snapshots, all models. → `grid_defaults`
- A relative state path is made absolute. → `grid_relative_paths_are_made_absolute[adapted_states]`

**Raises**
- ValueError / TypeError: compact top_k below 1, bad snapshot_interval, duplicate names, wrong dataset
  type, num_experiments below 1. → `grid_invalid_arguments_raise`

**Regressions**
- A relative results_dir was not made absolute. → `grid_relative_paths_are_made_absolute[results_dir]`
- A wrong dataset type raised ValueError, not TypeError; num_experiments below 1 was accepted.
  → `grid_invalid_arguments_raise[wrong-type]`, `grid_invalid_arguments_raise[num_experiments-0]`

## ExperimentGrid.add_approach, ExperimentGrid.add_dataset

**Behaviour**
- Extend a grid, also one loaded with from_dict; a Benchmark adds its datasets. → `add_extends_a_loaded_grid`

**Raises**
- ValueError: duplicate name, unknown adaptation_scope. → `add_invalid_raises`
- ValueError from one dataset of a benchmark: none of it is added. → `add_benchmark_adds_nothing_if_one_raises`
- TypeError: wrong dataset type. → `add_invalid_raises[wrong-type]`

**Not tested, on purpose**
- Adding does not update grid.json (only save / save_commands write it). (decided: documented)

## ExperimentGrid.materialize_data

**Behaviour**
- Puts each dataset's data in the cache. → `data_is_cached_unless_disabled[materialize_data]`

**Raises**
- FileNotFoundError: a dataset with no data_source and no cached data. → `materialize_data_without_source_or_cache_raises`

## ExperimentGrid.adapt_one

**Behaviour**
- Adapts and saves a missing state; an existing one is overwritten only with force. → `adapt_one_adapts_and_saves_state`
- A non-"once" approach, or a pair without a state path, is a no-op. → `adapt_one_does_nothing_for_unlisted_or_non_once`

**Raises**
- KeyError: unknown approach or dataset name. → `adapt_one_unknown_name_raises`

**Regressions**
- An unknown approach raised ValueError; an unknown dataset was ignored for a no-op pair.
  → `adapt_one_unknown_name_raises[unknown-approach]`, `adapt_one_unknown_name_raises[unknown-dataset]`

## ExperimentGrid.adapt_if_missing

**Behaviour**
- Adapts only the pairs whose state is missing, with no warning for distinct paths. → `adapt_if_missing_adapts_only_missing_pairs`
- A state path shared by datasets adapts on the first dataset, warns, and later pairs still adapt.
  → `shared_state_path_adapts_once_with_warning`

## ExperimentGrid.build_job

**Behaviour**
- Places the result under results_dir/dataset/approach and passes the grid's settings and callbacks. → `build_job_paths_and_settings`

**Raises**
- KeyError: unknown dataset or approach name. → `build_job_unknown_name_raises`
- ValueError: a seed outside initial_seed .. initial_seed + num_experiments - 1. → `build_job_seed_outside_grid_raises`

**Regressions**
- An unknown approach raised ValueError; a seed outside the grid was accepted.
  → `build_job_unknown_name_raises[approach]`, `build_job_seed_outside_grid_raises`

## ExperimentGrid.create_jobs

**Behaviour**
- Lists every (approach, dataset, seed) triple in that order. → `create_jobs_covers_cross_product_in_order`
- skip_completed leaves out done and running jobs only. → `create_jobs_skips_done_and_running`

## ExperimentGrid.save_commands

**Behaviour**
- One run_job line per job; --rerun on done ones when not skipped; a header-only file if all are skipped. → `save_commands_writes_one_line_per_job`
- Only missing "once" states go to the prepare file as adapt lines; a missing parent directory is created.
  → `save_commands_writes_prepare_file`
- No state to create: no prepare file, returns None. → `save_commands_without_pending_adaptation_has_no_prepare`
- Caches the data unless materialize_data=False. → `data_is_cached_unless_disabled[save_commands]`, `data_is_cached_unless_disabled[save_commands-disabled]`

**Regressions**
- A job that finished while the commands were written gets no --rerun line when done jobs are skipped.
  → `save_commands_skipping_done_jobs_never_reruns`

## ExperimentGrid.progress

**Behaviour**
- Prints an aligned done/total table with right-aligned counts, then the unfinished jobs. → `progress_prints_table_and_unfinished_jobs`

**Not tested, on purpose**
- Unfinished jobs are listed dataset first. (decided: leave)

## ExperimentGrid.load_results

**Behaviour**
- Merges the done results of a dataset and approach; empty if none is done. → `load_results_merges_done_experiments`

**Raises**
- KeyError: unknown dataset or approach name. → `load_results_unknown_name_raises`

**Regressions**
- An unknown name returned empty Results. → `load_results_unknown_name_raises`

## ExperimentGrid.to_dict

**Behaviour**
- The recipe is JSON-safe, holds no local paths and carries the callbacks and job flags. → `recipe_round_trip_rebuilds_same_jobs`

## ExperimentGrid.from_dict

**Behaviour**
- Rebuilds a grid with the same jobs. → `recipe_round_trip_rebuilds_same_jobs`
- From a grid.json, results_dir and states default to the file's folder and recorded states; given
  relative paths are made absolute. → `from_dict_path_defaults_and_overrides`

**Edge cases**
- A recipe without the newer flags loads their defaults. (decided) → `from_dict_old_recipe_defaults`
- An unimportable class, unresolvable bundle or newer srtk_version warns and still loads. (decided)
  → `from_dict_warns_but_loads`
- One warning lists each unimportable class once. (decided) → `from_dict_warning_lists_each_missing_class_once`
- A dotless built-in alias in a *_class key is not reported as unimportable. → `from_dict_builtin_alias_not_warned`

**Raises**
- ValueError: no results_dir for a dict, a zip path, not a recipe, bad format_version, compact top_k
  below 1, bad snapshot_interval, num_experiments below 1, a missing key. → `from_dict_invalid_raises`

**Regressions**
- num_experiments below 1 was accepted. → `from_dict_invalid_raises[num_experiments-0]`
- A recipe missing a required key raised a bare KeyError. → `from_dict_invalid_raises[missing-key]`

**Not tested, on purpose**
- A missing or unparseable srtk_version loads silently. (decided)

## ExperimentGrid.save

**Behaviour**
- Writes results_dir/grid.json, replacing an old one; from_dict reloads it. → `save_writes_grid_json_for_from_dict`

**Regressions**
- The method was called `checkpoint`, a word the module uses for a job's .sqlite file. → `save_writes_grid_json_for_from_dict`

## ExperimentJob.__repr__, ExperimentGrid.__repr__

**Not tested, on purpose**
- The text of the representation. (decided: no `__repr__` test)
