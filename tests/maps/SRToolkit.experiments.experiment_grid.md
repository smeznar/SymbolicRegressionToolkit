# SRToolkit.experiments.experiment_grid

Tests: `tests/experiments/test_experiment_grid.py`

The command-line interface (`SRToolkit.experiments.__main__`) is tested in `tests/experiments/test_main.py`.

Not tested anywhere, on purpose: the exact wording of messages (tests match the key words a user needs);
the `stacklevel` of warnings; the indentation of `grid.json`;
`already_compacted` in `extend` (only saves time).

## AdaptedState

**Behaviour**
- Selects runs by approach, dataset and seed, each one value, a list or None (all); a dict of its
  fields works too. A run gets the path and the state's first seed, or neither. → `states_select_runs`
- One path can be in several entries; the first one gives the seed. → `states_select_runs[two-entries-one-path]`
- A missing state adapts with its first seed, on its first dataset; a job or adapt_one on its own
  dataset. → `shared_state_dataset_and_seed`

**Edge cases**
- Seeds outside the grid are ignored, also as the first seed. → `states_select_runs[listed-order]`

**Raises**
- ValueError: two states for the same run.
  → `invalid_adapted_states_raise[all-and-one]`, `invalid_adapted_states_raise[one-common-dataset]`
- TypeError: neither an AdaptedState nor a dict of its fields; the {approach: {dataset: path}} form of 2.0.
  → `invalid_adapted_states_raise`

**Regressions**
- Dataset or Approach objects instead of names were accepted and matched no run. → `invalid_adapted_states_raise[dataset-object]`, `invalid_adapted_states_raise[approach-object]`


## ExperimentInfo, ExperimentInfo.to_dict, ExperimentInfo.from_dict

**Behaviour**
- to_dict is JSON-safe and from_dict rebuilds an equal info, noise fields and adaptation_seed included. → `info_from_dict[json-round-trip]`

**Edge cases**
- A dict with only seed and result_path gets the documented defaults (no noise, gaussian).
  → `info_from_dict[missing-defaults]`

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
- Saves the refitted result Dataset.evaluate_approach returns, full or compact. → `run_saves_same_result_as_evaluate_approach`
- Callback events carry the job's names, limits, seed and experiment id. → `run_events_describe_the_job`
- A budget on steps with an own search raises before a checkpoint is written. → `step_budget_needs_the_step_interface`
- Adapts per adaptation_scope; "once" reuses a state path. → `run_adapts_as_scope_says`
- Adapts with the job's seed; adaptation_seed replaces it for "once". → `run_adapts_with_seed`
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
- With noise, the train y gets noise seeded by the job's seed (RMSE of a fixed expression by hand);
  the result keeps the dataset's name and records the noise. → `noisy_job_data_and_results`
- With noise, the test split stays clean. → `saved_result_has_test_score[noisy]`

**Guarantees**
- A failing rerun changes no file and searches nothing (locked, compact top_k < 1, failing setup).
  → `failed_rerun_changes_no_file`
- An error while saving the result keeps the checkpoint. → `failed_result_save_keeps_checkpoint`

**Raises**
- RuntimeError: another process runs the job. → `failed_rerun_changes_no_file[locked]`
- ValueError: compact results with top_k below 1, before anything changes. → `failed_rerun_changes_no_file[compact-top_k-0]`
- ValueError: a refit or holdout of all models without keep_all_models, before the search. → `scope_all_needs_all_models`
- The same for a finished checkpoint, which is kept. → `scope_all_keeps_a_finished_checkpoint`
- ValueError: the checkpoint is of other limits, seed or data; it is kept. → `run_checkpoint_of_other_settings_raises`
- ValueError: a finished checkpoint of another ranking; it is kept (regression). → `finished_checkpoint_of_other_ranking_raises`

**Edge cases**
- A search that raises does not call on_experiment_end; its lock file stays. (decided)
  → `unfinished_run_keeps_checkpoint_and_lock_file[search-raises]`
- A finished checkpoint without a result is refitted into the result and runs nothing. (decided)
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
- Without a saved state, extend adapts with the seed run used. → `extend_adapts_with_adaptation_seed`
- extend runs on the dataset with the job's noise. → `extend_continues_run_to_new_budget[noisy]`

**Raises**
- ValueError: no checkpoint (never started, or done without keep_checkpoint). → `extend_without_checkpoint_or_while_locked_raises`
- RuntimeError: another process holds the lock. → `extend_without_checkpoint_or_while_locked_raises[locked]`

**Not tested, on purpose**
- extend with no limits (None keeps the old limits, as Dataset.extend_run). (decided: covered by extend_run)
- extend while another process finishes the job. (decided: same locking as run)

## ExperimentGrid

**Behaviour**
- Datasets, benchmarks and approaches may be single objects or lists. → `grid_accepts_single_list_or_benchmark`
- Documented defaults: seeds from 0, top_k 100, no checkpoint, 300 s snapshots, only the best models. → `grid_defaults`
- A relative state path is made absolute. → `grid_relative_paths_are_made_absolute[adapted_states]`
- Noise conditions: level 0 once, then every kind with every other level; noise_kinds None is
  gaussian; noise_levels / noise_kinds are normalised (floats, no duplicates, in order).
  → `noise_conditions_jobs_and_paths`
- All noise conditions of a dataset share its adapted state; one adapt line. → `noise_conditions_share_adapted_state`
- Adding noise levels to a clean grid keeps its done results. → `adding_noise_levels_keeps_finished_results`

**Edge cases**
- With only level 0, any dataset is accepted (BED ranking, already noisy). → `level_zero_accepts_any_dataset`

**Raises**
- ValueError / TypeError: compact top_k below 1, bad snapshot_interval, duplicate names, wrong dataset
  type, num_experiments below 1, a refit or holdout of all models without keep_all_models. → `grid_invalid_arguments_raise`
- ValueError: empty, negative or infinite level, empty or unknown kind (also unused at level 0), a level
  above 0 for a dataset whose ranking does not use y or that already has noise. → `noise_invalid_raises`
- TypeError: a level that is not a real number (a string; bool, decided). → `noise_invalid_raises[string-level]`, `noise_invalid_raises[bool]`

**Regressions**
- A relative results_dir was not made absolute. → `grid_relative_paths_are_made_absolute[results_dir]`
- A wrong dataset type raised ValueError, not TypeError; num_experiments below 1 was accepted.
  → `grid_invalid_arguments_raise[wrong-type]`, `grid_invalid_arguments_raise[num_experiments-0]`
- noise_kinds=[] silently became ["gaussian"]. → `noise_invalid_raises[kinds-empty]`

## ExperimentGrid.add_approach, ExperimentGrid.add_dataset

**Behaviour**
- Extend a grid, also one loaded with from_dict; a Benchmark adds its datasets. → `add_extends_a_loaded_grid`

**Raises**
- ValueError: duplicate name, unknown adaptation_scope. → `add_invalid_raises`
- ValueError from one dataset of a benchmark: none of it is added. → `add_benchmark_adds_nothing_if_one_raises`
- ValueError: in a grid with a level above 0, a dataset whose ranking does not use y or that already
  has noise; nothing is added. → `add_dataset_to_noisy_grid_checks_noise`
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
- Adapts all the pair's states, or that of one seed, each with its first seed. → `adapt_one_adapts_the_states_of_the_seeds`
- A non-"once" approach, or a pair without a state path, is a no-op. → `adapt_one_does_nothing_for_unlisted_or_non_once`

**Raises**
- KeyError: unknown approach or dataset name. → `adapt_one_unknown_name_raises`
- ValueError: a seed outside the grid. → `adapt_one_unknown_seed_raises`

**Regressions**
- An unknown approach raised ValueError; an unknown dataset was ignored for a no-op pair.
  → `adapt_one_unknown_name_raises[unknown-approach]`, `adapt_one_unknown_name_raises[unknown-dataset]`

## ExperimentGrid.adapt_if_missing

**Behaviour**
- Each state is adapted on its own first dataset, not on that of the pair's other states. → `adapt_if_missing_adapts_each_state_on_its_first_dataset`
- No symbol library warning for states of single datasets, also with dataset configs before format 4. → `states_of_single_datasets_do_not_warn`
- Adapts only the pairs whose state is missing, with no warning for distinct paths. → `adapt_if_missing_adapts_only_missing_pairs`
- A shared state adapts on its first dataset with its first seed.
  → `shared_state_adapts_on_first_dataset`, `shared_state_dataset_and_seed[adapt_if_missing]`
- Warns only if datasets that share a state have different symbol libraries. → `shared_state_adapts_on_first_dataset`
- Warns once if no run uses any state; some unused ones are silent. → `warns_if_no_state_is_used`

**Raises**
- ValueError: a state for an approach or dataset not in the grid.
  → `state_for_unknown_name_raises[adapt_if_missing-approach]`, `state_for_unknown_name_raises[adapt_if_missing-dataset]`

## ExperimentGrid.build_job

**Behaviour**
- Places the result under results_dir/dataset/approach and passes the grid's settings and callbacks. → `build_job_paths_and_settings`
- With noise, the folder is {dataset}_{kind}{repr(float(level))}. → `noise_conditions_jobs_and_paths`, `noise_level_type_does_not_change_folder`

**Edge cases**
- At level 0 any kind is accepted, even one not in the grid; the job is clean. (decided)
  → `level_zero_ignores_the_kind`

**Raises**
- KeyError: unknown dataset or approach name. → `build_job_unknown_name_raises`
- ValueError: a seed outside initial_seed .. initial_seed + num_experiments - 1. → `build_job_seed_outside_grid_raises`
- ValueError: a noise level or kind (above level 0) the grid does not have. → `noise_outside_grid_raises`

**Regressions**
- An unknown approach raised ValueError; a seed outside the grid was accepted.
  → `build_job_unknown_name_raises[approach]`, `build_job_seed_outside_grid_raises`
- An int or numpy level equal to a grid level used another folder (`1`, `np.float64(1.0)`).
  → `noise_level_type_does_not_change_folder`

## ExperimentGrid.jobs

**Behaviour**
- Lists every job by approach, dataset, noise condition, seed. → `jobs_covers_cross_product_in_order`
- Noise conditions: none first, then each kind with each level, in the grid's order.
  → `jobs_covers_cross_product_in_order[kind-then-level-in-grid-order]`
- state keeps jobs in the named states; "unfinished" and "remaining" expand; a list combines. → `jobs_filters_by_state`
- dataset / approach / seed / noise take a value or a list; noise=0 selects the clean jobs. → `jobs_filters_by_axis`
- noise_kind keeps the jobs without noise. → `jobs_filters_by_axis[kind-keeps-clean]`
- dataset takes whole names and those progress shows; a short name of two datasets raises.
  → `jobs_takes_short_dataset_names`
- Covers every noise condition. → `noise_conditions_jobs_and_paths`
- Neither adapts nor loads data. → `data_is_cached_unless_disabled[jobs]`

**Guarantees**
- Overlapping states (a state and a group holding it) list each job once.
  → `jobs_filters_by_state[overlapping-states]`

**Edge cases**
- An empty list selects no job. → `empty_filter_selects_no_job`

**Raises**
- ValueError: an unknown state, or a name, seed, level or kind not in the grid, naming the argument.
  → `jobs_rejects_unknown_filter_values`

**Not tested, on purpose**
- noise=0 or noise_kind in a grid without that condition raises, not selects nothing. (decided: keep;
  covered by the not-in-the-grid rule)

**Regressions**
- A seed equal to a grid seed but of another type (7.0) gave the path exp_7.0.json; a repeated value selected a job
  twice. → `jobs_uses_the_grids_values_once`

## ExperimentGrid.save_commands

**Behaviour**
- One run_job line per given job (default: remaining ones); --rerun on done ones only with rerun.
  → `save_commands_writes_one_line_per_job`
- Only missing "once" states go to the prepare file as adapt lines; a missing parent directory is created.
  → `save_commands_writes_prepare_file`
- Only states that a written job which will run needs, with its --seed. → `prepare_file_has_only_states_the_jobs_need`
- A shared state's line names its first run, even if only another one is written.
  → `prepare_line_names_first_run_of_shared_state`
- Warns about adapted states as adapt_if_missing does.
  → `shared_state_adapts_on_first_dataset`, `warns_if_no_state_is_used`
- No state to create: no prepare file, returns None. → `save_commands_without_pending_adaptation_has_no_prepare`
- Caches the data unless materialize_data=False. → `data_is_cached_unless_disabled[save_commands]`, `data_is_cached_unless_disabled[save_commands-disabled]`
- Noisy jobs' lines carry --noise LEVEL --noise-kind KIND, clean ones neither. → `noise_commands_and_progress`

**Edge cases**
- jobs=[] writes only the comment header. (decided) → `save_commands_writes_one_line_per_job[empty-jobs]`

**Regressions**
- A generator of jobs wrote no commands. → `save_commands_takes_a_generator`
- A job that finished while the commands were written gets no --rerun line without rerun.
  → `save_commands_skipping_done_jobs_never_reruns`

## ExperimentGrid.progress

**Behaviour**
- Prints the summary (zero counts left out, done always), an aligned table with ▸/✗ markers, then the jobs
  in `state` with evaluations, best error and wall time from their checkpoints. → `progress_prints_summary_table_and_jobs`
- state=None lists every selected job, [] none; summary and table unchanged.
  → `progress_prints_summary_table_and_jobs[state-none-lists-all]`, `progress_prints_summary_table_and_jobs[state-empty-lists-none]`
- A running job's line shows calls/budget from its checkpoint. → `progress_prints_summary_table_and_jobs[running-with-checkpoint]`
- Besides the calls a job shows the limit it is closest to reaching. → `progress_shows_the_closest_limit`
- A cell counts all its finished seeds; noise_kind leaves out the other kinds. → `progress_counts_seeds_and_filters_noise_kind`
- by="dataset" puts datasets in columns; filters narrow summary and table. → `progress_prints_summary_table_and_jobs[filtered-by-dataset]`
- With several noise conditions: a noise axis, "N noise conditions", noise labels in the list, a Total row.
  → `noise_commands_and_progress`
- by="noise" puts the noise conditions in columns, dataset and approach in rows. → `noise_commands_and_progress`
- Dataset names without the data hash, unless two would be the same (decided by the whole grid, not the filter).
  → `progress_shortens_dataset_names`

**Edge cases**
- No job selected: prints only "No jobs selected.". (decided) → `empty_filter_selects_no_job`
- A checkpoint that cannot be read gives a line without details. (decided) → `progress_unreadable_checkpoint_shows_no_details`
- Wall time as Ns, MmSSs, HhMMm. (decided) → `progress_wall_time_formats`
- by=None, or a table wider than the terminal: one row per combination of all axes, one Progress column.
  → `progress_long_table`

**Raises**
- ValueError: an unknown by or state, or a value not in the grid. → `progress_rejects_invalid_arguments`

**Not tested, on purpose**
- A listed job whose checkpoint has no model yet shows no "best". (decided: hard to reach through the API)
- The noise axis follows the grid, not the filters. (decided: stated in the docstring; no dedicated test)

**Regressions**
- A listed job whose checkpoint was deleted after its status was read (it finished) crashed progress with
  FileNotFoundError; it gets no details. → `progress_listed_job_without_checkpoint`

## ExperimentGrid.load_results

**Behaviour**
- Merges the done results of a dataset and approach; empty if none is done. → `load_results_merges_done_experiments`
- Warns for each approach whose runs were scored on different test splits. → `load_results_warns_on_different_test_data`
- Loads one noise condition only, also for an int or numpy level. → `noisy_job_data_and_results`, `noise_level_type_does_not_change_folder`

**Raises**
- KeyError: unknown dataset or approach name. → `load_results_unknown_name_raises`
- ValueError: a noise condition the grid does not have. → `noise_outside_grid_raises`

**Regressions**
- Results of another ranking under the same name were loaded as the grid's, and its jobs skipped as done; without a record (2.0) they still are. → `load_results_of_other_ranking_raises`
- Results of a custom ranking could not be loaded without its class. → `load_results_without_the_ranking_class`
- An unknown name returned empty Results. → `load_results_unknown_name_raises`

## ExperimentGrid.to_dict

**Behaviour**
- The recipe is JSON-safe, holds no local paths and carries the callbacks and job flags. → `recipe_round_trip_rebuilds_same_jobs`
- grid.json keeps the noise axes. → `noise_round_trips_grid_json`

**Regressions**
- Recipes have format 3: SRToolkit 2.0 cannot read their states and must refuse them. → `grid_format_is_refused_by_2_0`

## ExperimentGrid.from_dict

**Behaviour**
- Rebuilds a grid with the same jobs. → `recipe_round_trip_rebuilds_same_jobs`
- From a grid.json, results_dir and states default to the file's folder and recorded states; given
  relative paths are made absolute. → `from_dict_path_defaults_and_overrides`

**Edge cases**
- A recipe without the newer flags loads all models, no checkpoint, 300 s snapshots. (decided) → `from_dict_old_recipe_defaults`
- A recipe without noise_levels / noise_kinds loads as no noise. (decided) → `noise_round_trips_grid_json`
- An unimportable class, unresolvable bundle or newer srtk_version warns and still loads. (decided)
  → `from_dict_warns_but_loads`
- One warning lists each unimportable class once. (decided) → `from_dict_warning_lists_each_missing_class_once`
- A dotless built-in alias in a *_class key is not reported as unimportable. → `from_dict_builtin_alias_not_warned`
- A grid.json of 2.0 with {approach: {dataset: path}} keeps its states; as an argument, TypeError. → `from_dict_reads_adapted_states_of_2_0`
- A grid of 2.0 with a TimeLimitCallback loads without a warning, as a time budget. → `from_dict_converts_time_limit_callback`

**Raises**
- ValueError: no results_dir for a dict, a zip path, not a recipe, bad format_version, compact top_k
  below 1, bad snapshot_interval, num_experiments below 1, a missing key. → `from_dict_invalid_raises`
- ValueError / TypeError: invalid noise axes, as for ExperimentGrid. → `noise_invalid_raises[recipe-empty-kinds]`, `noise_invalid_raises[recipe-string-level]`

**Regressions**
- States of 2.0 for names not in the grid made save_commands raise; they are dropped. → `old_states_for_other_names_are_dropped`
- num_experiments below 1 was accepted. → `from_dict_invalid_raises[num_experiments-0]`
- A recipe missing a required key raised a bare KeyError. → `from_dict_invalid_raises[missing-key]`

**Not tested, on purpose**
- A missing or unparseable srtk_version loads silently. (decided)

## ExperimentGrid.save

**Behaviour**
- Writes results_dir/grid.json, replacing an old one; from_dict reloads it. → `save_writes_grid_json_for_from_dict`

**Regressions**
- A failed save destroyed the earlier grid.json. → `failed_save_keeps_the_old_grid_json`
- The method was called `checkpoint`, a word the module uses for a job's .sqlite file. → `save_writes_grid_json_for_from_dict`

## ExperimentJob.__repr__, ExperimentGrid.__repr__

**Not tested, on purpose**
- The text of the representation, also its noise part. (decided: no `__repr__` test)
