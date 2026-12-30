# SRToolkit.dataset.dataset

Tests: `tests/test_dataset.py`

Not tested anywhere, on purpose: message wording (decided: loose `match=` on the argument name; the exact
text is not pinned), the order of `required_constraints` (decided: not promised, compared as a multiset),
the verbose line when an experiment is read from a checkpoint (decided: no test), the objective being the
same across run seeds (covered by `create_evaluator_ranking_seed_rule` and the ranking / estimator seed
tests in test_ranking.py and test_parameter_estimator.py), BED point selection (test_ranking.py).

## Dataset, Dataset.background_knowledge, Dataset.symbol_library, Dataset.samplers, Dataset.constant_bounds, Dataset.default_constant, Dataset.required_constraints, Dataset.ground_truth_constants, Dataset.original_equation, Dataset.budget, Dataset.max_evaluations

**Behaviour**
- X, y and the test split are as given; no data_source. → `data_accessors`
- Defaults: ranking "rmse", name "unnamed", no budget, no resampling. → `default_arguments`
- budget: an int, a Budget or None, given or assigned, is checked and kept as a Budget. → `budget_is_a_budget`
- max_evaluations of 2.0 raises AttributeError naming budget. → `max_evaluations_points_to_budget`
- contains_constants follows the library's free-constant symbol. → `contains_constants`
- Flat arguments form background_knowledge; the shortcuts are its fields. → `flat_arguments_build_background_knowledge`
- constant_bounds None is (-5, 5); default_constant is uniform_default(bounds). → `constant_defaults`
- The views marked read-only cannot be assigned. → `views_are_read_only`
- ground_truth is an Expression in the library; its specs sorted by label. → `ground_truth_constants_sorted_or_none[specs]`
- No constants (a token list or empty specs) gives None. → `ground_truth_constants_sorted_or_none[no-specs]`, `ground_truth_constants_sorted_or_none[empty-specs]`
- max_constants / max_expr_length become required constraints unless listed; negative adds none. → `limits_in_required_constraints`
- Original equation: given (also ""), else derived from target and variable names, else None. → `original_equation_resolution`
- aux_data entries (keys may hold spaces) become DataSplits. → `aux_data_becomes_data_splits`

**Guarantees**
- A constraint passed in is neither modified nor stored itself. → `required_constraints_input_unchanged`

**Edge cases**
- max_constants=0 is the smallest limit and is kept. → `limits_in_required_constraints[mc-zero]`
- test_X alone gives a split saved with X only; test_y is computed like y. → `test_x_without_test_y`
- An Expression in another library is rebuilt in the dataset's. → `ground_truth_rebuilt_in_dataset_library`
- Empty names keep tokens, u- is "-", names are replaced as whole tokens. → `original_equation_fallbacks`
- The left side of a derived equation avoids variable names. → `original_equation_fallbacks[y-taken]`, `original_equation_fallbacks[y-and-y1-taken]`
- A token list ground truth is printed as given, parentheses kept. → `original_equation_fallbacks[token-list-verbatim]`

**Raises**
- ValueError for bad values, naming the argument. → `init_invalid_value_raises`
- TypeError for wrong types, naming the argument. → `init_wrong_type_raises`
- ExpressionParseError if ground_truth does not parse. → `unparsable_ground_truth_raises`

**Regressions**
- Constants used to sort C_10 before C_2. → `ground_truth_constants_sorted_or_none[label-index]`
- test_y without test_X used to be dropped silently. → `init_invalid_value_raises[test-y-without-test-x]`
- A 1-D X, a y of other length or shape, a misfit test split were accepted. → `init_invalid_value_raises[x-1d]`, `init_invalid_value_raises[y-rows]`, `init_invalid_value_raises[y-column-vector]`, `init_invalid_value_raises[test-x-columns]`, `init_invalid_value_raises[test-y-rows]`
- budget True / 2.5 used to be accepted. → `init_wrong_type_raises[budget-bool]`, `init_wrong_type_raises[budget-float]`

## Dataset.X, Dataset.y, Dataset.test_X, Dataset.test_y, Dataset.data_source

**Behaviour**
- Assigning X or y replaces it; y = None drops the target. → `setters_replace_data`
- A missing y is computed from the ground truth if the ranking needs targets, follows X and is not saved.
  → `missing_y_is_computed_but_not_saved`
- Assigning X or y sets data_source to None (regression). → `setters_clear_data_source`
- The test accessors return the test split's arrays, None without a split. → `data_accessors`
- New X, then a matching y, can be assigned one at a time. → `setters_assign_new_data_one_array_at_a_time`

**Regressions**
- A setter used to accept a 1-D X, wrong columns or a 2-D y. → `setters_reject_wrong_shape`

**Raises**
- ValueError: a missing y whose ground truth has a constant without a fixed value. → `missing_y_of_unfixed_constant_raises`

## Dataset.evaluate_approach

**Behaviour**
- Experiment i gets seed + i; initial_seed wins; unseeded if none. → `experiments_seeded_from_base`
- Results are appended in place, one per experiment, top_k models each. → `appends_one_result_per_experiment`
- "once" adapts before the first experiment, "experiment" before each, "never" not. → `adapts_per_scope`
- "once" adapts with the first experiment's seed, "experiment" with each one's. → `adapts_with_the_experiment_seed`
- A resumed call too, even if it only reads the first experiment. → `resumed_call_adapts_with_first_seed`
- adaptation_path is only for scope "once": it adapts and saves, later runs load. → `once_adapts_through_path`, `adapts_per_scope[experiment-with-path]`
- Finished checkpoints are deleted, or compacted and kept. → `checkpoints_after_success`
- Ctrl-C stops the run as "interrupted", keeps the files and warns. → `interrupt_keeps_checkpoints`
- Resuming an interrupted call gives the uninterrupted results. → `resume_equals_uninterrupted_run`
- Without the step interface an interrupted run restarts, with a warning. → `resume_without_steps_restarts`
- A raising search propagates; checkpoints are kept, committed and closed. → `search_exception_keeps_checkpoints`
- keep_all_models=False keeps the top_k models, also for runs read from checkpoints. → `keep_all_models_false`
- Callbacks in any form get experiment start and end events. → `callbacks_get_experiment_events`
- Every limit of the dataset's budget reaches the run. → `dataset_budget_stops_the_run`
- A finished run read from its checkpoint is refitted under its own budget. → `finished_run_is_refitted_with_its_budget`
- A budget on steps with an own search raises before anything is adapted or written. → `step_budget_needs_the_step_interface`
- Events carry names, the evaluator's threshold, budget, seed and "<dataset>_<approach>_<seed>". → `experiment_events_describe_the_run`
- By default one verbose experiment runs; verbose prints one line each. → `verbose_prints_per_experiment`
- snapshot_interval (default 300 s) reaches the evaluator. → `snapshot_interval_reaches_evaluator`
- The refit updates the result before scoring and on_experiment_end; the search's values are kept.
  → `refit_finds_constants_the_search_missed`
- Each step refits the best of the order the last one left; compact results agree. → `refit_steps_follow_the_new_order`
- Once a run is successful only its best expression is refitted. → `only_best_refitted_once_successful`
- BED: the refit changes only constants, also after success. → `bed_refit_changes_only_constants`
- No y or enabled=False: no refit, warning or estimator import. → `not_refitted_without_y_or_when_disabled`
- Ctrl-C in the refit propagates without an end event; resuming only refits and scores. → `interrupted_refit_repeated_on_resume`
- A failing step warns; earlier steps count and the run is scored. → `failed_refit_warns_and_run_is_scored`
- The refit uses the dataset's symbol library and each expression's specs. → `refit_uses_the_datasets_library_and_specs`
- The automatic score never uses constants fitted on the test split: nan without others (regression).
  → `automatic_score_never_fits_on_the_test_split`
- A refit estimator that is not deterministic marks the result. → `non_deterministic_refit_marks_result`
- Each finished run is scored on the test split; earlier entries of results= are left alone. → `finished_runs_scored`
- No test split or holdout disabled: no score, no warning. → `not_scored_without_test_split_or_when_disabled`
- An interrupted run is neither refitted nor scored. → `interrupted_run_not_refitted_or_scored`
- Scoring that cannot be set up warns ("'<name>' ... not scored") and the run goes on.
  → `unscorable_setup_warns_and_run_continues`
- holdout_metric(seed=run seed) reproduces the automatic score. → `automatic_score_reproduced_with_run_seed`

**Edge cases**
- Ctrl-C during adaptation, or without checkpoint_dir, propagates. → `uncaught_signals_propagate`
- A finished run of other limits is refitted as usual (regression). → `finished_run_of_other_limits_is_refitted`
- A finished run of other settings is scored but not refitted, with a warning. (decided) → `finished_run_of_other_settings_not_refitted`
- A finished run scored by another ranking raises (regression). → `finished_run_of_other_ranking_raises`
- Finished checkpoints are read: no adapt, run, callbacks or settings check. → `resume_reads_finished_without_running`

**Raises**
- ValueError / FileExistsError for the documented bad calls, before anything runs. → `evaluate_approach_invalid_raises`
- ValueError for num_experiments < 1 (regression). → `num_experiments_below_one_raises`

**Regressions**
- A BED dataset without success_threshold raised AttributeError; it runs, and the start event carries the
  evaluator's threshold. → `bed_without_threshold_event_has_evaluators`

## Dataset.extend_run

**Behaviour**
- An extension equals a straight run with the new limits (calls, scored, steps, threshold, interrupted, cut). → `extension_equals_straight_run`
- Without a budget every limit of the run stays; a new one replaces them all. → `extension_keeps_or_replaces_the_whole_budget`
- A limit the run already had may be exceeded, a new one not. → `extension_may_keep_an_exceeded_time_limit`
- New callbacks alone, with the limits kept, continue a finished run. → `extension_with_other_callbacks_only`
- An extension continues from the search's constants, not the refitted ones. → `extension_continues_from_search_values`
- None keeps the limits; a run that already meets them stops at once. → `limits_after_extension`
- An interrupted extension continues with None limits. → `interrupted_extension_continues`
- After a failed extension, None limits continue it. → `failed_extension_continues`
- The approach adapts first; callbacks get experiment events and the id. → `extension_adapts_and_reports_events`
- It adapts with the run's seed; adaptation_seed replaces it for "once". → `extension_adapts_with_seed`
- keep_all_models=False keeps the top_k models. → `extension_keeps_top_k_models`
- A finished extension is scored on the test split under the plain name. → `finished_extension_scored`

**Edge cases**
- An int threshold of the first run is not seen as a change. → `limits_after_extension[int-threshold]`

**Raises**
- TypeError / ValueError / FileNotFoundError for bad limits, files or settings; nothing changes. → `invalid_extension_raises_and_changes_nothing`

**Regressions**
- An unsaveable callback raised only after the approach adapted. → `unsaveable_callback_raises_before_adapting`
- An int first threshold read back as float made a no-change extension raise. → `limits_after_extension[int-threshold]`

## Dataset.adapt_or_load

**Behaviour**
- Loads an existing file, otherwise adapts on the task and saves; force re-adapts; adapt gets the seed. → `adapt_or_load_per_path_state`

**Edge cases**
- Without a path, an approach lacking load/save just adapts. → `adapt_or_load_without_path_needs_no_state_io`
- A bare file name saves in the working directory. → `adapt_or_load_per_path_state[bare-name]`

**Raises**
- NotImplementedError without load/save when a path is set. → `adapt_or_load_without_state_io_raises`

**Regressions**
- Parallel jobs read a half-written state file: saving goes to a same-suffix temporary file. → `adapt_or_load_saves_atomically`

## Dataset.create_evaluator

**Behaviour**
- The evaluator has the task: text, priors, background knowledge, settings; targets from the ground truth when y is None. → `evaluator_matches_dataset_task`
- ranking_seed: from settings, else None if resampling, else dataset seed or 0. → `ranking_seed_rule`
- Metadata gets dataset_name and dataset_metadata; seed and interval default. → `metadata_and_seed`
- A broken required limit scores +inf; there is no hidden default limit. → `required_limits_scored`

**Guarantees**
- The metadata dict passed in is not changed (regression). → `metadata_dict_not_changed`

**Raises**
- ValueError / ImportError / TypeError / FileExistsError / FileNotFoundError for the documented cases, refit estimators included. → `create_evaluator_invalid_raises`

## Dataset.holdout_metric

**Behaviour**
- RMSE ranking: "rmse" with the search's constants, named test_rmse. → `rmse_ranking_scores_with_search_constants`
- refit_constants fits on the test split; settings= is used for the fit. → `refit_fits_on_test_split_with_given_settings`
- name None gives test_<metric>, with _refit when refitted. → `default_name`
- metric/scope None come from the dataset's settings.holdout. → `unset_arguments_follow_dataset_holdout_section`
- BED: set up on the test rows, without samplers or bed_gt (decided); no test y needed.
  → `bed_scores_on_test_rows_only`
- The fixed ranking seed applies unless settings set one; seed matters under resample, and
  seed None is the dataset seed. → `seed_rule_for_holdout_ranking`
- The dataset's background knowledge is used: a symbol only its library defines is scored (RMSE
  and BED). → `scores_with_dataset_symbol_library`

**Raises**
- ValueError: no test split, unknown metric/scope, no test y for rmse, refit with BED. → `invalid_use_raises`

## Dataset.describe, Dataset.priors, Dataset.__str__

**Behaviour**
- describe is the background-knowledge text with required constraints, no answer. → `describe_is_bk_text_without_answer`
- priors: required summaries, then the background-knowledge priors. → `priors_records`
- str has the answer, ranking, describe, and a metadata pointer if there is metadata. → `str_contains_answer_ranking_and_describe`
- str says when the ranking's default threshold is used. → `str_mentions_default_threshold`

**Edge cases**
- The "Non-default settings" line lists fields in section and field order. → `str_non_default_settings_line`
- Without an answer the equation line is left out. → `str_omits_equation_when_none`

## Dataset.resample, Dataset.resample_inplace

**Behaviour**
- rmse gives (X, y) with y from the ground truth (fixed constants valued); bed gives X. → `resample_returns_data`
- Same seed gives the same data; the dataset and the global RNG stay untouched. → `resample_seeded_without_side_effects`
- Rows with a non-finite y are redrawn, following the seed, and y matches X. → `resample_redraws_non_finite_rows`
- Rows with |y| above the float32 range are redrawn too (covered: same helper as SampleSource, see `materialize_redraws_targets_above_float32` in the data_source map).
- resample_inplace stores resample(n, seed) and returns self. → `resample_inplace_replaces_data`
- resample_inplace sets data_source to SampleSource(n, seed), None unseeded (regression). → `resample_inplace_sets_data_source`
- resample_inplace on a dataset with noise raises; the dataset is unchanged. → `resample_inplace_noisy_dataset_raises`
- A (low, high) pair acts as UniformSampling wherever samplers are taken. → `sampler_pairs_equal_uniform_sampling`
- resample(samplers=...) draws from them; the dataset's samplers are unchanged. → `resample_draws_from_given_samplers`

**Edge cases**
- n = 1 gives one row. → `resample_one_row`
- Fewer than 1 in 1000 finite rows is an error, 1 in 200 is fine. → `resample_finite_fraction_rule`

**Raises**
- ValueError naming what is missing (samplers, ground truth, unfixed constant, finite rows). → `resample_invalid_raises`
- ValueError for n < 1 (regression). → `resample_n_below_one_raises`
- ValueError for the wrong count or a bad pair, TypeError for a non-sampler. → `resample_invalid_samplers_raise`

## Dataset.resample_test

**Behaviour**
- A copy with a test split drawn as by resample; self unchanged, nothing written. → `resample_test_returns_copy_with_new_test_split`
- n rows from the dataset's samplers; y only if the ranking needs it. → `resample_test_rows_and_targets`
- Default name "<name>_test_<hash>": same draw, same name; a given name is used. → `resample_test_name_identifies_draw`
- to_dict saves train, aux and an unseeded test split under the new name; reloads. → `resample_test_saves_and_reloads`

**Edge cases**
- The hash covers every split of the copy: other train data gives another name. (detail) → `resample_test_name_identifies_draw`
- Train/aux lose their data_source; a seeded test gets a SampleSource. (detail) → `resample_test_saves_and_reloads`

**Raises**
- ValueError: n=None without a test split, n < 1, bad or no samplers. → `resample_test_invalid_raises`

**Not tested, on purpose**
- The copy shares dataset_metadata, settings and constraints with the dataset. (decided: shallow copy, as extend_run)

## Dataset.replace

**Behaviour**
- Given arguments change; everything else to_dict saves, the data and the original are kept. → `replace_changes_only_given_values`
- Another ranking resets the threshold to None unless one is given; the same ranking keeps it. → `replace_threshold_follows_the_ranking`
- New data and aux entries of the copy do not reach the original. → `replace_copy_is_independent`
- Refreshing or loading a BED copy keeps y in the shared cache and the original (regression). → `replace_copy_refresh_keeps_the_original`
- A copy with another ranking survives to_dict / from_dict and scores the truth as a success. → `replace_with_bed_runs_and_round_trips`
- A copy can be shared, extended and switched back; the original is kept. → `replace_copy_works_as_any_dataset`
- A ranking that needs targets gets them from the ground truth, for the test split too, or keeps the given y. → `replace_computes_missing_targets`

**Raises**
- Unknown or unimportable ranking, missing targets or ground truth, bad threshold, budget or settings. → `replace_invalid_raises`

## Dataset.with_noise

**Behaviour**
- A copy where only train y gets noise; threshold kept; self unchanged, no file. → `with_noise_changes_only_train_y`
- Noise / (level * std(y)), or rms(y) for srbench, follows the kind's unit-std law. → `with_noise_scale`
- Same seed, same noise and name "<name>_noise<level:g>_<hash>"; dataset_name overrides. → `with_noise_seed_and_name`
- dataset_metadata gains a "noise" entry; the given dict is not changed. → `with_noise_metadata`
- Seeded: saved as a NoisySource that rebuilds the data and shares the base cache file. → `with_noise_seeded_regenerates_from_source`
- Unseeded: the arrays are saved under the copy's name and reload. → `with_noise_unseeded_saves_arrays`
- Without y, y is computed from the ground truth, then noised. → `with_noise_from_ground_truth`

**Edge cases**
- Level 0 gives a clean copy under a new name, for every kind. → `with_noise_level_zero_is_clean_renamed_copy`
- Constant y (all-zero for srbench): no error, a clean copy under a new name. (detail) → `with_noise_constant_y_adds_nothing`

**Raises**
- ValueError: a ranking without y, a bad level or kind, no y and no ground truth, non-finite y. → `with_noise_invalid_raises`
- TypeError: a string or bool level. → `with_noise_invalid_raises[string]`, `with_noise_invalid_raises[bool]`

**Not tested, on purpose**
- with_noise on an already noisy dataset. (decided: allowed; only the grid forbids it)
- A seeded copy of a dataset with a source but no y stores arrays. (decided: not a user case)
- Test and aux splits lose their sources. (decided: as resample_test, covered by reload) → `with_noise_seeded_regenerates_from_source`

## Dataset.to_dict, Dataset.from_dict

**Behaviour**
- from_dict(to_dict()) gives the same dict and arrays (dict, JSON path, no ground truth, bed). → `round_trip`
- to_dict writes the splits without a data_source, not the others. → `to_dict_caches_only_source_less_splits`
- to_dict never replaces cached data: other arrays, values or dtypes raise. → `to_dict_refuses_other_cached_data`
- If it raises, nothing is written, not even a missing earlier split. → `to_dict_writes_nothing_if_it_raises`

**Guarantees**
- Saving the same data again is accepted (same object or equal copy). → `to_dict_accepts_identical_cached_data`

**Edge cases**
- Formats 2 to 5 load with the same objective as the equivalent dataset, also without samplers. → `migrates_old_formats`
- In format 5 a negative max_evaluations is no limit and 0 is invalid. → `from_dict_reads_max_evaluations`
- A real format-3 file and cache load and re-save without a warning. → `v3_cache_loads_without_drift`
- original_equation is saved as given, None when derived. → `to_dict_saves_given_equation_only`
- The format 6 key list. → `to_dict_format6_keys`
- An invalid aux key added later raises when saved. → `invalid_aux_key_added_later_raises_on_save`
- NaN equals NaN in the overwrite check. (detail) → `to_dict_accepts_identical_cached_data[nan-values]`
- Aux arrays given as lists are compared as arrays (crashed the second save). (regression) → `to_dict_accepts_identical_cached_data[aux-list-values]`

**Raises**
- ValueError if benchmark or version is None. → `to_dict_requires_benchmark_and_version`
- ValueError / FileNotFoundError / ImportError for bad formats, missing data and bad configs. → `from_dict_invalid_raises`

**Regressions**
- A dataset "ds__test" overwrote the test split of "ds". → `dataset_names_with_separators_do_not_collide`
- After a seeded resample_inplace, from_dict reloaded the old cached rows. → `resample_inplace_then_save_raises`

## Dataset.from_samplers

**Behaviour**
- Defaults: 10000 rows, "rmse", "unnamed", no resampling. → `from_samplers_defaults`
- Samplers as list or mapping; library given, the Expression's or the default. → `from_samplers_library_and_samplers`
- Other arguments pass through; seed is the draw seed only. → `from_samplers_forwards_arguments`
- Unseeded: no data_source on either split, arrays are saved (regression). → `from_samplers_unseeded_has_no_source`
- test_samplers: the test split is drawn from them and saved in its SampleSource. → `from_samplers_test_samplers`

**Edge cases**
- bed with n_test gives a test_X and no y. → `from_samplers_forwards_arguments`
- Seeded: X = resample(n, seed), test = resample(n_test, seed + 1), with sources. (detail) → `from_samplers_seeded`
- test_samplers draws with seed + 1. (detail) → `from_samplers_test_samplers`

**Raises**
- ValueError: empty samplers, bad y or argument, test_samplers without n_test. → `from_samplers_invalid_raises`
- Bad test_samplers: ValueError naming test_samplers (xfail: bug). → `from_samplers_invalid_test_samplers_raise`
- TypeError when samplers is omitted (regression). → `from_samplers_requires_samplers`

## Dataset.refresh

**Behaviour**
- Regenerates the seeded splits and overwrites the cache; source-less splits stay. → `refresh_regenerates_source_splits`
- Other cached data for a source-less split raises before regenerating. → `refresh_checks_source_less_splits_first`

**Raises**
- ValueError without a train data_source, benchmark or version. → `refresh_invalid_raises`
