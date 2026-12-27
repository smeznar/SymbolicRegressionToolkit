# SRToolkit.evaluation.evaluator

Tests: `tests/evaluation/test_evaluator.py`

Not tested anywhere, on purpose: the wording of most warning and error messages (decided: tests match the
exception type and the argument name; exact text only where a message is documented or was a regression),
the `Evaluator` properties that only expose a stored value (`ranking_function`, `parameter_estimator`,
`invalid`: deprecated or read-only views), the BED setup (decided: pinned in `tests/evaluation/test_ranking.py`),
the debug-log wording beyond the documented content, the number of parses per expression (decided: performance
only), `stop_on_signals` in a worker thread beyond "it runs and leaves the handlers alone", and the speed of
the file (about 8 s: simplify and the Hypothesis tests dominate).

## evaluate_metric

**Behaviour**
- Built-in and callable metrics score the given parameters without refitting. → `evaluate_metric_builtin_values`
- metric defaults to r2 and tokens are read in the given library. → `evaluate_metric_defaults_to_r2_in_the_given_library`
- A metric that raises gives NaN with a UserWarning. → `evaluate_metric_raising_metric_gives_nan`

**Edge cases**
- NumPy warnings of the model (0/0, x/0, overflow) are silenced; the value is not finite. → `evaluate_metric_silences_numpy_warnings`

**Raises**
- ValueError, TypeError, ExpressionParseError: unknown or wrong-typed metric, str or malformed expression. → `evaluate_metric_invalid_input_raises`

## Evaluator, Evaluator.required_constraints, Evaluator.advisory_constraints, Evaluator.background_knowledge

**Behaviour**
- success_threshold None takes the ranking's default; negative never stops; equal does not. → `success_threshold_default_negative_and_equal`
- RMSE without y scores against y generated from ground_truth. → `rmse_generates_y_from_ground_truth`
- Ranking setup gets ground truth, bk, settings and the seed (ranking_seed wins). → `ranking_setup_gets_task_facts_and_settings`
- Settings add MaxConstants / MaxTreeSize first unless off or listed. → `required_constraints_prefix`
- The background knowledge is built from the arguments. → `background_knowledge_built_from_arguments`
- samplers takes (low, high) pairs, as BackgroundKnowledge does. → `sampler_pairs_accepted`
- A constraint set is copied and set up on the evaluator's library. → `constraints_are_set_up_copies`

- X and y are read-only views; the caller's arrays stay writable. → `data_is_read_only_and_callers_arrays_stay_writable`
- The ranking's setup receives read-only X and y. → `ranking_setup_gets_read_only_data`

**Edge cases**
- X and y are views, not copies (decided: no copy cost). → `data_is_read_only_and_callers_arrays_stay_writable`

**Raises**
- Invalid arguments raise, naming the argument. → `init_invalid_arguments_raise`

**Regressions**
- X's column count was not checked against the library; a 1-D X too. → `x_column_count_must_match_library`
- With no library given, the default had 25 variables, not X.shape[1]. → `default_library_has_one_variable_per_column`
- seed reseeded NumPy's global random state. → `seed_leaves_global_numpy_state`
- An empty checkpoint's error named 'path', not 'checkpoint'. → `init_invalid_arguments_raise[checkpoint-empty]`
- A malformed ground truth, or specs outside the default bounds, were accepted. → `init_invalid_arguments_raise[ground-truth-malformed]`, `init_invalid_arguments_raise[ground-truth-spec-outside-default-bounds]`
- A limit written at its default clashed with a listed constraint. → `required_constraints_prefix[default-written-keeps-listed]`

**Not tested, on purpose**
- The BED constructor (samplers, bed_gt, thresholds). (decided: covered in test_ranking.py)

## Evaluator.describe, Evaluator.priors

**Behaviour**
- Equal the dataset's, list the limits as enforced, and leave out the answer. → `describe_and_priors_match_dataset`

## Evaluator.register_callbacks

**Behaviour**
- A callback or dispatcher adds to the registered ones; None adds none. → `register_callbacks_adds`

**Raises**
- TypeError naming the given type: a list of callbacks. → `register_callbacks_rejects_list`

## Evaluator.evaluate_expr

**Behaviour**
- Each outcome gets its status, error and detail; the returned model is the stored one. → `status_per_outcome`
- Failed advisory checks are recorded by stage and never change the outcome. → `advisory_violations_recorded_by_stage`
- Checks run in the documented order; a failure ends its stage. → `check_order`
- Checks and the ranking get one shared Expression, the stored form. → `checks_and_ranking_receive_the_stored_form`
- verbose=1 logs the outcome at DEBUG, with the detail and parameters; the default logs nothing. → `verbose_logs_at_debug`
- NumPy warnings during evaluation surface only at verbose=2. → `numpy_warnings_surface_only_at_verbose_2`
- on_expr_evaluated sees every call, on_best_expression each gain. → `callbacks_get_every_call_and_each_improvement`
- A repeat is a counted, traced cache hit; the returned model is a copy. → `repeat_is_counted_cache_hit`
- An Expression from another library is read in the evaluator's, by evaluate_expr and check_constraints. → `expression_in_other_library_uses_evaluators`
- A malformed input is invalid, kept with its specs, without a warning. → `malformed_input_is_invalid_without_warning`

**Edge cases**
- A model that cannot be saved is stored as an emptied error. → `unsaveable_model_gives_error_with_warning`
- A required check that raises or returns no CheckResult gives an error. → `required_check_exception_gives_error_status`
- A raising advisory check is recorded with its error; the rest run. → `advisory_check_exception_is_recorded_with_error`
- A check that reports it is not implemented is skipped. → `unimplemented_results_are_ignored`

**Raises**
- Bad input (str, specs outside bounds, unsaveable specs, old-style call) raises and records nothing. → `evaluate_expr_invalid_input_records_nothing`

**Regressions**
- Token lists that join to one string shared one cache entry. → `cache_key_distinguishes_token_lists_with_equal_join`
- The estimator's default limit of 8 constants cut 9-constant expressions. → `status_per_outcome[estimator-limit-12]`, `status_per_outcome[estimator-limit-disabled]`, `status_per_outcome[estimator-limit-explicit-constraint]`
- With folding an unknown symbol was folded away and scored ok. → `status_per_outcome[unknown-symbol-folding]`

**Not tested, on purpose**
- The wording of the debug log beyond the documented content. (decided: pieces only)

## Evaluator.evaluate_expr (specs and stored form)

**Behaviour**
- Specs make separate models, match in any order and are stored sorted. → `specs_identify_models`
- constant_bounds and default_constant bound the fit and reach the results. → `constant_bounds_limit_fit`
- Specs are checked in the evaluator's library; with simplify_expr the cached stored form keeps them. → `specs_are_checked_with_the_evaluators_library`
- The stored form is the documented simplify, fold, canonicalise pipeline (with simplify and fold, the simplified form is kept). → `stored_form_matches_reference`
- Inputs with one stored form share a model; the input is not mutated. → `inputs_with_one_stored_form_share_a_model`
- Specs of labels that simplify or fold removes are dropped. → `specs_of_removed_labels_are_dropped`
- Every simplify_* setting and fold_constants reach simplify. → `simplify_settings_reach_simplify`
- A failed simplification warns and keeps the input, still folded and canonicalised. → `simplify_failure_keeps_input_with_warning`
- Stored forms are remembered per input and specs; the least recently used is dropped. → `stored_form_memory`
- A repeated input is not simplified again and keeps its stored form. → `repeated_input_is_simplified_once`

**Edge cases**
- The simplified form is never longer than the input. → `simplified_form_never_longer`
- A KeyboardInterrupt during simplification propagates. → `simplify_keyboard_interrupt_propagates`

**Regressions**
- A panic in egglog (a BaseException) crashed the run. → `simplify_failure_keeps_input_with_warning[panic]`
- A silent lookup that filled the memory swallowed the warning. → `simplify_failure_keeps_input_with_warning[after-silent-lookup]`

## Evaluator.stop, Evaluator.should_stop, Evaluator.total_evaluations

**Behaviour**
- The last budgeted call or a success stops, returns its model; success wins over budget. → `stop_reasons_of_the_evaluator`
- Each limit of the budget stops the run at the call or skip that reaches it. → `budget_stops_at_each_limit`
- The time budget counts earlier sessions up to their snapshot; a resume with none left starts stopped. → `time_budget_counts_until_the_snapshot`
- A callback's stop request stops with its reason; False gives callback:<Class>. → `callback_stop_reasons`
- After a stop the first reason stays; calls warn and are not counted. → `stopped_evaluator_ignores_calls`

**Raises**
- ValueError: an empty or non-str reason (stop and count_skip). → `bad_reason_raises`

## Evaluator.count_skip, Evaluator.skips, Evaluator.counts

**Behaviour**
- Skips are counted by reason, cost no budget and reach on_skip. → `count_skip_counts_by_reason`
- A skip saves and returns the model of its expression, found in its stored form. → `count_skip_finds_the_model`
- The skip limit counts the calls and skips that raise no limited count; with a step budget a new step resets it. → `skip_limit_counts_what_uses_no_budget`, `new_step_resets_the_skip_limit_only_with_a_step_budget`
- max_consecutive_skips in a row stop the run; evaluations reset the count, lookups do not. → `skip_limit_stops_after_that_many_in_a_row`
- A resume continues from the skip counts and the skips in a row of its snapshot. → `resume_restores_the_skips`, `resume_restores_the_skips_in_a_row`

**Edge cases**
- Default 10000; negative means no limit; 1 is the smallest; numpy integers work. → `skip_limit_boundaries`
- The skip limit beats a callback's stop; skips after a stop are not recorded. → `skip_limit_precedes_callback_stop`

**Regressions**
- max_consecutive_skips=None raised ValueError. → `skip_limit_boundaries`

## Evaluator.trace, Evaluator.history

**Behaviour**
- A model's scored flag, and so the "scored" count, tells whether the ranking was called. → `scored_tells_whether_the_ranking_was_called`

**Not tested, on purpose**
- The other counts and the history itself. (covered) by tests/evaluation/test_model_store.py

## Evaluator.check_constraints

**Behaviour**
- Every failed pre-check is reported, split by role, at no cost. → `check_constraints_reports_all_failures`
- No required failure means evaluate_expr does not reject (property). → `check_constraints_required_empty_iff_not_rejected`
- It checks the stored form, shaped by specs, like evaluate_expr. → `check_constraints_checks_the_stored_form`

**Edge cases**
- A raising or non-CheckResult check is reported failed; later checks run. → `check_constraints_returns_raising_check`

**Raises**
- ExpressionParseError, ValueError: malformed input even with no constraints; specs outside bounds. → `check_constraints_invalid_input_raises`

**Regressions**
- check_constraints ran on the input as given while evaluate_expr used the stored form. → `check_constraints_checks_the_stored_form[fold-keep]`

## Evaluator.get_model, Evaluator.stored_tokens

**Behaviour**
- get_model costs nothing and matches only the same specs. → `get_model_is_free_and_spec_exact`
- Lookups find the model from the input, in the stored form of evaluate_expr. → `lookups_find_the_model_from_the_input`

**Edge cases**
- A lookup with specs that do not fit finds nothing, silently. → `stored_tokens_ignores_unfit_specs`

**Raises**
- TypeError: str, None or int instead of an expression. → `lookups_reject_non_expression`

## Evaluator.get_metric

**Behaviour**
- Scores the fitted model on X, y, with the default r2 or a callable, without budget. → `get_metric_uses_fitted_model`
- NaN for failed models, a raising metric, BED, and generated y. → `get_metric_nan_cases`

**Raises**
- ValueError, TypeError: an unevaluated model (named in the message) or specs, an unknown or wrong-typed metric. → `get_metric_invalid_input_raises`

**Regressions**
- An unknown metric on an unevaluated model reported "not evaluated". → `get_metric_invalid_input_raises[unknown-name-not-evaluated]`

## Evaluator.y

**Behaviour**
- A read from outside is recorded in targets_accessed; the evaluator's own use is not. → `only_outside_reads_are_recorded`
- A read after evaluation stopped is not recorded. → `read_after_stop_is_not_recorded`
- A read in any session, also a resumed one, marks the run from then on. → `read_is_kept_by_checkpoint_and_resume`

**Edge cases**
- y is None when none was given, and reading it is not recorded. → `missing_targets_are_not_recorded`
- y can be read after close. → `y_can_be_read_after_close`

**Not tested, on purpose**
- The array is read-only. (covered) by `test_data_is_read_only_and_callers_arrays_stay_writable`
- A callable metric of get_metric gets y without setting the flag. (decided: disclosure, not protection)
- A read after a finished run is extended. (covered) by `test_read_is_kept_by_checkpoint_and_resume`: an extension resumes

## Evaluator.get_results

**Behaviour**
- Appends the run in place, says 'returned', and the run goes on; metadata gives dataset_name. → `get_results_collects_run`
- The result's symbol_library is the evaluator's, full or compact. → `get_results_collects_run`, `get_results_compact_answers_like_full`
- Full and compact results rank by reevaluated constants. (covered) by `test_reevaluated_models_rank_alike_in_full_and_compact` in tests/evaluation/test_results.py
- top_k best models are top models: 0 none, negative all. → `get_results_top_k`
- Compact results answer like the full ones from top_k models. → `get_results_compact_answers_like_full`
- deterministic is False iff the ranking is not. → `result_deterministic_follows_ranking[default]`, `result_deterministic_follows_ranking[nondet-ranking]` (a non-deterministic estimator through the Evaluator is covered in the results map)
- A resumed run stays not deterministic once a session was not. → `resumed_run_stays_not_deterministic` (one case: both values)
- targets_accessed tells whether y was read. (covered) by the tests of Evaluator.y
- single_pass tells whether a SinglePassApproach made the run. (covered) by `test_run_is_marked_and_the_mark_is_kept` and `test_other_runs_are_not_marked` in tests/approaches/test_approach.py

**Raises**
- ValueError: compact results with top_k not positive. → `compact_rejects_nonpositive_top_k`

## Evaluator.reevaluate

**Behaviour**
- Better constants are the model's refitted ones in the results; the model returned is a copy. → `reevaluate_puts_better_constants_in_the_results`
- Only an error below the best one counts; error and parameters stay the search's. → `reevaluate_keeps_the_best_constants_and_the_search_values`
- Constants not kept, or a failed model, change nothing. → `reevaluate_leaves_the_model_unchanged`
- A ranking or required check that raises warns; the model stays. → `reevaluate_leaves_the_model_unchanged[required-post-raises]`, `reevaluate_leaves_the_model_unchanged[ranking-raises]`
- Everything but the refitted values, also the violations, stays the search's. → `reevaluate_changes_only_the_refitted_values`
- Models, trace, counts, callbacks, stop reason and checkpoint stay. → `reevaluate_is_not_a_part_of_the_search`
- The ranking gets each value as a fixed spec, in label order. → `reevaluate_fixes_each_parameter_in_order`
- Takes only the stored form, which is not simplified again. → `reevaluate_takes_only_the_stored_expression`
- Without targets, constants are stored but not scored or checked. → `reevaluate_without_targets_only_stores_constants`

**Edge cases**
- A failed model is returned before its parameters are checked. → `reevaluate_leaves_the_model_unchanged[invalid-model]`

**Raises**
- RuntimeError: evaluation has not stopped. → `reevaluate_invalid_input_raises[not-stopped]`
- ValueError: no model for the expression and specs; bad parameters. → `reevaluate_invalid_input_raises`, `reevaluate_takes_only_the_stored_expression`
- TypeError: neither a token list nor an Expression. → `reevaluate_invalid_input_raises[str]`

**Not tested, on purpose**
- Another value for a constant with a fixed spec (decided: undefined).

## Evaluator.evaluate_expr (limits and callbacks of a run)

**Behaviour**
- The first segment holds the limits and the first call's callbacks, in the checkpoint too. → `first_segment_records_limits_and_callbacks`
- A resume with changed limits raises and points to extend_run. → `resume_with_changed_limits_points_to_extend_run`
- A resume with other callbacks warns; the same ones are silent. → `resume_with_other_callbacks_warns`
- Callback states are restored at the first counted call after a resume. → `callback_state_restored_from_snapshot`
- A snapshot saved after a resume but before any call keeps the saved callback states. → `snapshot_before_the_first_call_keeps_callback_states`

**Raises**
- TypeError: an unsaveable callback config at the first call. → `unsaveable_callback_config_raises_at_the_first_call`

**Regressions**
- Callback configs with tuples and arrays failed to save or came back changed. → `callback_configs_round_trip_through_the_checkpoint`

## Evaluator.save_snapshot, Evaluator.snapshot_due, Evaluator.close, Evaluator.wall_time

**Behaviour**
- A run interrupted and resumed equals the uninterrupted run. → `resumed_run_equals_uninterrupted_run`
- A checkpoint committed at stop gives the memory run's results. → `checkpoint_matches_memory_run`
- Resume goes back to the last snapshot; a finished run stays whole. → `resume_starting_point`
- A resumed run that already meets a limit starts stopped. → `resume_meeting_a_limit_starts_stopped`
- Models committed after the snapshot are cut back by a resume. → `crash_resumes_from_last_snapshot`
- A resumed run remembers its best error. → `resume_restores_best_error`
- A snapshot holds the state, callback states, global RNGs and skips. → `snapshot_holds_state_callbacks_rngs_and_skips`
- A 2.0 checkpoint resumes only with `minimize` and its own `num_starts`, 1 by default; the error names both. → `resume_of_2_0_checkpoint_needs_its_estimator`
- A resume must match the saved run in every part that changes it; defaults and unchecked parts are accepted. → `resume_compares_the_fingerprint`
- Another refit or holdout section does not block a resume. → `resume_compares_the_fingerprint[ok-refit-section]`, `resume_compares_the_fingerprint[ok-holdout-section]`
- A new `minimize` run with the default `num_starts` is not taken for a 2.0 run with one start. → `resume_compares_the_fingerprint[minimize-default-num_starts]`
- A snapshot is due after the interval once a call was counted (default 300 s). → `snapshot_due`
- Without a snapshot a resume starts over, its wall_time too. → `resume_without_a_snapshot_starts_at_no_time`
- wall_time stops at the stop and adds up across sessions, up to the snapshot; a resumed finished run adds none. → `wall_time_ends_at_the_stop_and_adds_up_across_sessions`
- close leaves one complete checkpoint; closing again does nothing. → `close_leaves_a_complete_checkpoint`
- The run is committed at every stop. → `evaluator_commits_when_it_stops`
- Each commit writes the trace, skips and wall time so far. → `commit_saves_skips_and_wall_time`
- A long row of skips is committed too, without a new model. → `skips_alone_are_committed`

**Edge cases**
- A session closed at once adds 0 s of wall time. → `session_without_time_adds_no_wall_time`

**Guarantees**
- Using a closed evaluator raises sqlite3.ProgrammingError. → `use_after_close_raises`
- An evaluator works from another thread, also inside stop_on_signals. → `evaluator_works_from_another_thread`
- A dropped evaluator frees its store without the garbage collector. → `dropped_evaluator_frees_its_store`

**Raises**
- An unusable checkpoint (existing file, missing file, other data, other limits) raises, leaving no stray file. → `checkpoint_open_errors`

**Regressions**
- An unsaveable callback state raised at the snapshot but still saved its skip counts. → `unsaveable_callback_state_raises_at_snapshot`

## Evaluator.step, Evaluator.stop_on_signals

**Behaviour**
- A first signal stops with 'interrupted' at the next safe point. → `first_signal_stops_at_next_safe_point`
- A first signal stops evaluation only when the step ends; other stops are not deferred. → `step_defers_first_signal_to_block_end`, `step_does_not_defer_other_stops`
- Calls and skips get their step, each step the time it ended; a step cut short by a stop or an exception has the time nan. → `steps_are_recorded`, `cut_short_step_has_no_time`, `step_left_by_an_exception_is_cut_short`
- Budget(steps=n) lets step n finish and wins over an interrupt in it. → `step_budget_stops_at_the_end_of_a_step`
- Once evaluation has stopped, no step is recorded. → `no_step_after_a_stop`
- RuntimeError: a step inside a step. → `nested_step_raises`
- A commit that fails inside a step raises its own error. → `failed_commit_in_a_step_is_reported`
- A second signal raises KeyboardInterrupt and applies the pending stop. → `second_signal_raises_keyboard_interrupt`
- The previous signal handlers return after the block, however it ends. → `handlers_restored_after_block`
