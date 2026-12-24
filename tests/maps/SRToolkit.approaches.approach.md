# SRToolkit.approaches.approach

Tests: `tests/approaches/test_approach.py`

Two ProGED acceptance tests (interrupt then resume equals a straight run) live in
`tests/approaches/test_ProGED.py`.

Not tested anywhere, on purpose: that `adapt` may call
`pre_check` and that an approach must not change itself during a run (decided: author obligations, not
enforced); `"once"` adapted-state reuse across datasets (covered in `tests/test_dataset.py`); `run` when
`search` raises (decided: not pinned).

## check_dependencies

**Behaviour**
- Passes when every module is found. → `passes_for_installed_modules`
- One ImportError lists every missing module (also a dotted name with a missing parent) and the pip hint. → `lists_every_missing_module`

**Guarantees**
- It is exported for bundle authors. → `is_exported`

**Regressions**
- It knew only "pytorch" and "pymoo" and ignored other names. → `passes_for_installed_modules`, `lists_every_missing_module`

## Candidate

**Behaviour**
- A Candidate carries an Expression with its constant specs, evaluated like a token list. → `accepts_tokens_expressions_and_candidates`
- Fixed values are scored as given, also outside the bounds. → `fixed_values_are_scored_as_given`
- Free values start the fit, moved into the bounds. → `free_values_start_the_fit`
- Values follow parameter_labels; bare constants get unused labels. → `values_follow_the_parameter_labels`
- Fixed values count toward the limit on constants. → `fixed_values_count_toward_max_constants`
- They work in ask, also for a skip. → `step_loop_uses_values_also_for_skips`

**Raises**
- ValueError if skip is not a non-empty str. → `skip_must_be_a_non_empty_str`
- ValueError for fixed without values, a value that is not finite, or values besides specs. → `bad_values_raise`
- ValueError for a wrong number of values, on submission. → `wrong_number_of_values_raises`

**Edge cases**
- A malformed expression with values is scored "invalid". → `malformed_expression_is_scored_invalid`

## Approach.to_dict

**Behaviour**
- Keys are name, approach_class and each named constructor parameter. → `saves_name_class_and_parameters`
- A value with a to_dict method is saved as its to_dict(). → `saves_objects_by_their_to_dict`

**Raises**
- AttributeError for an unstored parameter, TypeError for an unsaveable value, both naming it. → `errors_name_the_parameter`

**Edge cases**
- A class value is not saveable, even with a to_dict attribute (decided). → `errors_name_the_parameter[class-value]`
- to_dict objects inside a container are not converted; the error tells to override to_dict() (regression: no hint). → `saveable_objects_in_a_container_raise_with_override_hint`

## Approach.from_dict

**Behaviour**
- Approach.from_dict(JSON of to_dict) rebuilds the class and values (tuples included). → `dict_round_trip_rebuilds_the_approach`
- On Approach it calls the subclass override with decoded values. → `on_approach_calls_the_override_with_decoded_values`
- On a subclass it builds that class and does not decode. → `subclass_from_dict_builds_the_subclass_without_decoding`

**Guarantees**
- Unknown keys are ignored, missing ones take defaults; the input dict is unchanged. → `ignores_unknown_keys_and_defaults_missing`

**Raises**
- KeyError (no class), ImportError (unimportable, unbound bundle), TypeError (other kind, base class, missing argument). → `errors`

**Edge cases**
- The saved name is kept when __init__ has no name parameter (decided). → `keeps_the_saved_name_without_a_name_parameter`

**Regressions**
- Values were decoded twice, turning a reserved-key dict into a tuple. → `reserved_key_value_is_decoded_once`
- A renamed approach came back with its default name. → `keeps_the_saved_name_without_a_name_parameter`

## Approach.adaptation_scope, Approach.adapt

**Behaviour**
- The default scope is never; once adapts before the first experiment, experiment before each. → `scope_sets_how_often_adapt_runs`
- adapt receives X, the background knowledge and the required constraints. → `adapt_receives_inputs_knowledge_and_constraints`

**Raises**
- ValueError naming the class, the unknown scope and the allowed ones, before any adapt. → `unknown_scope_raises_before_any_adapt`

**Regressions**
- An unknown scope (e.g. "Once") silently meant never adapt. → `unknown_scope_raises_before_any_adapt`

**Not tested, on purpose**
- The same check in Dataset.extend_run and ExperimentGrid.add_approach (decided: pinned in the experiment_grid review)

## Approach.search, Approach.start, Approach.ask, Approach.tell

**Behaviour**
- search runs start(seed), then ask, evaluate in order, tell. → `default_search_runs_the_step_loop`
- start and each tell get the run's evaluator; one state object is passed in loop order. → `passes_one_state_object_in_order`
- An empty ask ends the search; a stop(reason) before it is kept. → `empty_ask_ends_the_search`
- A step cut by a stop tells only the handled prefix. → `stop_mid_step_tells_only_the_handled_prefix`
- Skips return their earlier model or None, None entries None, and spend no budget. → `skips_and_none_spend_no_budget`
- The history has each candidate's step and model; only a cut step has no time. → `step_loop_records_steps_and_skipped_models`
- max_consecutive_skips in a row stop the run; an evaluation resets the count. → `consecutive_skips_stop_the_run_in_order`

**Raises**
- NotImplementedError for no search and no ask, or ask without start, naming the class. → `search_raises_without_search_or_start`
- NotImplementedError from unoverridden start, ask, save and load, naming class and method (regression: ask, save, load had no message). → `defaults_raise_naming_class_and_method`

**Edge cases**
- count_skip in ask can stop the run before the step; tell gets empty lists (decided). → `count_skip_in_ask_can_stop_before_the_step`

## Approach.supports_steps

**Behaviour**
- True exactly when ask is overridden, so False for a SinglePassApproach. → `true_iff_ask_is_overridden`

## Approach.run

**Behaviour**
- A new run calls search(seed); a plain return stops as returned. → `run_without_snapshot_calls_search`
- A resume loads the snapshot state and steps on, calling neither start nor search. → `resume_continues_from_the_snapshot_without_start_or_search`
- A final snapshot is taken only after a complete step, not when cut or raised. → `final_snapshot_only_after_a_complete_step`
- A due snapshot is taken between two steps. → `due_snapshot_is_taken_between_steps`
- An interrupt lets the step finish, then snapshots. → `interrupt_in_step_completes_step_and_snapshots`
- An unpicklable state fails before any evaluation, only when checkpointing. → `unpicklable_state_fails_first_only_with_checkpoint`

**Guarantees**
- Global random states are restored: a resumed run equals a straight run. → `resumed_run_equals_straight_run`
- A ProGED run interrupted, also among skips, and resumed equals a straight run. → `test_ProGED.py`: proged_resume_equals_straight_run, proged_interrupted_among_skips_resumes_as_straight_run

**Edge cases**
- An empty first ask counts as a step and takes the final snapshot. → `final_snapshot_only_after_a_complete_step[empty-first-ask]`
- A session that runs no step keeps the old snapshot (decided). → `session_without_steps_keeps_the_snapshot`
- An approach overriding both search and ask uses its search on a new run (decided). → `approach_overriding_search_and_ask_uses_its_search`

**Raises**
- ValueError naming the class when a snapshot exists but there is no step interface. → `run_with_snapshot_needs_the_step_interface`
- Errors of load_search_state propagate (decided). → `run_propagates_load_search_state_errors`

**Regressions**
- A session without steps saved the old state with a newer call count. → `session_without_steps_keeps_the_snapshot`

## Approach, Approach.save_adapted_state, Approach.load_adapted_state

**Raises**
- NotImplementedError from the unoverridden save and load, naming class and method. → `defaults_raise_naming_class_and_method`

Not tested: the Approach constructor only stores the name (covered by the to_dict and from_dict tests).

## Approach.dump_search_state, Approach.load_search_state

**Behaviour**
- The defaults round-trip a state with its own generator; dump leaves the state unchanged. → `default_search_state_round_trips_with_own_generator`

## SinglePassApproach, SinglePassApproach.propose, SinglePassApproach.search

**Behaviour**
- propose gets copies of X and y and the seed, once; its expressions are scored in order (skips and None are counted), then "finished". → `submits_in_order_and_finishes`
- Submission ends when evaluation stops (budget, success). → `stops_submitting_when_evaluation_stops`
- The run is marked in the results, the checkpoint and after reopening; other runs are not. → `run_is_marked_and_the_mark_is_kept`, `other_runs_are_not_marked`
- Adaptation and grids work as for any approach. → `adapts_and_runs_in_a_grid`

**Raises**
- ValueError without y, before propose, also with a ground truth. → `missing_targets_raise_before_propose`

**Edge cases**
- An empty list finishes the run. → `no_expressions_finish_the_run`

**Regressions**
- An interrupt during a propose that returned nothing was recorded as finished. → `interrupt_during_propose_is_kept_without_expressions`
- A stopped evaluator was marked as single-pass and propose was called. → `stopped_evaluator_is_left_alone`
