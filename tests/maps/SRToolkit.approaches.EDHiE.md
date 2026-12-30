# SRToolkit.approaches.EDHiE

Tests: `tests/approaches/test_EDHiE.py`

`run` is `Approach.run` (tests in `tests/approaches/test_approach.py`); the skip counting, stop reasons and
resume mechanics of the step loop are tested there and in `tests/evaluation/`. The lazy import in
`SRToolkit/approaches/__init__.py` is tested here, last. Training is expensive: the tests use tiny HVAEs.
The HVAE model, its batching, loss and training loop are private (`_HVAE`, `_train_hvae`, ...) and tested
mostly through `EDHiE`; `_HVAE` (its batching by levels) and `_LICrossover` have their own sections because their contracts are hard to see through `ask`.

## EDHiE

**Behaviour**
- weights_path loads the HVAE and makes the scope "never", else "once". → `scope_and_model_follow_weights_path`
- to_dict/from_dict keep max_training_skips, constrained_decoding, kl_capacity, min_parent_weight and name. → `dict_round_trip_keeps_settings`
- The skip options of 2.0, given by position, raise. → `later_options_are_keyword_only`
- from_dict with weights_path loads the same HVAE. → `dict_round_trip_with_weights_path_loads_the_same_hvae`

**Raises**
- Invalid settings raise, naming the argument or file. → `invalid_settings_raise`
- An infinite or nan kl_capacity raises too (decided). → `invalid_settings_raise[capacity-inf]`, `invalid_settings_raise[capacity-nan]`
- A min_parent_weight outside 0 to 1, or nan, raises. → `invalid_settings_raise[weight-low]`, `invalid_settings_raise[weight-high]`, `invalid_settings_raise[weight-nan]`

**Regressions**
- num_expressions < batch_size trained nothing, silently. → `invalid_settings_raise[expressions-below-batch]`
- Sizes <= 0 were accepted. → `invalid_settings_raise[latent-0]`, `invalid_settings_raise[population-0]`, `invalid_settings_raise[batch-0]`, `invalid_settings_raise[epochs-0]`, `invalid_settings_raise[max-length-0]`

## EDHiE.adaptation_scope

**Behaviour**
- "never" with weights_path, else "once". → `scope_and_model_follow_weights_path`

## EDHiE.adapt

**Behaviour**
- Trains a new HVAE, also when one was loaded from a file. → `adapt_replaces_the_model`
- With kl_capacity, the KL ends close to it. → `kl_capacity_is_the_kl_after_training`
- max_beta changes the training, but not with kl_capacity. → `max_beta_matters_only_without_kl_capacity`
- verbose shows training progress. → `verbose_controls_training_output[on]`

**Guarantees**
- With a seed, same HVAE whatever X and global state. → `adapt_is_reproducible_with_seed`
- Without a seed, training follows the global random states. → `adapt_without_seed_is_unseeded`
- With a seed, global random states are restored. → `adapt_restores_global_random_states`

**Edge cases**
- num_expressions == batch_size trains. → `adapt_trains_with_exactly_batch_size_expressions`

**Regressions**
- A reused instance kept the first model; after adapt the scope stays "once". → `adapt_trains_and_keeps_scope_once`
- verbose=False still showed the training progress bars. → `verbose_controls_training_output[off]`

**Not tested, on purpose**
- Leaves forced at the decoder's height limit (decided: the length cap stops test trees first).
- How the KL target rises during training (decided: internal; its end value is tested).
- kl_capacity=None gives exactly the old loss (decided: only a snapshot could show it).

## EDHiE.training_expressions

**Behaviour**
- Keeps only samples within max_expression_length passing the constraints. → `training_expressions_keep_short_valid_samples`
- Distinct while new ones come, then repeats with a warning. → `training_expressions_distinct_until_exhausted`
- only_unique_expressions=False keeps repeats. → `training_expressions_keep_repeats_without_unique`

**Edge cases**
- The default grammar gives distinct, short, in-vocabulary expressions. → `training_expressions_from_symbol_library_are_unique`

**Raises**
- ValueError naming why nothing valid was found. → `training_expressions_raise_when_nothing_passes`

**Regressions**
- Labelled constants reached the one-hot vocabulary (KeyError). → `training_expressions_write_labelled_constants_bare_before_filtering`
- Dedup on joined text merged ['X_0', '^2'] with ['X_0', '^', '2']. → `training_expressions_tell_apart_same_text_token_lists`
- A too-short max_expression_length raised the sampler's RuntimeError. → `training_expressions_raise_when_nothing_passes[length-too-short]`

## EDHiE.save_adapted_state, EDHiE.load_adapted_state

**Behaviour**
- Loading replaces the HVAE, symbol library included. → `load_adapted_state_restores_saved_hvae`

**Raises**
- RuntimeError saving without a model, FileNotFoundError for a missing file. → `step_interface_errors[save-no-model]`, `step_interface_errors[load-missing-file]`

**Regressions**
- latent_size stayed the constructor's after a load (GA and save broke). → `loaded_latent_size_overrides_constructor`
- Loading ran pickled code from the file (weights_only=False). → `load_adapted_state_does_not_run_pickled_code`

## EDHiE.start

**Behaviour**
- Same seed, same start state; another seed or None differs. → `start_state_depends_on_the_seed`
- A seed seeds the global random states and does not restore them. → `start_seeds_the_global_random_states`

**Guarantees**
- Each start returns an independent state; the approach keeps nothing. → `states_of_one_approach_are_independent`
- A search leaves the approach and its HVAE weights unchanged. → `search_leaves_the_approach_unchanged`

**Raises**
- RuntimeError without a model. → `step_interface_errors[start-no-model]`

**Regressions**
- A HVAE trained on another symbol library was used silently. → `start_rejects_other_symbol_library`

## EDHiE.ask

**Behaviour**
- Evaluated or repeated individuals are lookups, the rest evaluated. → `ask_proposes_evaluated_and_repeated_expressions_as_lookups`
- Repeats within a generation compare in the stored form. → `repeats_within_a_generation_use_the_stored_form`
- Constraint breakers are "rejected" skips. → `ask_marks_constraint_breakers`
- An evaluated breaker is an "evaluated" skip. → `ask_prefers_evaluated_over_rejected`
- Constraints with a partial_check hold while decoding; valid expressions stay as they were. → `constrained_decoding_changes_only_broken_expressions`
- By default constraints with a partial_check guide ask; others only reject. → `guidance_needs_a_partial_check`
- A constraint that would leave no symbol gives way, the rest still guide. → `constraint_that_leaves_no_symbol_gives_way`

**Edge cases**
- Of contradicting constraints the first one holds (decided). → `constraint_that_leaves_no_symbol_gives_way`
- The mutation is guided too, also after a resume; advisory constraints never guide (decided). → `every_decoding_of_the_search_follows_the_constraints`
- A repeated breaker in one generation is "rejected" again (decided). → `repeated_constraint_breakers_are_all_rejected`
- Search skips are limited by the evaluator only (decided). → `max_training_skips_does_not_limit_search`

**Regressions**
- Decoding had no length cap: an untrained HVAE took minutes per generation. → `ask_proposes_none_for_trees_over_max_expression_length`

**Not tested, on purpose**
- Skip counting and the stop at the limit are the step loop's. (covered) `test_approach.py::test_skips_and_none_spend_no_budget`
- One Expression is built per individual (decided: performance detail).
- Crossover of equal parents, per-dimension weights, fresh weights per mating. → `crossover_of_equal_parents_is_that_parent`, `crossover_weights_each_dimension`, `crossover_draws_fresh_weights_per_mating`
- The parent's share in a mutated child lies between min_parent_weight and 1, also after a resume. → `mutation_keeps_at_least_min_parent_weight`
- Mutation shrinks the step and uses std 1 (accepted mutation survivors).

## EDHiE.tell

**Behaviour**
- Keeps the individuals with the lower errors. → `tell_selects_by_the_errors`
- A missing, None or nan result is worst. → `tell_treats_missing_and_nan_results_as_none`
- Candidates are ignored. → `tell_ignores_candidates`

## EDHiE.dump_search_state, EDHiE.load_search_state

**Behaviour**
- The dump omits the HVAE; the loaded state proposes what the original would. → `search_state_round_trips_without_weights`
- An interrupted run resumed in a new process equals a straight run. → `resume_equals_straight_run`

**Raises**
- RuntimeError without a model, ValueError for another model's state. → `step_interface_errors[load-state-no-model]`, `step_interface_errors[load-state-other-model]`

## _HVAE (internal)

**Guarantees**
- A tree's encoding does not depend on the other trees in the batch. → `encoding_does_not_depend_on_the_batch`
- Training and search decode the same symbols from a latent vector. → `training_and_search_decode_alike`

## _LICrossover (internal)

**Behaviour**
- A convex combination of two equal parents is that parent. → `crossover_of_equal_parents_is_that_parent`
- Children lie between the parents, weighted per dimension. → `crossover_weights_each_dimension`

**Regressions**
- One weight vector was shared by all matings of a generation. → `crossover_draws_fresh_weights_per_mating`

## Lazy import in approaches/__init__ (package)

**Behaviour**
- Importing SRToolkit loads no torch/pymoo; accessing EDHiE does. → `edhie_is_imported_on_first_access`
- Without the extra EDHiE imports; instantiating raises. → `edhie_without_dependency_raises_on_instantiation`
- Any other missing attribute raises AttributeError. → `unknown_attribute_raises`

**Guarantees**
- After importing the submodule, the package attribute is the class. → `package_attribute_stays_the_class_after_submodule_import`
- Assigning a package attribute (e.g. to mock EDHiE) works. → `package_attributes_can_still_be_assigned`
