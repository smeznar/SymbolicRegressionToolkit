# SRToolkit.utils.types

Tests: `tests/utils/test_types.py`

Not tested anywhere, on purpose: the exact wording of error messages. Tests match the key words a
user needs (the field, the path, the bad argument). The module constants have no section of their
own; their tests are listed under CheckResult.

## CheckResult

**Behaviour**
- Defaults: passed True, message/constraint/stage "", amount 0.0, implemented True, error None. → `check_result_defaults`
- Constants: VALID_SYMBOL_TYPES is exactly VAR, CONST, FN, OP, LIT. → `valid_symbol_types_is_exactly_the_five_types`
- Constants: FN_POSTFIX ≤ 0 < additive < multiplicative < power < FN_PREFIX ≤ LEAF. → `precedence_levels_are_ordered`
- Constants: STATUSES is the values of Status, in order. → `statuses_are_the_status_values_in_order`

## ModelResult

**Behaviour**
- Defaults: no parameters, status "ok", empty ranking_data/augmentations/violations. → `model_result_defaults_and_independent_containers`

**Guarantees**
- Default containers are not shared between models. → `model_result_defaults_and_independent_containers`

## ModelResult.best_error, ModelResult.best_parameters

**Behaviour**
- The refitted values if there are any, otherwise the search's. → `best_values_are_the_refitted_ones`

## ModelResult.__eq__

**Behaviour**
- Equal iff the saved forms are equal; any changed field makes them unequal. → `models_are_equal_iff_saved_forms_are_equal`
- Arrays compare by value and dtype (no dataclass-eq error). → `models_are_equal_iff_saved_forms_are_equal[parameters-dtype]`
- Never equal to a non-model, not even its own to_dict; returns NotImplemented. → `model_is_not_equal_to_other_types`

**Raises**
- TypeError: a field holds a value that cannot be saved. → `equality_raises_type_error_for_unsaveable_value`

## ModelResult.add_augmentation, EvalResult.add_augmentation

**Behaviour**
- Stores under name with "_type"; if taken, the first free name_1, name_2, ... → `add_augmentation_uses_first_free_key`

**Guarantees**
- Stores a copy: later changes to the caller's dict don't reach the result. → `add_augmentation_copies_data_and_replaces_type_key`

**Edge cases**
- A "_type" key in data is replaced by aug_type. → `add_augmentation_copies_data_and_replaces_type_key`

## ModelResult.to_dict, ModelResult.from_dict

**Behaviour**
- A JSON round trip restores every field: dtype, shape, tuples, int keys, specs. → `model_result_json_round_trip_restores_every_field`
- numpy scalars load back as Python scalars. → `numpy_scalars_come_back_as_python_scalars[MR-error]`, `numpy_scalars_come_back_as_python_scalars[MR-ranking_data]`

**Guarantees**
- from_dict does not modify its input. → `model_result_json_round_trip_restores_every_field`

**Edge cases**
- Unknown keys are ignored. → `from_dict_ignores_unknown_keys[ModelResult]`
- Files saved before 2.1.0 load with refitted_error and refitted_parameters None. → `from_dict_without_refitted_error_loads_none`
- Files of 2.1.0 development versions (search_error) are converted. → `from_dict_converts_the_search_fields`

**Raises**
- TypeError (to_dict): an unsaveable value; the message gives its whole path. → `to_dict_type_error_names_full_path[MR-parameters]`, `to_dict_type_error_names_full_path[MR-ranking_data]`, `to_dict_type_error_names_full_path[MR-augmentations]`
- ValueError: status missing, unknown or wrongly cased. → `model_result_from_dict_rejects_bad_status`
- ValueError: a missing field, named in the message. → `from_dict_rejects_missing_field[MR-advisory_violations]`, `from_dict_rejects_missing_field[MR-free_constants]`
- ImportError: the prior of a saved spec cannot be imported. → `from_dict_raises_import_error_for_unknown_prior[ModelResult]`

## RunSummary

**Behaviour**
- Survives a JSON round trip inside an EvalResult; incumbents come back as tuples, a front model's refit fields survive. → `eval_result_json_round_trip_restores_every_field[compact]`

**Raises**
- ValueError (EvalResult.from_dict): a missing summary field. → `from_dict_rejects_missing_field[ER-summary.pareto_front]`, `from_dict_rejects_missing_field[ER-summary.top_models]`

**Not tested, on purpose**
- Each field equals what the full result gives. (covered) by TestSummary::test_summary_result_answers_like_full_result in tests/evaluation/test_model_store.py

## EvalResult, EvalResult.__eq__, EvalResult.__repr__

**Behaviour**
- Defaults: top_k 100, optional fields None, empty limits/augmentations. → `eval_result_defaults_and_independent_containers`
- A compact result answers every measure from its summary, not all_models. → `compact_result_reads_the_summary`
- all_models of a compact result raises, but ==, repr and copies work. → `compact_result_has_no_all_models`
- ValueError: the trace of a compact result, pointing to open_checkpoint. → `compact_trace_raises`

**Guarantees**
- Default containers are not shared between results. → `eval_result_defaults_and_independent_containers`
- Rankings follow all_models as it is now, even after an in-place replacement. → `ranking_follows_a_replaced_model`

**Not tested, on purpose**
- Rankings are not cached. (decided: cache dropped in the re-review)

## EvalResult.extended, EvalResult.num_evaluated, EvalResult.evaluation_calls

**Behaviour**
- extended is True only with more than one limits segment. → `extended_means_more_than_one_segment`
- num_evaluated is len(all_models), evaluation_calls the number of calls. → `num_evaluated_and_evaluation_calls`

**Edge cases**
- A model the trace never references still counts. → `num_evaluated_and_evaluation_calls`

## EvalResult.top_models

**Behaviour**
- Sorted by best_error, failed last. → `top_models_order`
- Ties: length, then lower search error, then first evaluated. → `ties_go_to_the_lower_search_error`, `top_models_order`
- k defaults to top_k; 0 gives none; negative or beyond n gives all. → `top_models_k`
- Compact: k beyond the kept models, or negative, gives the kept ones. → `compact_top_models_are_the_kept_ones`
- by: an augmentation's sort key, a function or a list of these, lowest first; no data or nan after
  those with a value; ties by the error. → `top_models_by`

**Guarantees**
- Returns the stored objects, not copies. → `top_models_order`
- A function in by is called only for scored models. → `top_models_by_calls_the_function_only_for_scored_models`
- Compact, with by: the front's models are sorted too, each once. → `compact_top_models_by_include_the_front`
- by does not change the result; failed models stay last. → `top_models_by`
- Sorting by an augmentation works on loaded results. → `top_models_by_works_after_a_json_round_trip`

**Edge cases**
- inf and nan errors rank alike; status is not used. → `top_models_order`
- by on a result without scored models gives the usual order for any name. → `top_models_by_without_scored_models`

**Raises**
- by: ValueError for a name no model has, TypeError for a wrong type, NotImplementedError without a
  sort_key, ImportError if the augmenter cannot be imported. → `top_models_by_raises`

## EvalResult.best_expression

**Behaviour**
- top_models(1)[0] as an Expression in symbol_library, with its free_constants. → `best_expression`

**Edge cases**
- None without models; the top failed model if all failed. → `best_expression`
- Without symbol_library, the library active when it is read. → `best_expression_without_library_uses_active`

**Not tested, on purpose**
- A fresh Expression on each access. (decided: Expression is immutable)
- Compact results give the same best_expression as full ones. (decided: tested through `result_answers`
  in tests/evaluation/test_evaluator.py and test_model_store.py)

## EvalResult.min_error, EvalResult.best_expr, EvalResult.success

**Behaviour**
- min_error is the lowest finite error. → `min_error[lowest]`
- best_expr joins the tokens of top_models(1)[0]. → `best_expr[best]`
- success is min_error < success_threshold, strictly. → `success[below]`, `success[equal]`

**Edge cases**
- min_error: nan without models, +inf if all failed or all errors are nan. → `min_error`
- best_expr: "" without models; the top failed model if all failed. → `best_expr`
- success is False without a threshold or models, all failed, or a nan threshold. → `success`

## EvalResult.best_so_far, EvalResult.calls_to_threshold, EvalResult.best_error_within

**Behaviour**
- best_so_far: (1-based call, index) at each strict improvement; failed skipped. → `best_so_far`
- calls_to_threshold: first call strictly below threshold; default success_threshold. → `calls_to_threshold`
- best_error_within: best finite error per budget, in the budgets' order. → `best_error_within`

**Guarantees**
- The three describe the same incumbent history. → `trace_measures_agree`

**Edge cases**
- A tie is no improvement, so the last incumbent need not be top_models(1)[0]. → `best_so_far[tie-broken-by-length]`
- best_so_far is empty without models or if all failed. → `best_so_far_empty`
- calls_to_threshold: None if never reached or the threshold is nan. → `calls_to_threshold[never]`, `calls_to_threshold[nan]`
- best_error_within: nan for budgets ≤ 0 or before any score; the final best past the end. → `best_error_within[each-budget]`
- best_error_within([]) is an empty array. → `best_error_within[empty]`

**Raises**
- ValueError: calls_to_threshold with no threshold and no success_threshold. → `calls_to_threshold_without_threshold_raises`

## EvalResult.status_counts

**Behaviour**
- Counts models once ("unique", "scored") or per call ("proposed"), keys in STATUSES order with zeros. → `status_counts`, `counts_and_skips`

**Raises**
- ValueError: an unknown count; "generated", pointing to skips. → `unknown_count_raises`, `count_not_available_raises`

## EvalResult.trace, EvalResult.counts, EvalResult.skips

**Behaviour**
- trace(count): model indices in order, None for a skip without a model. → `trace_per_count`
- counts and skips, hand-computed on one run. → `counts_and_skips`
- best_so_far, calls_to_threshold and best_error_within count positions in the count. → `measures_per_count`

**Guarantees**
- Each count is part of the one before it; counts are the lengths of the traces. → `counts_are_nested`

**Edge cases**
- "steps": a row outside a step counts the steps started before it. → `measures_per_count[outside-step]`

**Raises**
- ValueError: an unknown count, in every method that takes one. → `unknown_count_raises`
- ValueError: "steps" without steps, "generated" with unplaced skips, "scored" with an unknown model. → `count_not_available_raises`

## Budget, Budget.reached

**Behaviour**
- A budget= argument: an int is proposed, None no limits, a Budget itself; a timedelta becomes seconds. → `as_budget`
- reached: the first limit reached, in the order of the arguments. → `budget_reached`

**Raises**
- TypeError, ValueError: a limit of a wrong type, not positive or infinite, naming the field. → `budget_rejects_bad_limits`

## Budget.to_dict, Budget.from_dict

**Behaviour**
- A budget survives JSON. → `budget_round_trip`

## RunHistory, RunHistory.from_calls, RunHistory.skips, RunHistory.__eq__

**Behaviour**
- from_calls: calls only, no steps; histories compare by value, without step_times. → `history_from_calls`
- skips counts the reasons. → `counts_and_skips`

## RunHistory.to_dict, RunHistory.from_dict

**Behaviour**
- A nan step time is saved as null and loads as nan. → `history_saves_a_cut_short_step_as_null`
- Survives a JSON round trip inside an EvalResult, nan step_times included. → `eval_result_json_round_trip_restores_every_field[full]`

## EvalResult.pareto_front

**Behaviour**
- Shortest first: best of each length, strictly below every shorter one; failed excluded. → `pareto_front[definition]`

**Guarantees**
- Lengths increase, errors strictly decrease, and it ends at top_models(1)[0]. → `pareto_front_is_monotone_and_ends_at_best`

**Edge cases**
- Ties as in top_models: lower search error, then first evaluated. → `ties_go_to_the_lower_search_error`, `pareto_front[tie-first-evaluated]`
- Empty without models or if all failed. → `pareto_front[all-failed]`, `pareto_front[empty]`

## EvalResult.open_checkpoint

**Not tested, on purpose**
- Opening, mismatch errors and the extension hint. (decided: tested in tests/evaluation/test_results.py, needs a real checkpoint)

## EvalResult.to_dict, EvalResult.from_dict

**Behaviour**
- A JSON round trip restores every field, full or compact. → `eval_result_json_round_trip_restores_every_field`
- to_dict holds format_version 6 and the derived summaries; nan is written as NaN. → `to_dict_holds_version_and_summaries`
- Formats 4 (SRToolkit 2.0) and 5 load: calls kept, skips unplaced, scored from the status, targets_accessed and single_pass None. → `from_dict_reads_old_formats`
- An old compact result knows its calls and unique models, and without skips what was generated. → `from_dict_reads_old_compact_result`
- An earlier format 6 file, with the top models under all_models and no seed, loads. → `from_dict_reads_earlier_format_6_compact`
- == ignores symbol_library, so a reloaded result equals the original. → `reloaded_result_with_library_equals_original`
- from_dict derives the summaries again, ignoring the saved ones. → `from_dict_recomputes_summaries`
- numpy scalars load back as Python scalars. → `numpy_scalars_come_back_as_python_scalars[ER-wall_time]`, `numpy_scalars_come_back_as_python_scalars`

**Guarantees**
- from_dict does not modify its input. → `eval_result_json_round_trip_restores_every_field`

**Edge cases (details)**
- == compares every field but symbol_library. → `eval_results_differ_by_field`

**Edge cases**
- Unknown keys are ignored. → `from_dict_ignores_unknown_keys[EvalResult]`

**Raises**
- TypeError (to_dict): an unsaveable value; the message gives its whole path. → `to_dict_type_error_names_full_path`
- ValueError: a missing field, named in the message. → `from_dict_rejects_missing_field`
- ValueError: format_version missing ("older SRToolkit version") or not 4, 5 or 6. → `eval_result_from_dict_rejects[missing-version]`, `eval_result_from_dict_rejects[version-7]`, `from_dict_rejects_missing_field[ER-format-3]`
- ValueError: a model that cannot be loaded. → `eval_result_from_dict_rejects[bad-model]`
- ImportError: the prior of a saved spec cannot be imported. → `from_dict_raises_import_error_for_unknown_prior[EvalResult]`

**Regressions**
- Specs with numpy-scalar priors save as JSON (spec dicts skipped to_json_safe). → `specs_with_numpy_scalars_save_as_json`

**Not tested, on purpose**
- Some to_dict error paths. (decided: unreachable, left as surviving mutants)
