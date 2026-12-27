# SRToolkit.evaluation.result_augmentation

Tests: `tests/evaluation/test_result_augmentation.py`

Not tested anywhere, on purpose: the exact wording of error and display messages. Tests match the key
words a user needs. (wording)

## ExpressionToLatex, ExpressionSimplifier, HoldoutMetric, Refit, ConstraintFilter

**Behaviour**
- scope "best"/"top"/"all" selects the annotated models; the result always gets data. → `scope_selects_annotated_models`
- Default scope: the top models, for HoldoutMetric and Refit also the front; default names. → `default_scope_and_name`
- Data is stored under the given name, tagged with the class. → `data_stored_under_name`
- A result without models gets an entry without the best key. → `result_without_models_gets_entry_without_best_key`
- scope "all", also in a list, on a compact result raises, nothing is written. → `scope_all_on_compact_result_raises`
- scope "pareto" covers the front, a list the models of each scope. → `pareto_and_list_scopes`
- On a compact result, both copies of a model in scope (top list and front) get the data, the
  models only in the other list none. → `compact_result_annotates_copies_in_scope`
- Applying again adds name_1, name_2 and keeps earlier entries. → `reapplying_uses_next_free_name`
- One name free on the result and in-scope models is used by all of them. → `free_name_shared_by_result_and_models`

**Guarantees**
- A JSON round trip of to_dict/from_dict keeps every public setting and writes the same data. → `round_trip_writes_same_data`
- symbol_library=None survives a JSON round trip (ExpressionToLatex, ExpressionSimplifier). → `round_trip_keeps_missing_library`

**Edge cases**
- Neither the augmenter nor the result has a library (a 2.0 result): the active library is used. → `without_any_library_uses_active`

**Raises**
- ValueError: unknown scope, also in a list; an empty list (decided). → `invalid_scope_raises`
- TypeError: a scope that is not a string or a list of them. → `invalid_scope_raises`
- ValueError: unknown format_version in from_dict. → `from_dict_unknown_format_version_raises`

**Regressions**
- A result without models: HoldoutMetric raised IndexError, ExpressionToLatex warned. → `result_without_models_gets_entry_without_best_key`

**Not tested, on purpose**
- to_dict no longer writes a `"type"` key; old dicts with it still load. (decided: nothing read it)

## ExpressionToLatex.write_results, ExpressionToLatex.to_dict, ExpressionToLatex.from_dict

**Behaviour**
- best_expr_latex and expr_latex hold the LaTeX of the expressions. → `writes_latex_of_best_and_models`
- The augmenter's library supplies the templates and overrides the result's; None uses the result's. → `uses_its_or_the_results_symbol_library`
- One augmenter without a library uses each result's own library. → `one_augmenter_uses_each_results_library`
- A failed conversion leaves the key out, silently; verbose=True warns (best or model). → `failed_conversion_leaves_key_out_silently[latex]`, `failed_conversion_warns_when_verbose`
- A model that failed conversion gets no entry. → `failed_conversion_writes_no_model_entry[latex]`

**Regressions**
- An unknown scope raised a bare Exception "[RMSE augmenter]". → `invalid_scope_raises`
- from_dict left symbol_library a dict, so every conversion failed. → `round_trip_writes_same_data[latex]`

## ExpressionToLatex.format_eval_result, ExpressionToLatex.format_model_result, ExpressionSimplifier.format_eval_result, ExpressionSimplifier.format_model_result, HoldoutMetric.format_eval_result, HoldoutMetric.format_model_result, Refit.format_eval_result, Refit.format_model_result

**Behaviour**
- The stored value (and the metric) is shown. → `format_shows_value`
- Empty string when the value is missing or empty. → `format_empty_without_value`
- A Refit that was not better shows nothing. → `format_empty_without_value[refit-model-not-improved]`
- A folded simplification is marked. → `format_marks_folded`
- A refitted holdout value is marked, and only that differs. → `format_marks_refit`
- A holdout line says that a Refit's constants were scored. → `format_marks_refit[eval-refitted]`
- A holdout or Refit line with deterministic: False ends in " (not reproducible)". → `format_marks_not_reproducible`

## HoldoutMetric.sort_key

**Behaviour**
- The best held-out score sorts first, also for r2 (higher is better). → `sort_by_holdout_metric`

**Not tested, on purpose**
- A metric function named `r2` is negated like the built-in one. (decided: the stored data cannot tell them apart)
- Refit has no sort_key. (decided: expressions without constants have no refit data and would sort last)

## ExpressionSimplifier.write_results, ExpressionSimplifier.to_dict, ExpressionSimplifier.from_dict

**Behaviour**
- Value is simplify's result joined; "folded" only with folding. → `value_follows_simplify_settings`
- Uses the model's free_constants, its own library and rules. → `simplifies_with_model_specs_library_and_rules`
- Its own library overrides the result's; None uses the result's. → `simplifies_with_its_or_the_results_symbol_library`
- Saved rules, limits and fold reach simplify after a round trip. → `settings_reach_simplify_after_round_trip`
- A failed simplification leaves the key out silently; verbose warns. → `failed_conversion_leaves_key_out_silently[simplifier]`, `failed_conversion_warns_when_verbose`

**Edge cases**
- numpy ints and max_nodes=0 are valid limits. → `limit_edge_values_accepted`
- A format-1 dict (with or without version) gets default settings. → `from_dict_format_1_uses_defaults`

**Raises**
- ValueError, TypeError: invalid limits, fold, rules, fold_aware. → `invalid_settings_raise`
- ImportError: unimportable rules class in from_dict. → `from_dict_unimportable_rules_raises`

**Regressions**
- A pyo3 PanicException (a BaseException) in simplify warned instead of crashing the run. → `simplification_panic_verbose_warns`
- Ctrl-C is not swallowed. → `simplification_keyboard_interrupt_propagates`
- A failed simplification wrote an empty entry for the model. → `failed_conversion_writes_no_model_entry[simplifier]`

**Not tested, on purpose**
- The fallback for a missing `format_version` in the saved dict beyond format 1. (decided: not tested)
- Each expression is simplified once per write_results (cache). (decided: speed only)

## HoldoutMetric, HoldoutMetric.write_results

**Behaviour**
- Built-in metrics score with the search's constants. → `builtin_metric_scores_with_search_constants`
- A callable metric gets predict, X and y. → `callable_metric_gets_predict_and_holdout_data`
- "metric" is the name, ranking name, `__name__` or "custom". → `metric_label`
- refit_constants fits C on held-out data; a missing one is fitted too. → `refit_fits_constants_on_holdout`
- Scores with a Refit's constants, marked where it improved them. → `scores_with_the_constants_of_a_refit`
- The last Refit counts, also after saving; a model it did not cover uses the constants in the results (decided).
  → `uses_last_refit_after_save_and_load`
- settings reach the held-out fit. → `refit_uses_settings`
- The refit uses the estimator the settings name. → `refit_uses_named_estimator`
- With `minimize`, a refit minimises the metric (callable, mae); r2 is refitted by the RMSE. → `refit_minimises_metric`
- The default estimator refits by the squared error whatever the metric. → `refit_minimises_metric[mae-default]`
- deterministic: False only if a stored value came from a nondet fit/ranking. → `entry_marked_when_not_reproducible`
- A ranking metric is set up on the held-out task and scores models. → `ranking_metric_setup_and_score`
- ranking_seed overrides seed for a ranking. → `ranking_seed_overrides_seed_for_ranking`
- Fits use the background knowledge's default_constant and symbol library. → `fit_uses_background_knowledge_default_constant`, `uses_background_knowledge_symbol_library`
- Fits keep each model's own specs. → `fits_use_each_models_specs`, `ranking_metric_gets_each_models_specs`
- A model the search could not score gets nan, no warning. → `unscorable_model_gets_nan_without_warning`
- A model failing on held-out data gets nan and a warning. → `failure_on_holdout_gets_nan_and_warns`
- data_hash and data_rows on the result tell held-out data apart; the hash covers y for
  every metric and depends on dtype (decided). → `records_rows_and_hash_of_held_out_data`

**Edge cases**
- A constant-free model is evaluated as is. → `constant_free_model_scored_directly`
- A DataSplit is accepted like an (X, y) tuple. → `accepts_data_split`
- (X,) data suffices for a ranking that needs no targets. → `x_only_data_for_ranking_without_targets`
- A refit is seeded by seed only; seed=None gives fresh starts. → `refit_seed_ignores_ranking_seed`, `seed_none_gives_fresh_starts`
- Models with the same tokens and specs are fitted once. → `each_expression_fitted_once`

**Raises**
- ValueError, TypeError: invalid data, metric, ground_truth, background_knowledge, settings, refit with a ranking. → `invalid_arguments_raise`
- TypeError, ImportError: an unresolvable estimator, raised by __init__. → `bad_estimator_raises_at_construction[refit-unimportable]`, `bad_estimator_raises_at_construction[no-refit]`

**Regressions**
- An unknown metric name, mismatched X/y, or a needs_targets ranking without y was accepted. → `invalid_arguments_raise[unknown-metric]`, `invalid_arguments_raise[data-xy-length]`, `invalid_arguments_raise[no-y-ranking-gt]`
- The cache confused token lists with the same join ("u-X_0"). → `memo_distinguishes_token_lists_with_equal_join`
- A non-finite fit or score gave nan without a warning. → `failure_on_holdout_gets_nan_and_warns[non-finite-fit]`, `failure_on_holdout_gets_nan_and_warns[non-finite-eval]`

## HoldoutMetric.to_dict, HoldoutMetric.from_dict

**Behaviour**
- to_dict writes {name}_holdout.npz and refers to it by absolute path. → `to_dict_writes_data_file[holdout-r_holdout.npz]`

**Regressions**
- from_dict reset the background knowledge's constant_bounds. → `round_trip_writes_same_data[holdout]`

**Raises**
- NotImplementedError: a callable or ranking metric. → `to_dict_non_string_metric_raises`

## Refit, Refit.write_results, Refit.to_dict, Refit.from_dict

**Behaviour**
- Stores constants, error, improved and num_refitted; changes nothing else. → `stores_new_constants_and_changes_nothing_else`
- Constants change only if better by the estimator's own measure. → `keeps_constants_unless_refit_is_better`
- Refits the lowest errors; skips models without constants to fit or without a score. → `refits_lowest_errors_that_have_constants`
- A fit that raises warns and leaves no entry; undefined constants lose to defined ones. → `failed_fit`
- "thorough" and seed 0 by default; settings, seed and default_constant reach the fit. → `fit_follows_settings_seed_and_background`
- to_dict writes {name}_refit.npz and refers to it by absolute path. → `to_dict_writes_data_file[refit-r_refit.npz]`

**Guarantees**
- A JSON round trip keeps every setting. → `round_trip_writes_same_data[refit]`

**Edge cases**
- Better means by more than 1e-6 relative (decided). → `keeps_constants_unless_refit_is_better[better-by-5e-7]`, `keeps_constants_unless_refit_is_better[better-by-1e-5]`
- An exact fit cannot improve. → `keeps_constants_unless_refit_is_better[already-exact]`

**Raises**
- ValueError, TypeError, ImportError for invalid arguments. → `refit_invalid_arguments_raise`
- ValueError: unknown format_version in from_dict. → `from_dict_unknown_format_version_raises`

**Not tested, on purpose**
- That the default runs all 400 starts, `seed=None`, and the order of ties in error. (decided)

## ConstraintFilter, ConstraintFilter.write_results, ConstraintFilter.sort_key

**Behaviour**
- Checks from the best model down, until enough passed or max_checked; unscored models are left out;
  the result's entry. → `checks_from_the_best_until_enough_passed`
- Scopes best, top and all check these models. → `scope_limits_the_checked_models`
- Scope top covers the best model also with top_k=0. → `top_includes_the_best_model_without_top_models`
- Scope pareto checks the whole front, each model once, whatever the limits. → `checks_the_whole_front`
- A model gets passed, or the first failed constraint and its message. → `model_entries`
- All pre-checks run before any post-check; the first failure is stored. → `a_failed_pre_check_skips_the_post_checks`
- Checking a model stops at its first failed check. → `a_failed_post_check_stops_the_others`
- Sorting: passed, failed, unchecked, each by error. → `sorting_puts_passed_models_first`
- A check that raises fails the model, with a warning. → `check_that_raises_counts_as_failed`
- Its own library wins over the result's. → `symbol_library`
- The counts and the best model cover the front too. → `best_passing_model_can_come_from_the_front`
- Post-checks see the constants of the last Refit; the model is not changed. → `checks_the_constants_of_the_last_refit`

**Guarantees**
- The result's order, errors, status and success and the given constraints do not change. → `result_and_constraint_are_not_changed`

**Edge cases**
- No model passes, or the result has none: no best model in the entry. → `no_model_passes`

**Regressions**
- Checks saw the refitted constants with the search's error. → `checks_a_refitted_model_with_its_error`

**Raises**
- Invalid constraints, expressions or max_checked. → `filter_arguments_raise`
- ValueError: a constraint does not fit the library. → `symbol_library`

## ConstraintFilter.format_eval_result, ConstraintFilter.format_model_result, ConstraintFilter.to_dict, ConstraintFilter.from_dict

**Behaviour**
- The lines name the best passing model and why a model failed. → `format_shows_the_outcome`

**Guarantees**
- A JSON round trip keeps every setting and writes the same data. → `round_trip`

**Raises**
- ValueError: unknown format_version. → `round_trip`
