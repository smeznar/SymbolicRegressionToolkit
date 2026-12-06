# SRToolkit.utils.measures

Tests: `tests/utils/test_measures.py`

Not tested anywhere, on purpose: the wording of error messages beyond the argument name (decided);
default values of `num_consts_sampled` / `num_points_sampled` (decided); a bool in `consts_bounds`
(decided: rare misuse); validation of `num_consts_sampled` / `consts_bounds` for a constant-free
expression (decided: not a contract either way); tuple input to the distances (decided).

## edit_distance

**Behaviour**
- Each token insert, delete or substitute in the chosen notation costs 1. → `edit_distance_hand_computed`
- Equals the Levenshtein distance of the serialisations. → `edit_distance_is_levenshtein_of_serialisations`
- Accepts Expression or token list; library resolved as given, active, own or default. → `expression_input_equals_token_list[edit_distance]`, `symbol_library_resolution[edit_distance-*]`
- A given library also reads an Expression's tokens (all four functions). → `given_library_overrides_expression_library`

**Raises**
- ValueError: unknown notation. → `edit_distance_unknown_notation_raises`
- TypeError: unsupported expression type. → `unsupported_expression_type_raises[edit_distance-*]`
- ExpressionParseError: empty, malformed or unknown-symbol input. → `unparsable_expression_raises[edit_distance-*]`

## tree_edit_distance

**Behaviour**
- Node insert, delete and relabel cost 1 each. → `tree_edit_distance_hand_computed`
- Same input and library rules as edit_distance. → `expression_input_equals_token_list[tree_edit_distance]`, `symbol_library_resolution[tree_edit_distance-*]`

**Guarantees**
- Symmetric, zero iff equal trees, triangle inequality. → `tree_edit_distance_is_a_metric`

**Raises**
- TypeError, ExpressionParseError as for edit_distance. → `unsupported_expression_type_raises[tree_edit_distance-*]`, `unparsable_expression_raises[tree_edit_distance-*]`

## create_behavior_matrix

**Behaviour**
- Shape is (n_samples, num_consts_sampled). → `shape_is_points_by_constant_samples`
- Column j is the expression at X with constant vector j. → `columns_are_expression_at_x_per_constant`
- Free constants form a Latin hypercube; priors via ppf. → `free_constants_are_latin_hypercube_samples`, `prior_maps_a_stratified_sample_through_its_ppf`
- Fixed constants keep their value, free ones are sampled. → `fixed_and_free_constants`
- Seeded sampling is reproducible; other seeds or None differ. → `seed_controls_sampling`
- All backends agree. → `backends_agree`
- nan/inf outputs are kept silently. → `non_finite_outputs_kept_without_warnings`
- Library and Expression input rules. → `symbol_library_resolution[create_behavior_matrix-*]`, `expression_input_equals_token_list[create_behavior_matrix]`

**Guarantees**
- A repeated label is one constant. → `repeated_label_is_one_constant`
- NumPy error settings are left unchanged. → `non_finite_outputs_kept_without_warnings`

**Edge cases**
- No free constants: all columns equal, also with one column. → `constant_free_columns_equal_direct_evaluation`
- X with 0 rows gives (0, k). → `shape_is_points_by_constant_samples[no-points]`
- A prior without ppf is drawn with the seeded generator. → `prior_without_ppf_drawn_with_seed`

**Raises**
- TypeError: consts_bounds not a real pair. → `consts_bounds_not_a_pair_raises`
- ValueError: bad X, counts, bounds, backend, default_constant, spec value outside bounds. → `invalid_arguments_raise`
- TypeError, ExpressionParseError for bad expressions. → `unsupported_expression_type_raises[create_behavior_matrix-*]`, `unparsable_expression_raises[create_behavior_matrix-*]`

## bed

**Behaviour**
- Mean over points of the Wasserstein-1 distance between rows. → `bed_hand_computed_at_x`, `bed_hand_computed_for_matrices`, `bed_matches_scipy_wasserstein`
- A behavior matrix stands in for its expression. → `matrix_in_place_of_expression`
- Points are sampled per variable from domain_bounds. → `sampled_points_lie_in_domain_bounds`
- Constants follow the priors and count. → `constants_follow_priors`
- Each expression's specs apply to it only. → `each_expression_uses_its_own_specs`
- With a seed: repeatable, symmetric, zero for itself; without: varies. → `seeded_bed_deterministic_symmetric_zero_on_self`, `unseeded_or_reseeded_bed_varies`
- Non-finite outputs are dropped point by point, silently. → `bed_non_finite_rules`
- Library and Expression input rules. → `symbol_library_resolution[bed-*]`, `expression_input_equals_token_list[bed]`

**Guarantees**
- Result is independent of matrix size (chunked rows). → `wide_matrices_processed_in_chunks_match_scipy`

**Edge cases**
- With two matrices, X only checks rows; X beats domain_bounds. → `ignored_inputs_do_not_change_bed`
- Parameters that are not used are not validated. → `unused_parameters_not_validated`

**Raises**
- ValueError: missing points, shape mismatches, bad counts, bounds, backend. → `bed_invalid_arguments_raise`
- TypeError: consts_bounds not a real pair. → `consts_bounds_not_a_pair_raises[bed]`
- TypeError, ExpressionParseError for bad expressions. → `unsupported_expression_type_raises[bed-expr1]`, `unparsable_expression_raises[bed-expr1]`

**Regressions**
- ±inf was not dropped like nan, so bed(e, e) could be inf. → `infinite_outputs_dropped_like_nan`

**Not tested, on purpose**
- An infinite bound in domain_bounds gives 0.0 silently (decided: misuse)
- Which Latin Hypercube variant samples the points (decided: not part of the contract)
- The last chunk of rows over ~24,800 rows at k = 32 (decided: slow path)

## mse, rmse, mae, r2, nrmse

**Behaviour**
- Documented formulas, returned as a Python float. → `metrics_hand_computed`
- nan/inf rules of mse, rmse, mae. → `error_metrics_special_values`
- nan/inf and constant-target rules of r2, nrmse. → `normalised_metrics_special_values`
- Warnings raised inside predict reach the caller. → `predict_warnings_not_suppressed`

**Guarantees**
- Metrics match NumPy formulas and each other. → `metrics_consistent`
- The metrics emit no warnings and leave NumPy settings unchanged. → `metrics_emit_no_warnings`

**Edge cases**
- y as a list equals y as an array. → `target_list_equals_array`
- Exceptions from predict propagate. → `predict_exceptions_propagate`

**Raises**
- ValueError: predictions or targets not (n_samples,). → `shape_mismatch_raises`

**Not tested, on purpose**
- r2 / nrmse give nan for targets near 1e±200 (decided: no real data that size)

## REGRESSION_METRICS (constant)

**Behaviour**
- Maps the five metric names to the functions. → `registry_maps_names_to_metrics`
- Cannot be modified. → `registry_is_read_only`
