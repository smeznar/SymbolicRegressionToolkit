# SRToolkit.evaluation.ranking

Tests: `tests/evaluation/test_ranking.py`

## RankingResult

**Edge cases**
- parameters defaults to None, extra to a fresh {} per instance. → `ranking_result_defaults`

## RankingFunction, RankingFunction.setup, RankingFunction.score

**Behaviour**
- A custom ranking reads its own section through settings.get. → `custom_section_reaches_setup`
- A token-list ground truth is read in the background knowledge's library. → `setup_reads_a_token_list_ground_truth_in_its_library`

**Edge cases**
- An undefined expression gives a non-finite score and status None. → `non_finite_score_leaves_status_unset`

**Raises**
- ValueError: targets y with non-finite rows, naming their number. → `non_finite_targets_raise`

**Regressions**
- A token-list ground truth was parsed in the default library, not the bk library. → `setup_reads_a_token_list_ground_truth_in_its_library`
- Non-finite y (given or generated) was accepted; every expression scored nan. → `non_finite_targets_raise`

**Not tested, on purpose**
- score with a token list. (decided: score takes an Expression)

## RankingFunction.deterministic, RMSERanking.deterministic

**Behaviour**
- A ranking that does not override it says True (custom, BED). → `rankings_are_deterministic_by_default`
- RMSERanking passes the estimator's flag through, also one set in prepare. → `rmse_deterministic_follows_estimator`

**Not tested, on purpose**
- RMSERanking.deterministic before setup. (decided: undefined, "valid after setup")

## RankingFunction.default_success_threshold, RankingFunction.describe

**Behaviour**
- The base class gives no default success threshold. → `base_has_no_default_threshold`
- describe names the ranking, and the threshold only if given. → `describe_mentions_threshold_only_when_given`

**Regressions**
- The base describe ignored the threshold. → `describe_mentions_threshold_only_when_given[base]`

**Not tested, on purpose**
- Description wording beyond the name and the threshold number. (decided)

## RankingFunction.to_dict, RankingFunction.from_dict

**Behaviour**
- to_dict is JSON-safe and holds the class path; from_dict rebuilds it. → `to_dict_round_trips`
- from_dict also takes a built-in alias. → `from_dict_accepts_alias`
- Built-ins declare their name and needs. → `builtin_attributes`

**Not tested, on purpose**
- Extra keys are ignored; a missing ranking_class raises KeyError. (decided)

## RMSERanking, RMSERanking.setup, RMSERanking.score

**Behaviour**
- y = 2x + 1 is fitted exactly by C*X_0+C: parameters [2, 1], RMSE 0. → `rmse_exact_fit`
- Score, parameters and extra equal the estimator's fit; settings reach it. → `rmse_score_matches_estimator`
- setup builds the estimator the settings name (alias or path); score is the RMSE. → `rmse_setup_uses_named_estimator`
- The fit respects spec bounds, else default_constant's. → `rmse_score_fits_within_spec_bounds`
- Fixed values appear in parameters, in label order. → `rmse_parameters_include_fixed_values`
- Same seed gives the same fit starts, another seed others. → `rmse_seed_fixes_fit_starts`
- Without y, it is generated from the fixed ground truth. → `rmse_setup_generates_y_with_fixed_values`
- A token-list ground truth is read in the bk library. → `setup_reads_a_token_list_ground_truth_in_its_library[rmse]`

**Edge cases**
- No parameters: plain RMSE, empty parameters and extra. → `rmse_without_constants_is_plain_rmse`
- With y given, ground_truth is neither used nor parsed. → `rmse_ignores_ground_truth_when_y_given`

**Raises**
- ValueError: y unusable (wrong length, none and no ground truth). → `rmse_setup_invalid_raises`
- ExpressionParseError: unparsable ground truth. → `rmse_setup_invalid_raises`
- ImportError: an estimator path that cannot be imported. → `rmse_setup_bad_estimator_raises[unimportable]`

**Not tested, on purpose**
- backend / symbol_library forwarding. (decided: equivalent, the Expression carries its library)

## RMSERanking.default_success_threshold, RMSERanking.describe

**Behaviour**
- The default success threshold is the absolute 1e-7. → `rmse_default_threshold`
- describe names the ranking and the threshold. → `describe_mentions_threshold_only_when_given[rmse]`

## BEDRanking, BEDRanking.setup, BEDRanking.score

**Behaviour**
- Without bed_gt or ground truth, y is a deterministic target, parameters None. → `bed_scores_against_observed_y`
- bed_gt wins over ground_truth, which wins over y. → `bed_target_source_priority`
- bed_gt / y targets: points are rows of X, matched in the target. → `bed_matrix_targets_keep_subsampled_rows`
- A ground truth with samplers: num_points_sampled draws from them. → `bed_ground_truth_points_from_samplers`
- Rows of X are drawn without replacement. → `bed_subsamples_rows_without_replacement`
- Fixed ground-truth values are kept. → `bed_fixed_ground_truth_constant`
- Free parameters follow their spec's prior, else default_constant. → `bed_priors_shape_columns`
- score is bed() to the target, num_consts_sampled draws each. → `bed_score_is_bed_to_target`
- A token-list ground truth is read in the bk library. → `setup_reads_a_token_list_ground_truth_in_its_library[bed]`

**Guarantees**
- Same seed: same points, score and threshold, also on rescoring. → `bed_is_deterministic_under_seed`
- setup with samplers leaves np.random's global state alone. → `bed_setup_leaves_global_random_state`

**Edge cases**
- Negative or >= len(X) num_points_sampled uses every row. → `bed_uses_every_row`

**Raises**
- ValueError: unusable targets, samplers or ground truth. → `bed_setup_invalid_raises`
- ValueError: y with non-finite rows. → `non_finite_targets_raise[bed-y]`

**Regressions**
- setup reseeded NumPy's global random state with the ranking seed. → `bed_setup_leaves_global_random_state`

**Not tested, on purpose**
- backend / symbol_library forwarding. (decided: equivalent, the Expression carries its library)
- score with a token list. (decided: score takes an Expression)
- X with a column count other than the library's. (decided: the Evaluator checks it)

## BEDRanking.default_success_threshold, BEDRanking.describe

**Behaviour**
- The threshold is 1.1 x the noise floor: it scales with the prior. → `bed_threshold_scales_with_prior`
- Fixed constants give the floor 1e-7. → `bed_fixed_ground_truth_constant`
- describe names the ranking and the threshold. → `describe_mentions_threshold_only_when_given[bed]`

**Edge cases**
- With bed_gt, the threshold is 1.1 x the gt's BED to it. → `bed_threshold_with_bed_gt`
- seed=None gives a random default threshold. → `bed_unseeded_threshold_varies`

**Not tested, on purpose**
- Per-resampling seeds and the resampling count of the threshold. (decided)
- The threshold's constant draws ignoring num_consts_sampled. (decided)

## build_ranking

**Behaviour**
- Aliases (any case) and import paths give a new instance. → `build_ranking_resolves_spec`
- An instance is returned as-is. → `build_ranking_returns_instance_as_is`

**Raises**
- ImportError / TypeError: unimportable or wrong-type specs. → `build_ranking_invalid_raises`
- ValueError: an unknown bare name. → `build_ranking_unknown_name_raises`

**Regressions**
- An unknown bare name fell back to RMSE with a warning. → `build_ranking_unknown_name_raises`
