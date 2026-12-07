# SRToolkit.utils.expression_simplifier

Tests: `tests/utils/test_expression_simplifier.py`

Not tested anywhere, on purpose: the signature defaults, the warning wording and the fold_cost weights
(decided: 13 accepted mutation survivors); large computed whole numbers (decided: unspecified).

## simplify

**Behaviour**
- Result equals the input wherever it is defined, never longer, no new undefined point. → `result_equivalent_and_never_longer`
- Each DefaultRules group gives its documented rewrite. → `default_rule_groups_simplify`
- 0/0 is not cancelled. → `zero_over_zero_stays[found-zero]`, `zero_over_zero_stays[literal-zero]`
- An excluded group is not applied. → `excluded_group_is_not_applied`
- A rule needing a missing or redefined token is off. → `rules_off_for_missing_or_redefined_tokens`
- A label is one parameter, each bare C its own. → `constants_cancel_only_when_same_parameter`
- Copies of a bare C share the lowest unused label. → `copied_bare_constant_gets_lowest_free_label`
- Fixed values combine into one number; undefined or infinite ones stay. → `fixed_values_combine_into_one_number`, `fixed_exp_close_to_numpy`, `fixed_spec_and_lit_use_their_value`, `lone_fixed_value_written_as_is`, `undefined_or_infinite_fixed_values_stay`
- Free constants are never computed. → `free_constants_are_not_computed`
- Returns the specs of remaining labels, in input order. → `returns_specs_of_remaining_labels_in_order`
- The result is in the input's or the active library. → `result_in_input_or_active_library`
- The result is written in the input's library, without redundant brackets. → `result_written_without_redundant_brackets`
- max_iterations <= 0 only folds; limits are checked after each step. → `zero_iterations_only_folds`, `first_step_runs_despite_limits`, `search_stops_only_at_a_reached_limit`
- The default search fits in 1.5 GB on inputs that once exhausted memory (unbounded step; skipped rule counted as an update). → `search_stays_small`
- Work limits give the same result on every call. → `same_result_with_work_limits`
- Warns in a forked process, still simplifies. → `warns_only_in_forked_process`, `warns_in_a_real_forked_child`
- fold='none' by default; fold_aware=False is simplify then fold; fold_aware is never longer. → `no_fold_by_default`, `unaware_fold_equals_fold_after_simplify`, `fold_aware_never_longer`, `fold_aware_finds_shorter`, `fold_aware_survives_iteration_limit`, `fold_aware_ignored_without_fold`, `simplify_folds_more_than_fold_alone`
- Fold modes keep or drop the specs of folded labels. → `fold_modes_handle_specs`

**Guarantees**
- Token list, Expression and its tree are not mutated. → `input_not_mutated`

**Edge cases**
- An unchanged Expression comes back as itself. → `unchanged_expression_is_returned_itself[simplify]`

**Raises**
- TypeError, ExpressionParseError, ValueError: bad expr or fold. → `simplify_invalid_input_raises`

**Regressions**
- sqrt(X_0*X_0) rewritten to X_0 lost negative values. → `sqrt_of_a_square_keeps_negative_values`
- Fold-aware results longer than the input or with more steps. → `fold_aware_not_longer_than_input`, `more_steps_never_longer`, `tie_keeps_token_count_form`
- a/(b/c) rule adds undefined points (open bug, xfail). → `division_rule_adds_no_undefined_point`
- Equal numbers and lits get separate leaves (open bug, xfail). → `equal_numbers_share_one_leaf`
- Without 'identities' 0/0 becomes a defined value (open bug, xfail). → `zero_over_zero_stays[without-identities]`

## fold

**Behaviour**
- Each largest constant part becomes one bare C. → `folds_largest_constant_parts`
- Parts with a variable, no free constant or no operator stay. → `other_parts_stay`
- A part folds unless a label in it is used outside it. → `label_used_elsewhere_does_not_fold`
- A fixed label is a value, so it folds like a number. → `fixed_label_folds_like_a_number`
- keep never folds a spec'd label; default does. → `modes_with_specs`
- Folds in the given library. → `folds_in_given_library`
- An unchanged Expression comes back as itself. → `unchanged_expression_is_returned_itself[fold]`, `unchanged_expression_is_returned_itself[fold-none]`

**Guarantees**
- The parameter count never grows. → `parameter_count_never_grows`

**Edge cases**
- mode='none' returns the tokens as given, unparsed. → `mode_none_returns_input_as_given`

**Raises**
- TypeError, ExpressionParseError, ValueError: bad expr or mode. → `fold_invalid_input_raises`

**Regressions**
- An unknown symbol was folded away like a number. → `fold_invalid_input_raises[unknown-variable]`, `fold_invalid_input_raises[unknown-function]`

## SimplificationRules, SimplificationRules.build, SimplificationRules.to_dict, SimplificationRules.from_dict, SimplificationRules.__repr__

**Behaviour**
- Custom rules replace the default ones; they may use RELATIONS and spec bounds. → `custom_rules_replace_default`, `custom_rules_can_use_relations`, `custom_rules_see_spec_bounds`
- Base `from_dict` rebuilds the class from JSON. → `rules_round_trip_through_json`
- `repr` is ClassName(key=value, ...). → `repr_lists_settings`

**Raises**
- KeyError, ImportError, TypeError, NotImplementedError: bad dicts. → `rules_invalid_raises`

## DefaultRules, DefaultRules.build, DefaultRules.to_dict, DefaultRules.from_dict

**Behaviour**
- `to_dict` gives rules_class, exclude and match_limit; `from_dict` rebuilds it. → `rules_round_trip_through_json`
- A dict saved before match_limit existed loads with the default. → `dict_without_match_limit_uses_default`
- A rule with more matches than match_limit is skipped in a step; None skips none. → `match_limit_skips_busy_rules`
- One step saturates the identities together with division. → `one_step_applies_identities_after_division`

**Raises**
- ValueError: unknown group; KeyError: no exclude. → `rules_invalid_raises`

## ConstTree, ConstTree.leaf, ConstTree.node1, ConstTree.node2, EggExpr, EggExpr.var, EggExpr.c, EggExpr.op, EggExpr.fn

**Behaviour**
- Building blocks for custom rules. → `custom_rules_can_use_relations`, `custom_rules_see_spec_bounds`
