# SRToolkit.utils.expression_constraints

Tests: `tests/utils/test_expression_constraints.py`

Not tested anywhere, on purpose: the wording of messages beyond the documented phrases (decided);
a non-finite number exponent such as `X_0 ^ inf` in ConsistentUnits (decided: treated as not a
number); a subclass `from_dict` given a foreign `constraint_class` (decided: users load through
`ExpressionConstraint.from_dict`); token-only constraints never parse malformed token lists
(decided: unspecified); the `is`/`are` wording of the RequiredVariables setup error (decided: left
unpinned); the allow-negative branch of the limit validation (decided: note for the Evaluator and
ParameterEstimator reviews).

## ExpressionConstraint, ExpressionConstraint.setup, ExpressionConstraint.pre_check, ExpressionConstraint.post_check

**Behaviour**
- An unimplemented check passes with `implemented=False`. → `unimplemented_check_reports_not_implemented`
- Token list and Expression give the same `pre_check` result. → `token_list_and_expression_give_same_result`
- Tree-reading checks raise `ExpressionParseError` on a malformed list. → `tree_constraints_raise_parse_error_on_malformed_expression`

**Guarantees**
- Checks leave the token list, the tree and the model unchanged. → `checks_do_not_modify_input`
- Checks parse with the set-up library, not the default one. → `checks_read_tokens_with_the_set_up_library`

**Edge cases**
- `symbol_library` is None before setup; a second setup replaces it. → `setup_stores_and_replaces_library`

**Raises**
- RuntimeError: an implemented built-in check before `setup`. → `builtin_checks_raise_before_setup`

## ExpressionConstraint.describe, ExpressionConstraint.summary

**Behaviour**
- Built-ins give the documented phrase and the kind + `to_dict` record. → `builtin_describe_and_summary`

**Edge cases**
- The base versions render the `to_dict` entries; kind is the snake-cased class name. → `default_describe_and_summary_from_to_dict`

**Regressions**
- Text used the plural for a count, limit or number of points of 1. → `singular_wording_for_one`

## ExpressionConstraint.to_dict, ExpressionConstraint.from_dict

**Behaviour**
- `to_dict` gives the class path and the documented arguments. → `to_dict_exact_form`
- Base `from_dict` rebuilds the class from JSON, not set up. → `json_round_trip_via_base_from_dict`
- A user-defined constraint loads by its path and works. → `custom_constraint_round_trips_without_setup`
- Subclass `from_dict` raises KeyError / ValueError / TypeError as documented. → `subclass_from_dict_error_contract`

**Edge cases**
- Every `from_dict` ignores keys it does not use. → `from_dict_ignores_extra_keys`
- A `MaxTokens` saved by version 2.0 loads as a `MaxTreeSize`, with a warning. → `saved_max_tokens_loads_as_max_tree_size`

**Raises**
- ImportError: class path not importable, or module without the class. → `base_from_dict_error_contract[not-importable]`, `base_from_dict_error_contract[unknown-class]`
- TypeError: not an ExpressionConstraint subclass, or the base class itself. → `base_from_dict_error_contract[grammar-constraint]`, `base_from_dict_error_contract[base-class]`
- NotImplementedError: the class does not override `from_dict`. → `base_from_dict_error_contract[no-from_dict]`
- KeyError: no `constraint_class` key. → `base_from_dict_error_contract[no-class-key]`

## MaxConstants, MaxConstants.pre_check, MaxConstants.describe, MaxConstants.to_dict, MaxConstants.from_dict, MaxTreeDepth, MaxTreeDepth.pre_check, MaxTreeDepth.describe, MaxTreeDepth.to_dict, MaxTreeDepth.from_dict, MaxTreeSize, MaxTreeSize.pre_check, MaxTreeSize.describe, MaxTreeSize.to_dict, MaxTreeSize.from_dict

**Behaviour**
- Constants: bare ones count each, labelled ones once, in the library's const symbol. → `max_constants_pre_check`
- Tree height (leaf = 1) is checked against the limit. → `max_tree_depth_pre_check`
- Tree nodes, brackets excluded, are counted against the limit. → `max_tree_size_pre_check`

**Guarantees**
- With limit 0 the amount equals the documented measure. → `amounts_match_reference_measures`

**Edge cases**
- A limit of 0 forbids everything; a count at the limit passes. → `max_constants_pre_check[zero-forbids]`, `max_tree_depth_pre_check[at-limit]`
- A numpy integer limit is accepted and stored as int. → `limit_constructors_accept_numpy_int`

**Raises**
- ValueError: a limit that is not a non-negative int. → `limit_constructors_reject_invalid_limits`

## RequiredVariables.setup, RequiredVariables, RequiredVariables.pre_check, RequiredVariables.describe, RequiredVariables.to_dict, RequiredVariables.from_dict

**Behaviour**
- Missing variables are listed in order and counted in the amount. → `required_variables_pre_check`
- `variables` is a tuple without duplicates, or None for all. → `required_variables_normalises_variables`
- `max_size` limits the nodes; missing variables are reported first. → `required_variables_max_size`

**Edge cases**
- With None the order is the library's, not sorted. → `required_variables_pre_check[library-order-not-sorted]`

**Raises**
- ValueError: `setup` with a name that is not a variable. → `required_variables_setup_rejects_non_variables`
- ValueError: a `max_size` that is not a non-negative int. → `limit_constructors_reject_invalid_limits`

**Regressions**
- An empty `variables` sequence was accepted. → `required_variables_rejects_empty`

## MaxSymbolCount, MaxSymbolCount.pre_check, MaxSymbolCount.describe, MaxSymbolCount.to_dict, MaxSymbolCount.from_dict, NoNesting, NoNesting.pre_check, NoNesting.describe, NoNesting.to_dict, NoNesting.from_dict, MaxSymbolCount.setup, NoNesting.setup

**Behaviour**
- Occurrences of the group are summed and checked against the limit. → `max_symbol_count_pre_check`
- A group symbol below a group symbol fails; amount counts them. → `no_nesting_pre_check`
- A group with `C` and other symbols counts both. → `checks_read_tokens_with_the_set_up_library[MaxSymbolCount]`
- Nesting in a right operand counts. → `no_nesting_pre_check[right-operand]`
- A constant matches only when `C` is in the group. → `no_nesting_pre_check[const-not-in-group]`, `no_nesting_pre_check[const-alone-in-group]`
- `symbols` is stored as a frozenset; a string is one token. → `group_constraints_store_frozenset`
- `setup` accepts brackets, numbers and labelled constants. → `group_constraints_setup_accepts_any_parsable_token`

**Raises**
- ValueError: an empty group. → `group_constraints_reject_empty_group`
- ValueError: `setup` with tokens no expression over the library can contain. → `group_constraints_setup_rejects_unknown_tokens`

**Regressions**
- A listed labelled constant counted each occurrence. → `max_symbol_count_counts_listed_labelled_constant_once`
- A misspelt token was accepted and silently never matched. → `group_constraints_setup_rejects_unknown_tokens`
- Three or more symbols were joined with a bare 'and'. → `max_symbol_count_describe_lists_three_symbols`
- A listed labelled constant never matched in NoNesting. → `no_nesting_matches_listed_labelled_constant`

## OutputBounds, OutputBounds.setup, OutputBounds.post_check, OutputBounds.describe, OutputBounds.summary, OutputBounds.to_dict, OutputBounds.from_dict

**Behaviour**
- Outputs outside [lower, upper] fail; the amount is the largest gap. → `output_bounds_post_check`
- Per-point bounds apply pointwise; -inf there means no bound. → `output_bounds_per_point_bounds`, `output_bounds_post_check[per-point-upper]`
- Bounds and points are stored as floats; infinite scalar bounds become None. → `output_bounds_constructor_normalises_bounds`
- `setup` rejects points whose columns differ from the variables. → `output_bounds_setup_rejects_column_mismatch`

**Edge cases**
- `lower == upper` is accepted; a value on a bound passes. → `output_bounds_constructor_normalises_bounds[equal-bounds]`, `output_bounds_post_check[on-bound-inclusive]`

**Raises**
- ValueError: bad points, NaN or wrong-length bounds, crossed or missing bounds, naming the argument. → `output_bounds_constructor_rejects_invalid`
- ValueError: `setup` with a column mismatch. → `output_bounds_setup_rejects_column_mismatch`

**Regressions**
- `describe` misphrased per-point bounds. → `output_bounds_describe_per_point`
- An empty interval (`upper=-inf`, `lower=+inf`) was accepted. → `output_bounds_rejects_empty_interval`

## ConsistentUnits.from_background_knowledge, ConsistentUnits.setup, ConsistentUnits, ConsistentUnits.pre_check, ConsistentUnits.describe, ConsistentUnits.to_dict, ConsistentUnits.from_dict

**Behaviour**
- Units follow the rules; the first conflict fails with amount 1. → `consistent_units_pre_check`
- Other conflicts name the subexpression and the units. → `consistent_units_conflict_message_names_subexpression_and_units`
- `from_background_knowledge` reads variable, target and named-constant units. → `consistent_units_from_background_knowledge`
- The unit dicts are copies; no named units gives `{}`. → `consistent_units_constructor_stores_copies`

**Guarantees**
- With every unit dimensionless, nothing conflicts. → `consistent_units_dimensionless_task_accepts_every_expression`

**Edge cases**
- A decimal exponent is read exactly (`X_1 ^ 0.1` is s^(1/10)). → `consistent_units_pre_check[exact-decimal-exponent]`
- A rule added to the library after setup is used. → `consistent_units_reads_unit_rules_at_each_check`

**Raises**
- TypeError: a unit that is not a Unit, naming the argument. → `consistent_units_constructor_rejects_non_units`
- ValueError: `setup` naming every unit that does not fit the library. → `consistent_units_setup_rejects_units_not_fitting_library`
- ValueError: background knowledge missing a unit. → `consistent_units_from_background_knowledge_errors`

## allowed_symbols, ExpressionConstraint.partial_check, ExpressionConstraint.allowed_symbols, MaxConstants.partial_check, MaxConstants.allowed_symbols, MaxTreeDepth.partial_check, MaxTreeDepth.allowed_symbols, MaxTreeSize.partial_check, MaxTreeSize.allowed_symbols, RequiredVariables.partial_check, RequiredVariables.allowed_symbols, MaxSymbolCount.partial_check, MaxSymbolCount.allowed_symbols, NoNesting.partial_check, NoNesting.allowed_symbols, ConsistentUnits.partial_check, ConsistentUnits.allowed_symbols

**Behaviour**
- What cannot follow is excluded already now (worked out by hand). → `symbols_excluded_by_hand`
- A larger valid expression is not ruled out either, whatever is still open. → `large_valid_expressions_stay_possible`

**Guarantees**
- On every expression up to a small size, with holes in all places: no valid one is ruled out, finished ones agree with `pre_check`, and the fast `allowed_symbols` equals trying every symbol. Except for units and RequiredVariables without `max_size`, what passes can also become valid. → `every_small_expression`

**Edge cases**
- Only a number can be the exponent of a base with a unit. → `number_exponent_can_still_follow`
- A `power(0)` function has no unit, whatever its argument. → `function_that_removes_the_unit`
- `OutputBounds` takes no part. → `output_bounds_takes_no_part`

**Raises**
- RuntimeError: before `setup`. → `setup_is_needed`

**Not tested, on purpose**
- Combining constraints, a missing hole and the base `partial_check`. (covered) `test_partial_expression.py::TestAllowedSymbols`
- A unit rule replaced in the library after a `partial_check`: the old result is still used. (decided: ignored)
