# SRToolkit.dataset.background_knowledge

Tests: `tests/test_background_knowledge.py`

Not tested anywhere, on purpose: the exact wording of error messages (tests match the argument or token a
user needs, e.g. `samplers`, `constant_bounds`, `X_9`), including the "got <type>" part.

## VariableInfo

**Behaviour**
- Instances are frozen. → `instances_are_frozen[VariableInfo]`
- Equal fields give equal records with equal hashes. → `equal_fields_are_equal_and_hashable`

**Raises**
- TypeError: a field of the wrong type, naming the field. → `wrong_field_type_raises`

## VariableInfo.to_dict, VariableInfo.from_dict

**Behaviour**
- `to_dict` gives name, description and `unit.to_dict()` or `None`. → `variable_info_to_dict_layout`
- `from_dict(to_dict())` through JSON gives an equal record. → `dict_round_trip_through_json`

**Edge cases**
- Missing keys take their defaults; unknown keys and a `None` unit are accepted. → `from_dict_fills_defaults_and_ignores_unknown_keys`

**Raises**
- TypeError / ValueError: a malformed saved record. → `from_dict_rejects_malformed`

## VariableInfo.describe

**Behaviour**
- `"<name>: <description> [<unit>]"` with empty parts left out. → `describe_leaves_out_empty_fields`

**Edge cases**
- A dimensionless unit is written `[1]`. → `describe_leaves_out_empty_fields[dimensionless]`

## BackgroundKnowledge

**Behaviour**
- `samplers` (mapping or list) become a tuple in variable order; `None` stays. → `samplers_become_tuple_in_variable_order`
- A (low, high) pair, in a list or mapping, becomes UniformSampling. → `sampler_pairs_become_uniform_sampling`
- `constant_bounds` become a tuple of two floats. → `constant_bounds_become_floats`
- Unset prior/bounds of `default_constant` come from `uniform_default`. → `default_constant_is_completed`
- `constant_bounds` does not follow `default_constant.bounds`. → `constant_bounds_unchanged_by_default_constant`
- Constraints become a set-up tuple in the given order. → `constraints_are_set_up_tuple_in_order`
- `variables` / `named_constants` are re-keyed in library order. → `info_mappings_in_library_order`
- A grammar with symbols, brackets and numbers is accepted. → `reference_grammar_with_brackets_and_numbers_accepted`

**Guarantees**
- Instances are frozen. → `instances_are_frozen[BackgroundKnowledge]`
- Later changes to the inputs don't leak; constraints are set-up copies. → `inputs_are_not_shared`
- Equality is identity; compare with `to_dict()`. → `equality_is_identity`

**Edge cases**
- A library without variables takes empty samplers. → `zero_variable_library_accepts_empty_samplers`
- A point-mass pair (1, 1) is accepted. (detail) → `sampler_pairs_become_uniform_sampling[point-mass]`

**Raises**
- ValueError: samplers, keys, bounds, default spec or grammar tokens invalid. → `invalid_value_raises`
- ValueError: a reversed, infinite or NaN pair. → `invalid_value_raises[pair-reversed]`, `invalid_value_raises[pair-infinite]`, `invalid_value_raises[pair-nan]`
- TypeError: a non-numeric pair or one of three values. → `wrong_type_message_names_argument[pair-strings]`, `wrong_type_message_names_argument[pair-three-values]`
- ValueError: a constraint with tokens not in the library (from its setup). → `constraint_with_unknown_token_raises`
- TypeError: an argument of the wrong type, naming it. → `wrong_type_raises`

**Regressions**
- Some type errors did not name the argument; a set of samplers was accepted. → `wrong_type_message_names_argument`
- `NoNesting` with an unknown token was accepted silently. → `constraint_with_unknown_token_raises[no-nesting]`

**Not tested, on purpose**
- Changing `variables` / `named_constants` in place after construction. (decided: misuse)
- Which error comes first when several arguments are wrong. (decided: not a contract)

## BackgroundKnowledge.sampling_grammar

**Behaviour**
- Returns `reference_grammar` and logs the choice at INFO. → `sampling_grammar_returns_reference_and_logs`
- Without one, the grammar of `Grammar.from_symbol_library`. → `sampling_grammar_defaults_to_library_grammar`

## BackgroundKnowledge.describe

**Behaviour**
- All sections in the documented order, no trailing newline. → `describe_full_layout`
- Free-constant line only with a const symbol; prior shown if not uniform. → `describe_free_constant_line`

**Edge cases**
- Empty sections, empty target and empty infos are left out. → `describe_omits_empty_sections`
- Variables without info are left out of "Variables:". → `describe_omits_empty_sections[partial-variables]`

## BackgroundKnowledge.priors

**Behaviour**
- One summary per hint, in order; same kind not merged; `[]` without hints. → `priors_are_summaries_in_order`

## BackgroundKnowledge.to_dict, BackgroundKnowledge.from_dict

**Behaviour**
- `format_version` 1 plus one key per field, nested as their own `to_dict`. → `to_dict_layout`
- `default_constant` key left out when equal to the uniform default. → `to_dict_writes_default_constant_only_when_not_uniform`
- `from_dict(to_dict())` through JSON has the same `to_dict()`. → `round_trip_equal_in_content`

**Edge cases**
- A missing `format_version` reads as 1; unknown keys are ignored. → `from_dict_tolerates_missing_version_and_unknown_keys`

**Raises**
- ValueError / KeyError / ImportError: bad version or bounds, no library, bad class. → `from_dict_rejects_bad_dicts`

**Regressions**
- A format-1 dict saved before units and named constants loads. → `from_dict_loads_dicts_saved_before_units`

**Not tested, on purpose**
- Fallbacks for other missing keys (bounds, constraints, variables). (decided: hand-written configs)
