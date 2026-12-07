# SRToolkit.utils.grammar.constraints

Tests: `tests/utils/grammar/test_constraints.py`

Not tested anywhere, on purpose: the exact wording of error messages (tests match the key words a
user needs). The built-in constraints are checked through the languages they produce (every complete
derivation of a small grammar), not through hand-built `ExpansionContext` objects. That every
constraint must allow a rule is covered in the grammar module's tests, and `Derivation.generate`
raising `RuntimeError` on a dead end in `tests/utils/grammar/test_derivation.py`. Loading a
constraint saved with `_bundle` is covered in
`tests/test_bundle.py::test_grammar_from_dict_binds_bundled_constraint`. The mutation survivors of
the review are accepted: 17 on error wording (`GrammarConstraint.from_dict`, the
`DimensionalConsistency` constructor checks and `from_dict`, two in `_tokens_unit`, four in
`_shape`) and 5 in `_required` plus its 4096-entry cache (internal memo).

## AncestorInfo, ExpansionContext

**Behaviour**
- `allows` sees the documented fields (nonterminal, steps, parent rule, child index, ancestors, siblings, frontier size, local, global). → `context_describes_the_slot`

**Guarantees**
- The context objects are read-only. → `context_is_read_only`

## GrammarConstraint

**Behaviour**
- The base constraint filters nothing. → `default_constraint_filters_nothing`

## GrammarConstraint.initial_local, GrammarConstraint.initial_global

**Behaviour**
- Both are `None` by default and reach `allows` as such. → `context_describes_the_slot`
- A subclass override is what `allows` receives for the first slot. → `default_update_passes_local_and_keeps_global`

## GrammarConstraint.allows

**Behaviour**
- Consulted only inside the `nonterminals` / `rule_names` scope. → `scope_limits_where_allows_is_consulted`
- A dead end (no allowed rule) makes `generate_one` return None, up to `max_retries`. → `layered_grammar_dead_end`

**Not tested, on purpose**
- "Every constraint must allow a rule." (covered) the grammar module's tests

## GrammarConstraint.update

**Behaviour**
- Default: every child gets the slot's local, global is kept. → `default_update_passes_local_and_keeps_global`

**Edge cases**
- `update` also runs for rules applied outside the scope. → `update_runs_outside_scope`

## GrammarConstraint.to_dict, GrammarConstraint.from_dict

**Behaviour**
- Base `from_dict` rebuilds every built-in constraint from JSON. → `builtin_round_trips`
- A user class loads by its class path without registration, and `to_dict` stores only the path. → `user_defined_constraint_round_trips`

**Raises**
- KeyError: no `constraint_class` key. → `from_dict_invalid_raises[no-class-key]`
- ImportError: class path not importable. → `from_dict_invalid_raises[unimportable]`
- TypeError: not a constraint, or the abstract base. → `from_dict_invalid_raises[wrong-kind]`, `from_dict_invalid_raises[base-class]`
- NotImplementedError: subclass without its own `from_dict`. → `from_dict_invalid_raises[no-override]`

**Regressions**
- The scope (`nonterminals`, `rule_names`) was dropped by `to_dict` / `from_dict`. → `scope_survives_round_trip`

## MaxDepth, MaxDepth.to_dict, MaxDepth.from_dict, MaxDepth.initial_local, MaxDepth.allows, MaxDepth.update

**Behaviour**
- `MaxDepth(k)` yields the trees of height at most k (k = 0, 1, 2). → `max_depth_language`
- Round trip. → `builtin_round_trips[max-depth]`

**Raises**
- ValueError: negative or non-int limit. → `invalid_argument_raises[depth-negative]`, `invalid_argument_raises[depth-float]`, `invalid_argument_raises[depth-str]`

**Regressions**
- A negative limit acted as 0; a string failed mid-derivation. → `invalid_argument_raises[depth-negative]`, `invalid_argument_raises[depth-str]`

## MaxNodes, MaxNodes.to_dict, MaxNodes.from_dict, MaxNodes.initial_global, MaxNodes.allows, MaxNodes.update

**Behaviour**
- `MaxNodes(n)` yields the trees with at most n rule applications. → `max_nodes_language`
- Open slots count as nodes still to be applied. → `max_nodes_counts_open_slots`
- Round trip. → `builtin_round_trips[max-nodes]`

**Edge cases**
- `MaxNodes(0)` allows nothing; `MaxNodes(1)` allows a single rule. → `max_nodes_language[0]`, `max_nodes_language[1]`

**Raises**
- ValueError: negative limit. → `invalid_argument_raises[nodes-negative]`

**Regressions**
- A negative limit was accepted. → `invalid_argument_raises[nodes-negative]`

## MaxOccurrences, MaxOccurrences.to_dict, MaxOccurrences.from_dict, MaxOccurrences.initial_global, MaxOccurrences.allows, MaxOccurrences.update

**Behaviour**
- Occurrences in the whole expression stay at most the limit, also across branches. → `max_occurrences_language[chain-2]`, `max_occurrences_language[across-branches]`
- Round trip. → `builtin_round_trips[max-occurrences]`

**Edge cases**
- Limit 0 forbids the symbol. → `max_occurrences_language[chain-0]`

**Raises**
- ValueError: negative or non-int limit. → `invalid_argument_raises[occurrences-negative]`, `invalid_argument_raises[occurrences-float]`

**Regressions**
- A rule that adds several occurrences could push the count past the limit. → `max_occurrences_language[two-per-rule]`
- A negative or non-int limit was accepted. → `invalid_argument_raises[occurrences-negative]`, `invalid_argument_raises[occurrences-float]`

## NoNested, NoNested.to_dict, NoNested.from_dict, NoNested.initial_local, NoNested.allows, NoNested.update

**Behaviour**
- A group symbol is forbidden anywhere below a group symbol (also across group members, not beside it). → `no_nested_options`
- A single string and a list both work and round trip. → `builtin_round_trips[no-nested-str]`, `builtin_round_trips[no-nested-list]`

**Edge cases**
- Every child of a group rule counts as inside the group. → `no_nested_marks_every_child_of_a_group_rule`

**Raises**
- ValueError: empty group. → `invalid_argument_raises[nested-empty]`

**Regressions**
- An empty group was accepted and did nothing. → `invalid_argument_raises[nested-empty]`

## DimensionalConsistency

**Behaviour**
- The allowed rules at a slot follow the required-unit table (same unit, multiply, divide, power, exponent, dimensionless functions, pass-through). → `dc_allowed_rules`
- Everything generated passes `ConsistentUnits`. → `dc_generated_expressions_pass_consistent_units`
- Same for random units and targets reachable from the variables. → `generated_expressions_pass_consistent_units_property`
- An unreachable target generates nothing. → `dc_impossible_target_generates_nothing`

**Guarantees**
- Unit mappings are stored as dict copies; no constants gives `{}`. → `dc_attributes_are_copies`

**Raises**
- TypeError: a unit that is not a `Unit`, naming the argument. → `dc_init_rejects_non_units`
- ValueError: missing or unknown unit keys, all listed. → `dc_init_value_errors_list_every_problem`
- ValueError: a rule shape it cannot judge, once it is a candidate. → `dc_unsupported_rule_raises_when_candidate`
- ValueError: ambiguous grammar (a finished child reparses differently). → `dc_ambiguous_grammar_raises`

**Edge cases**
- An unsupported rule that is never a candidate is ignored. → `dc_unreached_unsupported_rule_is_ignored`

## DimensionalConsistency.to_dict, DimensionalConsistency.from_dict

**Behaviour**
- Round trip. → `builtin_round_trips[dim-consistency]`

**Raises**
- ValueError: missing library (written by an earlier version), bad unit, bad library version. → `dc_from_dict_errors[no-library]`, `dc_from_dict_errors[bad-unit]`, `dc_from_dict_errors[bad-library]`
- KeyError: missing `target_unit`. → `dc_from_dict_errors[no-target]`

**Edge cases**
- Unknown keys are ignored. → `dc_from_dict_ignores_extra_keys`

## DimensionalConsistency.initial_local, DimensionalConsistency.allows, DimensionalConsistency.update

**Behaviour**
- Through `dc_allowed_rules` and the generation tests. → `dc_allowed_rules`
