# SRToolkit.utils.grammar.constraints

Tests: `tests/utils/grammar/test_constraints.py`

Not tested anywhere, on purpose: the exact wording of error messages (tests match the key words a
user needs). The built-in constraints are checked through the languages they produce (every complete
derivation of a small grammar), not through hand-built `ExpansionContext` objects. That every
constraint must allow a rule is covered in the grammar module's tests, and `Derivation.generate`
raising `RuntimeError` on a dead end in `tests/utils/grammar/test_derivation.py`. Loading a
constraint saved with `_bundle` is covered in
`tests/test_bundle.py::test_grammar_from_dict_binds_bundled_constraint`. Expression
constraints in grammars are covered in `tests/utils/grammar/test_grammar.py`. The mutation survivors
of the review on error wording (`GrammarConstraint.from_dict`) are accepted.

## AncestorInfo, ExpansionContext, ExpansionContext.depth, ExpansionContext.count, ExpansionContext.rule_count, ExpansionContext.inside, ExpansionContext.aggregate

**Behaviour**
- `allows` sees the documented fields (nonterminal, steps, parent rule, child index, ancestors, siblings, frontier size, local, global). → `context_describes_the_slot`
- `aggregate` computes finished parts once. → `finished_parts_are_not_computed_again`

**Guarantees**
- The context objects are read-only. → `context_is_read_only`
- `depth`, `count`, `rule_count`, `inside` and `aggregate` agree with a walk over the tree. → `reports_what_the_tree_holds`

**Edge cases**
- `rule_count`: equal rules count together, another lhs, weight or name does not. → `rule_count_compares_whole_rules`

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

## MaxDepth, MaxDepth.to_dict, MaxDepth.from_dict, MaxDepth.allows

**Behaviour**
- `MaxDepth(k)` yields the trees of height at most k (k = 0, 1, 2). → `max_depth_language`
- Round trip. → `builtin_round_trips[max-depth]`

**Raises**
- ValueError: negative or non-int limit. → `invalid_argument_raises[depth-negative]`, `invalid_argument_raises[depth-float]`, `invalid_argument_raises[depth-str]`

**Regressions**
- A negative limit acted as 0; a string failed mid-derivation. → `invalid_argument_raises[depth-negative]`, `invalid_argument_raises[depth-str]`

## MaxNodes, MaxNodes.to_dict, MaxNodes.from_dict, MaxNodes.allows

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
