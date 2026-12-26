# SRToolkit.utils.grammar.derivation

Tests: `tests/utils/grammar/test_derivation.py`

Not tested anywhere, on purpose: the exact wording of error messages (tests match the key words a
user needs, e.g. `complete`, the non-terminal name, `max_steps`). The `ExpansionContext` fields a
constraint sees and the constraint scope are covered in `tests/utils/grammar/test_constraints.py`.

## Derivation

**Behaviour**
- Constraint state (global and local) is fresh for every derivation. → `constraint_state_is_per_derivation`
- `Derivation(g, nt)` derives from `nt`; `initial_local` receives `nt`. → `derivation_starts_from_given_nonterminal`

**Not tested, on purpose**
- Same seed gives the same samples. (covered: `tests/utils/grammar/test_grammar.py`, `generate_one_reproducible_with_np_seed`)
- `sample` and `generate` draw from `rng`. (covered: `tests/utils/grammar/test_grammar.py`, `generate_one_draws_from_rng`)

## DerivationError

**Behaviour**
- Raised for dead ends and the step limit, not for misuse. → `failures_raise_derivation_error`, `misuse_raises_runtime_error`

**Not tested, on purpose**
- `generate_one` retries it; others propagate. (covered: `test_grammar.py`, `generate_one_retries_only_derivation_errors`)

## Derivation.complete

**Behaviour**
- True only once the last open non-terminal has been expanded. → `complete_only_after_last_nonterminal_expanded`

## Derivation.options

**Behaviour**
- Rules of the leftmost open non-terminal, in the order added. → `options_are_leftmost_rules_in_grammar_order`
- Only rules every constraint allows; empty at a dead end. → `options_filtered_by_all_constraints`

**Raises**
- RuntimeError: the derivation is already complete. → `misuse_raises_runtime_error[options-complete]`

**Not tested, on purpose**
- Constraints are consulted only for rules in their scope. (covered: `test_constraints.py`, `scope_limits_where_allows_is_consulted`)
- Later constraints are skipped once one rejects. (decided: shortcut is not a contract)

## Derivation.apply

**Behaviour**
- The leftmost open non-terminal is expanded first. → `parse_tree_records_leftmost_derivation`
- Constraints are not checked by `apply`. → `apply_does_not_check_constraints`
- `update`'s i-th child state becomes the local of the i-th child. → `update_child_states_reach_children_in_order`

- `update` sees the slot and tree as before the rule. → `update_sees_slot_before_application`

**Raises**
- ValueError: the rule's lhs is not the open non-terminal. → `apply_invalid_rule_raises[wrong-lhs]`
- RuntimeError: `update` returns the wrong number of child states. → `apply_invalid_rule_raises[update-wrong-child-count]`
- RuntimeError: the derivation is already complete. → `misuse_raises_runtime_error[apply-complete]`

**Regressions**
- A failed apply left children attached to the tree. → `failed_apply_leaves_derivation_unchanged`

## Derivation.undo

**Behaviour**
- A parse tree returned before does not change. → `undo_does_not_change_a_returned_parse_tree`

**Guarantees**
- After any mix of steps and undos, options, states, counts and `aggregate` are as in a new derivation with the rules left. → `undo_equals_never_applied`

**Edge cases**
- A finished part that is changed and finished again is not remembered as it was. → `undo_inside_a_finished_part`

**Raises**
- RuntimeError, ValueError: more steps than were applied, or a negative number; nothing is taken back. → `undo_invalid_steps_raise`

**Not tested, on purpose**
- Constraints that change their state in place. (decided: not allowed)

## Derivation.sample

**Behaviour**
- Picks among allowed rules by weight; rejected and weight-0 rules never. → `sample_follows_weights_of_allowed_rules`
- The same seed picks the same rules as NumPy's `choice` with the weights. → `sample_draws_as_numpy_choice`

**Raises**
- DerivationError: no allowed rule is left. → `failures_raise_derivation_error[sample-no-options]`
- DerivationError: all allowed rules have weight 0 (was ZeroDivisionError). → `failures_raise_derivation_error[sample-only-zero-weight]`
- RuntimeError: the derivation is already complete. → `misuse_raises_runtime_error[sample-complete]`

## Derivation.generate

**Behaviour**
- Continues from the current state, keeping earlier rules. → `generate_continues_from_current_state`
- The limit counts only this call's steps; negative is unlimited. → `generate_completes_within_step_limit`

**Raises**
- DerivationError: dead end. → `failures_raise_derivation_error[generate-dead-end]`
- DerivationError: step limit reached. → `failures_raise_derivation_error[generate-step-limit]`

**Not tested, on purpose**
- The default step limit. (decided: default not pinned)

## Derivation.to_token_list

**Raises**
- RuntimeError: the derivation is incomplete. → `misuse_raises_runtime_error[tokens-incomplete]`

**Not tested, on purpose**
- Token order for a complete derivation. (covered: `parse_tree_records_leftmost_derivation`)

## Derivation.to_parse_tree

**Behaviour**
- Tree rooted at the start symbol, rules in application order, same tokens. → `parse_tree_records_leftmost_derivation`

**Raises**
- RuntimeError: the derivation is incomplete. → `misuse_raises_runtime_error[tree-incomplete]`

**Not tested, on purpose**
- The tree validates against the grammar. (covered: `tests/utils/grammar/test_grammar.py`, `validate_accepts_sampled_derivations`)
