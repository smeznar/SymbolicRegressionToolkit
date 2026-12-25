# SRToolkit.approaches.GP

Tests: `tests/approaches/test_GP.py`

`run` is `Approach.run` (tests in `tests/approaches/test_approach.py`). Whole runs are tested under
`GeneticProgramming.start`, without the refit after a run, which is slow and not part of the search.

## GeneticProgramming

**Behaviour**
- Saving and loading keeps every option. → `dict_round_trip_keeps_every_option`
- With `combine_operations` the probabilities may sum to more than 1. → `combined_operations_may_sum_to_more_than_1`
- Steady state does not limit `elites`. → `steady_state_does_not_limit_elites`

**Edge cases**
- Probabilities that exceed 1 only by a rounding error are valid. → `rounded_probabilities_are_accepted`

**Raises**
- ValueError for an unknown choice, or a size, limit, probability or sum of probabilities out of range. → `invalid_options_raise`

## GeneticProgramming.adapt, GeneticProgramming.adaptation_scope

**Behaviour**
- Takes the task's reference grammar. → `uses_the_reference_grammar`

**Not tested, on purpose**
- Without a reference grammar, the library's generic one. (covered: `tests/test_background_knowledge.py`)
- The value of `adaptation_scope`; what each scope does. (covered: `tests/approaches/test_approach.py`)

## GeneticProgramming.sample

**Behaviour**
- Samples stay within `max_depth` and `max_length`, limits included. → `stays_within_the_limits`
- Labelled constants become bare. → `labelled_constants_become_bare`
- Constants stay within narrow bounds. → `constants_stay_within_narrow_bounds`
- A failed attempt is repeated. → `failed_samples_are_drawn_again`
- Redundant brackets are dropped. → `redundant_brackets_of_the_grammar_are_dropped`
- `init` and `init_depth` decide the shape of the tree.
  → `init_builds_trees_of_the_given_depths`, `half_and_half_mixes_full_and_grow`
- `"grow"` picks the symbols of the library uniformly. → `grow_picks_symbols_uniformly`
- Evolved constants come from the task's prior, whatever makes them.
  → `constants_are_drawn_from_the_prior`, `new_constants_are_numbers`

**Raises**
- ValueError when the grammar gives no valid expression. → `grammar_without_valid_expressions_raises`
- RuntimeError without `adapt`. → `without_adapt_raises`

## GeneticProgramming.subtree_crossover

**Behaviour**
- Swaps one subtree of each parent; the parents do not change. → `p_inner_node_chooses_the_cut`
- `p_inner_node` chooses between inner nodes and leaves. → `p_inner_node_chooses_the_cut`

**Edge cases**
- A parent that is a single leaf. → `p_inner_node_chooses_the_cut`

## GeneticProgramming.subtree_mutation

**Behaviour**
- Replaces one subtree with a sample; the parent does not change. → `mutation_replaces_one_subtree_with_a_sample`

## GeneticProgramming.point_mutation

**Behaviour**
- Swaps one symbol for another of its kind; the parent does not change. → `point_mutation_changes_one_symbol`
- An evolved constant moves by about 10%, within the bounds. → `point_mutation_moves_a_number`

**Edge cases**
- The library has no other symbol. → `point_mutation_changes_one_symbol`
- A number that is a symbol of the library. → `named_constants_do_not_move`

## GeneticProgramming.hoist_mutation

**Behaviour**
- Returns a subtree; the parent does not change. → `hoist_mutation_returns_a_subtree`

## GeneticProgramming.shrink_mutation

**Behaviour**
- Replaces a subtree with a leaf; the parent does not change. → `shrink_mutation_puts_in_a_leaf`

## GeneticProgramming.operations

**Behaviour**
- An added operation gets its number of parents and its probability `p_<name>`. → `probabilities_choose_the_operation`
- All operations keep the symbols of a custom library. → `operations_keep_custom_symbols`

## GeneticProgramming.select

**Behaviour**
- The best of `tournament_size` random expressions, also if all errors are `inf`. → `best_of_the_tournament_wins`
- Roulette and rank use the documented weights. → `roulette_and_rank_follow_their_weights`
- `parsimony` counts for parents, not for elites. → `parsimony_changes_parents_not_elites`

**Edge cases**
- Roulette and rank when all errors are `inf`. → `population_without_errors`

## GeneticProgramming.start

**Behaviour**
- The seed decides the run; NumPy's global state does not. → `seed_decides_the_run`
- Finds an easy formula with the defaults. → `solves_nguyen_1`

**Guarantees**
- A stopped and extended run equals an uninterrupted one. → `extended_run_equals_a_full_one`

**Raises**
- RuntimeError without `adapt`. → `without_adapt_raises`
- ValueError for an invalid probability of an added operation, or sum with it.
  → `invalid_probability_of_an_added_operation_raises`

## GeneticProgramming.ask

**Behaviour**
- The first generation has `population_size` samples. → `first_generation_is_sampled`
- Later ones have `population_size - elites` children. → `elites_are_kept_and_not_proposed`
- Operations are drawn by probability; the rest copies a parent. → `probabilities_choose_the_operation`
- Other fixed constants make another expression. → `different_fixed_constants_are_not_repeats`
- Repeats and rejected children are skips. → `repeats_and_rejected_children_are_skipped`
- A child over a limit is replaced by the parent in its place. → `child_over_a_limit_becomes_its_own_parent`
- `combine_operations` applies operations in turn, each with its own chance.
  → `combined_operations_act_on_one_child`, `combined_operations_have_their_own_chance`
- `retry_repeats` replaces repeats, up to a limit. → `retry_replaces_repeats_up_to_a_limit`

**Edge cases**
- A too large child of an operation without operands. → `too_large_child_without_a_parent_is_replaced`
- A second child without a free place is dropped. → `unpaired_child_is_dropped`

**Not tested, on purpose**
- `retry_repeats` in the first generation and for copied parents. (rare; the limit itself is tested)

## GeneticProgramming.tell

**Behaviour**
- The new population is the elites and the proposed expressions. → `elites_are_kept_and_not_proposed`
- Steady state drops the worst expression and adds no duplicates.
  → `steady_state_replaces_the_worst`, `steady_state_starts_without_duplicates`, `steady_state_compares_stored_forms`

**Edge cases**
- Missing and `nan` errors become `inf`. → `missing_and_nan_errors_become_inf`
