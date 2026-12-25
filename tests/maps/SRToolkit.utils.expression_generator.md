# SRToolkit.utils.expression_generator

Tests: `tests/utils/test_expression_generator.py`

Not tested anywhere, on purpose: the exact wording of error and warning messages (tests match the key words
a user needs, e.g. `expression_description`, `max_consecutive_generation_failures`).

## generate_n_expressions

**Behaviour**
- Accepts a grammar, a grammar string or a `SymbolLibrary`; a finite language is fully enumerated. → `finite_language_is_enumerated`
- Library samples are distinct and parse as infix. → `library_samples_are_unique_parseable_infix`
- Uniqueness is on the token list, not the joined string (regression: `['1','2']` and `['12']` collided). → `unique_keys_on_token_list`
- `unique=False` allows duplicates. → `unique_false_allows_duplicates`
- `max_expression_length` caps the token count, brackets not counted. → `max_expression_length_bounds_tokens`
- `max_expression_length <= 0` means no cap. → `nonpositive_max_length_is_unbounded`
- `max_derivation_steps` limits rule applications; negative means unlimited. → `max_derivation_steps_limits_rule_applications`
- `start=None` uses the grammar's start (regression: the default `'E'` overrode a `# start:` line); a value overrides it for every input. → `start_selects_nonterminal`
- An exhausted language warns and returns fewer expressions. → `exhausted_language_warns_and_returns_fewer`

**Guarantees**
- Same `np.random` seed gives the same output; `verbose` only shows progress. → `same_seed_same_output_regardless_of_verbose`

**Edge cases**
- `num_expressions <= 0` returns `[]`. → `nonpositive_num_expressions_returns_empty`
- More than 80 % invalid after 500 attempts warns once. → `invalid_ratio_warning_emitted_once`
- A valid sample resets the generation-failure count. → `generation_failure_counter_resets`
- A new sample resets the duplicate count. → `uniqueness_failure_counter_resets`
- Invalid attempts neither count as nor break a duplicate run. → `duplicate_run_ignores_invalid_attempts`
- An exception raised by a constraint reaches the caller. → `constraint_exception_propagates`

**Raises**
- RuntimeError: `max_consecutive_generation_failures` invalid attempts in a row (regression: bare `Exception`). → `consecutive_invalid_samples_raise`
- TypeError / ValueError: wrong input type, no start symbol, unknown start. → `invalid_input_raises`

**Not tested, on purpose**
- Progress-bar contents, and that the bar is closed when an exception passes through. (decided: display only)
- Warning `stacklevel`. (decided: not a contract)
- Signature defaults. (decided: not enforced)
- `RecursionError` propagation. (decided: undocumented, fixed later in derivation)
