# SRToolkit.utils.grammar.grammar

Tests: `tests/utils/grammar/test_grammar.py`

Not tested anywhere, on purpose: the exact wording of error messages (tests match the key words a
user needs); the heuristic weights of `from_symbol_library` beyond the documented recursion shares
(unspecified; `samples_finish` only requires finite sampling); mutants that are equivalent;
`from_dict` raising on missing mandatory keys; clash-renaming of non-terminals that equal a token
beyond the `token-named-T` case; an unbalanced quote in `from_line`. These are the accepted
mutation survivors of the review (69 after the bug fixes).

## Rule

**Behaviour**
- Weight defaults to 1.0, name to None (also in `from_dict`). → `rule_defaults`

**Raises**
- ValueError: a negative weight. → `negative_weight_raises`
- ValueError: an empty rhs. → `empty_rhs_raises`

**Regressions**
- An empty rhs was accepted; sampling emitted the non-terminal as a token. → `empty_rhs_raises`
- A negative weight was accepted; sampling then failed in NumPy. → `negative_weight_raises`

## Rule.to_dict, Rule.from_dict

**Behaviour**
- to_dict lists lhs, rhs, weight, name; a JSON round trip gives an equal rule. → `rule_dict_round_trip`
- Missing weight and name fall back to the defaults. → `rule_defaults`

## Rule.from_line

**Behaviour**
- One unnamed rule per alternative, weights in brackets, quotes stripped. → `from_line_parses_alternatives[alternatives-and-weights]`, `from_line_parses_alternatives[quotes-do-not-mark-terminals]`

**Edge cases**
- No spaces around the arrow. → `from_line_parses_alternatives[no-spaces]`
- A quoted token may contain spaces. → `from_line_parses_alternatives[quoted-space]`
- A quoted `->` is a terminal. → `from_line_quoted_separator_is_a_token[arrow]`
- A quoted `|` is a terminal. → `from_line_quoted_separator_is_a_token[pipe]`

**Raises**
- ValueError: no arrow, bad weight, empty lhs, no alternatives. → `from_line_invalid_raises`
- ValueError: an empty or weight-only alternative. → `empty_alternative_raises`

**Regressions**
- A quoted `|` split the line into two rules. → `from_line_quoted_separator_is_a_token[pipe]`
- Empty alternatives were silently dropped. → `empty_alternative_raises`

## ParseTreeNode, ParseTree, ParseTree.to_token_list, ParseTree.productions_used

**Behaviour**
- Tokens are the leaves left to right. → `to_token_list_is_left_to_right`
- Productions come in pre-order and are the applied rule objects. → `productions_used_is_preorder`

**Edge cases**
- A single-leaf tree has one token and no productions. → `leaf_only_tree`

## Grammar, Grammar.nonterminals, Grammar.add_rule, Grammar.rules_for, Grammar.is_pcfg

**Behaviour**
- Non-terminals are the lhs symbols; add_rule updates nonterminals, rules_for, is_pcfg. → `nonterminals_are_lhs_symbols`
- rules_for returns only that lhs, in insertion order. → `rules_for_keeps_insertion_order`
- A PCFG is a grammar with some weight other than 1.0. → `is_pcfg`

**Guarantees**
- Mutating the input or a returned list leaves the grammar intact. → `grammar_does_not_alias_lists`

**Edge cases**
- Empty grammar; unknown lhs gives an empty list. → `empty_grammar_and_unknown_nonterminal`
- A duplicate rule is kept twice. → `add_rule_duplicate_is_kept`

## Grammar.add_constraint

**Behaviour**
- Constraints restrict validate and sampling. → `validate_applies_constraints`, `generate_one_dead_end_returns_none`, `validate_checks_expression_constraints`
- With an expression constraint, exactly the valid expressions are generated; one without `partial_check` too. → `generates_exactly_the_valid_expressions`
- A rule counts as the piece of the expression tree it stands for. → `rules_with_several_symbols`
- Labelled constants and numbers are terminals too. → `labelled_constants_and_numbers_as_terminals`
- Compound units are found, an unreachable unit gives None. → `units_guide_a_grammar_from_a_library`

**Edge cases**
- A grammar without brackets generates nothing invalid. → `grammar_without_brackets_generates_nothing_invalid`
- A rule added later can turn a terminal into a non-terminal. → `rules_can_be_added_after_a_derivation`

**Raises**
- ValueError: not set up, no `pre_check`, or another library. → `add_constraint_invalid_raises`

**Regressions**
- An expression nested too deeply to check raised RecursionError instead of being rejected. → `too_deep_expression_is_a_dead_end`
- Setting the constraint up again for another library broke the grammar. → `setting_up_a_constraint_again_does_not_change_the_grammar`
- A constraint with only `partial_check` was accepted but not enforced at the end. → `add_constraint_invalid_raises[only-partial-check]`

**Not tested, on purpose**
- That valid expressions can be left out without brackets. (documented limitation)

## Grammar.unknown_tokens

**Behaviour**
- Library symbols, C_k, brackets and numbers are known; the rest is reported. → `unknown_tokens_classifies_terminals`

## Grammar.validate

**Behaviour**
- A complete derivation from the start symbol is valid. → `validate_accepts_valid_tree`
- Rules equal by value (lhs, rhs, weight, name) are accepted. → `validate_accepts_rebuilt_equal_rule`
- Mismatched children, open leaves, foreign rules, unknown root give False. → `validate_rejects_malformed_tree`
- Constraints are applied. → `validate_applies_constraints`
- Any non-terminal may be the root unless require_start. → `validate_subtree_root`

**Guarantees**
- Constrained sampled derivations validate. → `validate_accepts_sampled_derivations`

**Edge cases**
- A root without a rule is not a derivation. → `validate_rejects_rule_less_root`
- A foreign rule below the root is found. → `validate_rejects_malformed_tree[nested-foreign-rule]`
- An unknown root symbol gives False, no error (decided). → `validate_rejects_malformed_tree[unknown-root]`

**Raises**
- ValueError: require_start without a start symbol. → `validate_require_start_without_start_raises`

**Regressions**
- A bare terminal leaf validated as a whole tree. → `validate_rejects_rule_less_root[known-terminal]`, `validate_rejects_rule_less_root[unknown-terminal]`

## Grammar.start_derivation, Grammar.generate_one

**Behaviour**
- None uses self.start, an explicit start overrides it. → `start_derivation_start_symbol`, `generate_one_start_argument`
- Samples are words of the language. → `generate_one_in_language`
- Rules are drawn by weight normalised per lhs. → `generate_one_follows_weights`
- max_steps bounds an attempt, negative is unlimited. → `generate_one_max_steps`
- Failed attempts are retried; None after max_retries, default 10. → `generate_one_retries`, `generate_one_attempt_count[default]`, `generate_one_attempt_count[three]`
- None when the constraints allow no rule. → `generate_one_dead_end_returns_none`

**Guarantees**
- Same NumPy seed, same samples. → `generate_one_reproducible_with_np_seed`
- With `rng`, samples depend only on it and leave the global state alone. → `generate_one_draws_from_rng`

**Edge cases**
- Default max_steps is 1000 rule applications. → `generate_one_default_max_steps`
- max_retries below 1 acts as 1 (decided). → `generate_one_attempt_count[zero-acts-as-one]`, `generate_one_attempt_count[negative-acts-as-one]`
- A DerivationError from a user constraint is a failed attempt; a plain RuntimeError propagates (decided). → `generate_one_retries_only_derivation_errors`

**Raises**
- ValueError: no start, unknown start, terminal start. → `start_symbol_errors`
- ValueError: a rule that is no piece of an expression, only with expression constraints; also from `validate`. → `rule_that_is_no_piece_of_an_expression_raises`

**Not tested, on purpose**
- All-zero weights of one non-terminal make sampling raise ZeroDivisionError. (decided: belongs to derivation.py)

## Grammar.to_dict, Grammar.from_dict

**Behaviour**
- Rules, start and constraints survive a JSON round trip. → `grammar_dict_round_trip`
- A user constraint with from_dict survives. → `grammar_dict_round_trip_custom_constraint`
- Expression constraints survive, set up, custom ones too. → `expression_constraints_round_trip`

**Raises**
- ValueError: a removed constraint of version 2.0, naming its replacement. ImportError: any other unknown one. → `constraint_that_cannot_be_loaded_raises`

**Edge cases**
- An empty grammar round-trips. → `grammar_dict_round_trip_empty`

**Not tested, on purpose**
- Per-constraint-type round trips. (decided: belong to the constraints tests)

## Grammar.from_symbol_library

**Behaviour**
- One level per used precedence, then T/V/K/R; the lowest is the start. → `library_grammar_levels`
- Every token is a terminal, no non-terminal is named like one. → `library_grammar_uses_all_symbols`
- Rules are named by the documented scheme, lhs and rhs exactly. → `library_grammar_rule_names`
- Recursion shares 30 % at E, 40 % at F and custom levels, 5 % at B. → `library_grammar_recursion_weights`
- C is four times as likely as each named constant, however many there are. → `library_grammar_named_constant_weights`
- symbol_library=None uses the active library. → `library_grammar_uses_active_library`

**Guarantees**
- Emitted tokens parse back to the derived tree. → `library_grammar_is_unambiguous`
- Sampling terminates with or without variables. → `library_grammar_samples_finish`

**Raises**
- ValueError: no leaf symbols; RuntimeError: no library. → `library_grammar_errors`

**Regressions**
- Postfix operators were unbracketed and `^` right-recursive, so parsing was ambiguous. → `library_grammar_is_unambiguous`

**Not tested, on purpose**
- Exact heuristic weights of T_to_K, T_to_R. (decided: unspecified)

## Grammar.from_grammar_string

**Behaviour**
- Comments, blank lines and quotes go; rules and weights stay. → `from_grammar_string_parses_rules`
- A symbol is a non-terminal iff it has its own line. → `from_grammar_string_nonterminals_from_lines`
- Start comes from start=, else the first `# start:` line. → `from_grammar_string_start`

**Edge cases**
- `#start: E` is a start line too (decided). → `from_grammar_string_start_header_spacing`
- Lines with the same lhs are merged in order. → `from_grammar_string_merges_repeated_lhs`

**Raises**
- ValueError: bad line, no rules, no start. → `from_grammar_string_invalid_raises`

**Regressions**
- `#start: E` (no space) was ignored, so parsing failed. → `from_grammar_string_start_header_spacing`

## Grammar.to_grammar_string

**Behaviour**
- Quoted terminals, start line, probabilities only for a PCFG. → `to_grammar_string_text`

**Guarantees**
- Text round trip keeps the rules up to normalisation and drops constraints. → `grammar_string_round_trip`

**Raises**
- ValueError: all-zero weights of one lhs. → `to_grammar_string_all_zero_weights_raises`
- ValueError: a single quote in a terminal. → `to_grammar_string_quote_in_terminal_raises`

**Regressions**
- All-zero weights raised ZeroDivisionError. → `to_grammar_string_all_zero_weights_raises`
- A quote in a terminal was written as text that could not be read back. → `to_grammar_string_quote_in_terminal_raises`
