# SRToolkit.utils.expression

Tests: `tests/utils/test_expression.py`

## Expression, Expression.tokens, Expression.symbol_library, Expression.free_constants

**Behaviour**
- Tokens are a tuple, unaffected by later edits of the input. → `tokens_kept_as_tuple_and_copied`
- A None library takes the active one and keeps it after it ends. → `none_library_is_fixed_when_built`
- Specs are kept in the given order as a copied tuple. → `free_constants_kept_in_order`
- A malformed expression builds; parses is False and tree raises. → `malformed_expression_builds_but_does_not_parse`

**Guarantees**
- An expression is immutable. → `attributes_cannot_be_set`

**Edge cases**
- None or empty specs give an empty tuple. → `no_specs_give_empty_tuple`
- An empty token list builds but does not parse. → `malformed_expression_builds_but_does_not_parse[empty]`

**Raises**
- TypeError: tokens not a list/tuple of strings (str, None, Node). → `invalid_tokens_raise_type_error`
- TypeError: specs not a sequence of Constant; a dict points to from_dict. → `invalid_free_constants_raise_type_error`
- ValueError: spec without label, duplicated, or not a label in the expr. → `specs_that_do_not_fit_raise_value_error`
- Type error messages: argument, its type, from_dict hint only for dicts. → `invalid_input_error_messages`

**Not tested, on purpose**
- A str passed as free_constants is a sequence: "" gives no specs. (decided: leave it)

## Expression.from_tree

**Behaviour**
- Equal to the expression of tree.to_list(symbol_library). → `from_tree_equals_expression_of_its_tokens`
- A None library takes the active one, else the default. → `from_tree_none_library_uses_active_or_default`

**Guarantees**
- Editing the input tree later leaves the expression as is. → `from_tree_does_not_keep_the_tree`

**Edge cases**
- A malformed tree builds an expression that does not parse. → `from_malformed_tree_does_not_parse`

**Raises**
- TypeError, ValueError: non-Node, unknown symbol, spec not in tree. → `from_tree_invalid_input_raises`

## Expression.tree, Expression.parse_error, Expression.parses

**Behaviour**
- A well-formed expression parses to the tree of its tokens. → `tree_matches_its_tokens`
- The same (shared) tree object is returned on every access. → `tree_is_shared`

**Regressions**
- Each access raises a fresh error without the context of an earlier one. → `tree_raises_a_fresh_error_each_access`

**Not tested, on purpose**
- Caching of the parse itself. (decided: caching is not part of the spec)

## Expression.parameter_labels, Expression.num_parameters, Expression.variables

**Behaviour**
- One entry per label, one per bare constant, fixed specs included. → `parameter_labels`
- Constants are recognised by the expression's own library. → `parameter_labels_follow_the_library`
- Variables appear once each, in order of first appearance. → `variables_once_in_first_appearance_order`

**Edge cases**
- Labels, count, variables and spec checks work without parsing. → `counts_work_on_malformed_expression`

**Not tested, on purpose**
- The cached second read of variables. (decided: caching is not part of the spec)

## Expression.resolve

**Behaviour**
- Labelled specs are used; other parameters get the default itself. → `resolve_maps_specs_to_parameters`
- A missing prior or bounds is taken from the default. → `resolve_fills_missing_prior_and_bounds`

**Edge cases**
- An expression without parameters resolves to (). → `resolve_without_parameters_is_empty`
- A value on the closed bound, or a fixed one outside, is accepted. → `resolve_accepts_value_on_bound_or_fixed`

**Raises**
- ValueError: incomplete default, or a value outside the bounds. → `resolve_invalid_raises_value_error`

## Expression.to_latex

**Behaviour**
- Uses the own library; a bare C gets the lowest free number. → `to_latex`

**Raises**
- ExpressionParseError: the expression does not parse. → `to_latex_of_malformed_raises`

**Not tested, on purpose**
- The cached second call. (decided: caching is not part of the spec)

## Expression.__eq__, Expression.__hash__

**Behaviour**
- Equal tokens and specs (any order, any library) are equal, hash equal. → `equal_expressions_hash_equal`
- Different tokens or specs are unequal. → `different_tokens_or_specs_are_unequal`
- An expression never equals a token list. → `never_equals_a_token_list`

**Edge cases**
- Specs compare literally: an unset field is not the default. → `spec_equality_is_literal`

**Not tested, on purpose**
- Unequal expressions hashing differently. (decided: Python does not require it; mutant __hash__ 1)
- A subclass instance with the same tokens and specs is equal. (decided: intended, not pinned)

## Expression.__str__, Expression.__repr__

**Behaviour**
- str joins the tokens with no separator. → `str_joins_tokens`

**Edge cases**
- repr shows tokens, specs only when given, never the library. → `repr_shows_specs_only_when_given`

## Expression.__reduce__

**Edge cases**
- Pickling keeps tokens, library and specs, not the cached tree. → `pickle_round_trip`
- A pickled subclass instance comes back as the subclass. → `pickled_subclass_stays_a_subclass`

## canonicalise

**Behaviour**
- A constant once is bare; a shared one is labelled by 0-based position. → `canonical_form`
- An Expression that does not change is returned itself. → `unchanged_expression_is_returned_itself`
- With None, an Expression is read in its own library. → `expression_input_uses_its_own_library`
- Applying it again changes nothing. → `canonicalise_is_idempotent`
- Renaming labels injectively gives the same canonical form. → `canonical_form_ignores_label_names`
- The parameter vector keeps its length and order (same function). → `canonical_form_computes_the_same_function`

**Edge cases**
- Tuple input is accepted. → `canonical_form[tuple-input]`
- A malformed expression is rewritten without raising. → `canonical_form[malformed]`
- Label names the library registers are skipped when numbering. → `registered_label_names_are_skipped`

**Raises**
- TypeError: not a token list or Expression (a Node included). → `canonicalise_invalid_input_raises`
- ValueError: the expression has specs. → `canonicalise_invalid_input_raises[with-specs]`

**Not tested, on purpose**
- The exact wording of the "has specs" message. (wording; mutant canonicalise 7)

## _as_expression (internal)

**Behaviour**
- Own or None library returns the input; another library rebuilds it. → `as_expression_rebuilds_only_in_another_library`

**Guarantees**
- Every public entry point rejects a Node, naming from_tree. → `public_entry_points_reject_a_node`

**Raises**
- TypeError naming the argument; ValueError for an unfitting rebuild. → `as_expression_invalid_raises`

## _with_fixed_constants (internal)

**Behaviour**
- Labels stay, bare constants get free ones, each gets its value; the library is kept. → `with_fixed_constants_keeps_labels`
