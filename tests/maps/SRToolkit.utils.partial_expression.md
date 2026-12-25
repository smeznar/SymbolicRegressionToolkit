# SRToolkit.utils.partial_expression

Tests: `tests/utils/test_partial_expression.py`, which also covers `partial_check` and
`allowed_symbols` of `SRToolkit.utils.expression_constraints`.

## PartialExpression, PartialExpression.fill, PartialExpression.from_list, PartialExpression.to_list, PartialExpression.to_expression, PartialExpression.__str__, PartialExpression.__repr__

**Behaviour**
- A new one is a single hole. → `new_one_is_a_single_hole`
- Without a library, the active one is used. → `uses_the_active_library`
- Operands of the new symbol become holes, numbered from the filled hole on. → `fill_middle_hole`, `operands_are_numbered_from_the_filled_hole`
- `str` gives the infix tokens without spaces, `?` for a hole. → `from_list`
- Prefix may stop early; every notation takes explicit holes. → `from_list`
- `to_list` writes `?` for a hole, in prefix and postfix. → `to_list_with_holes`
- Specs of labelled constants are passed on, and the library is kept. → `to_expression_takes_constant_specs`

**Guarantees**
- `fill` leaves the original unchanged. → `fill_leaves_the_original_unchanged`
- Finished ones agree with `Node` in sizes, tokens and expression, in every notation. → `finished_expressions_match_their_tree`

**Raises**
- ValueError: a library with a symbol `?`. → `library_with_the_hole_symbol_is_rejected`
- ValueError: an unknown symbol, a bracket or `nan`; `to_expression` with holes left. → `fill_rejects_unknown_symbols`, `to_expression_needs_a_finished_expression`
- IndexError: no such hole, negative numbers included. → `missing_hole_raises`
- ExpressionParseError: tokens without one clear tree. → `from_list_rejects_malformed_tokens`
- TypeError: tokens that are not a list of strings. → `invalid_arguments_raise[string-tokens]`, `invalid_arguments_raise[non-string-token]`
- ValueError: an unknown notation, or a spec that does not fit. → `invalid_arguments_raise`

**Not tested, on purpose**
- `repr`. (wording)

## PartialExpression.num_holes, PartialExpression.min_size, PartialExpression.min_height, PartialExpression.counts, PartialExpression.count, PartialExpression.ancestors, PartialExpression.sibling

**Behaviour**
- `min_size` and `min_height` count a hole as a leaf. → `sizes_count_a_hole_as_a_leaf`
- A group is counted together; labelled constants are separate symbols. → `count`
- `counts` lists the symbols that occur, without holes, read-only. → `counts`
- Every hole knows the symbols above it and its other operand. → `ancestors_and_sibling`

## PartialExpression.aggregate

**Behaviour**
- `combine` gets the operands from left to right. → `operands_come_from_left_to_right`

**Guarantees**
- After `fill`, only the new node and those above it are computed. → `only_the_new_node_and_those_above_it_are_computed`
- Values of different functions, objects and hole values do not mix. → `functions_and_hole_values_do_not_mix`
- Pickling leaves the remembered results out, so it works after a `lambda`. → `can_be_pickled_after_a_lambda`

**Not tested, on purpose**
- Hole values that are equal, such as 0, 0.0 and False, share results. (decided: ignored)

## allowed_symbols and the base partial_check (in expression_constraints)

**Behaviour**
- A symbol must be allowed by every constraint; without `partial_check` all are. → `intersects_the_constraints`
- The base `partial_check` passes with `implemented=False`. → `base_partial_check_is_not_implemented`

**Edge cases**
- The result can be empty. → `intersects_the_constraints`

**Regressions**
- A hole that does not exist gave symbols for some constraints. → `allowed_symbols_missing_hole_raises`

**Not tested, on purpose**
- The number of the hole is passed on. (covered) `symbols_excluded_by_hand` in the
  tests of `SRToolkit.utils.expression_constraints`
