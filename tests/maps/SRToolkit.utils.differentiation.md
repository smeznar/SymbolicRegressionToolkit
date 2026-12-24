# SRToolkit.utils.differentiation

Tests: `tests/utils/test_differentiation.py`

The rules of the predefined symbols are checked in the map of `symbol_library`. Not tested anywhere, on
purpose: the exact wording of error messages (tests match the symbol or the argument).

## differentiate

**Behaviour**
- First, second and mixed derivatives by variables and constants, for every predefined symbol, against finite differences. → `matches_finite_differences`
- 0 terms and factors of 1 are left out. → `result_form`
- Bare constants get labels that are free, in order. → `result_form[bare-constants]`
- Labels and variables follow the library's names. → `labels_and_variables_follow_the_library`
- A list gives one derivative per entry; an entry that is a list is differentiated by each name in turn. → `list_of_wrt`
- The library given, else the expression's, else the active one. → `library_used`
- Predefined symbols the result needs are added to a copy of the library. → `missing_symbols_are_added_to_a_copy`
- Own rules are read in the user's library, with its symbols and precedences (decided). → `custom_rule`
- The identity and absorbing number of custom operators are used. → `uses_the_properties_of_custom_operators`
- Parts that do not depend on wrt need no rule. → `result_form[floor-without-rule]`

**Guarantees**
- Constants keep their specs; those of constants that are gone are dropped. → `remaining_constants_keep_their_specs`
- The expression is not changed. → `input_is_not_changed`

**Edge cases**
- Redefined symbols only matter if the derivative uses them (decided). → `redefined_symbols`
- Predefined rules keep their meaning if the library changes precedences. → `predefined_rules_ignore_changed_precedences`

**Raises**
- ValueError: extend_library=False and the result needs a new symbol; only the final result counts (decided). → `extend_library_false_adds_nothing`
- ValueError: a symbol without a usable rule, named. → `missing_or_unusable_rule_raises`
- ValueError: the result needs a symbol that the library redefines. → `needed_redefined_symbol_raises`
- ValueError: wrt is not a variable or a labelled constant. → `invalid_wrt_raises`
- TypeError, ExpressionParseError: invalid expr. → `invalid_expr_raises`

**Not tested, on purpose**
- An empty or deeper nested entry of wrt, tuples. (not documented)
- How far results are simplified beyond 0 terms and factors of 1. (decided)
- Points where only one of the expression and its derivative is defined. (decided)
