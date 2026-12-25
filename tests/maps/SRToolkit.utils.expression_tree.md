# SRToolkit.utils.expression_tree

Tests: `tests/utils/test_expression_tree.py`

Not tested anywhere, on purpose: the wording of errors and warnings (tests match the key phrase);
equivalent mutants (`None` for `False`, the unused `""` child default, padding); the unreachable
`else` branches and checks removed with the bug fixes.

## ExpressionParseError

**Behaviour**
- Is a ValueError, so `except ValueError` catches it. → `parse_error_is_a_value_error`

**Not tested, on purpose**
- Which calls raise it. (covered) `malformed_tokens_raise_parse_error`, `to_latex_unknown_symbol_raises`

## Node

**Behaviour**
- Keeps symbol, left and right; a leaf has neither child. → `node_stores_symbol_and_children`

**Regressions**
- Children were accepted positionally, right before left. → `node_children_are_keyword_only`

## Node.to_list

**Behaviour**
- Prefix and postfix keep operand order and need no library. → `to_list_prefix_and_postfix`
- Infix: only needed brackets, plus a `^` or negative base of `^`. → `to_list_infix_writes_only_needed_brackets`
- tokens_to_tree reads the output back into the same tree. → `to_list_round_trips_through_tokens_to_tree`
- A fn of precedence 1 is written before its operand, 0 after. → `function_fixity_follows_precedence_sign`
- None uses the active library (with block or default), no warning. → `to_list_uses_active_library`
- No library: UserWarning; compound and fn operands bracketed. → `to_list_without_library_warns_and_brackets_compound_operands`

**Edge cases**
- Prefix/postfix write unknown symbols unchecked (decided). → `to_list_prefix_postfix_do_not_check_symbols`

**Raises**
- ExpressionParseError: in infix, a symbol neither number nor in the library. → `to_list_infix_unknown_symbol_raises`
- ValueError: unknown notation. → `to_list_bad_notation_raises_value_error`

**Regressions**
- An equal-precedence left operand was bracketed. → `to_list_infix_omits_brackets_on_equal_precedence_left`
- Without a library it warned once per node, not once per call. → `to_list_warns_once_per_call`
- A bad notation raised a bare Exception. → `to_list_bad_notation_raises_value_error`

**Not tested, on purpose**
- Without a library, fixity is guessed by name (`^...` postfix). (decided: no fixity info without one)
- Op precedence <= -1, or a postfix fn of precedence 0 as op operand. (decided: op precedences positive)
- Non-string symbols such as `Node(2.0)`. (decided: symbol is a str)

## Node.to_latex

**Behaviour**
- Each symbol uses its latex_str; var/lit LaTeX is used as is. → `to_latex_renders_symbols`
- Labels keep their number; bare constants get the lowest free ones. → `to_latex_numbers_constants`
- Brackets as in infix to_list; fn operands, bases, negatives too. → `to_latex_brackets`
- An operand the template wraps in braces is not bracketed. → `to_latex_brackets[inside-frac]`, `to_latex_brackets[fn-operand-in-braces]`
- None uses the active library. → `to_latex_uses_active_library`

**Guarantees**
- An explicit library, none active: no warning. → `to_latex_with_library_does_not_warn`

**Edge cases**
- Numbers are printed as written (decided). → `to_latex_prints_numbers_verbatim`
- A constant name with `_` is braced: `K_a_0` gives `{K_a}_{0}` (decided). → `to_latex_numbers_constants[constant-name-with-underscore]`

**Raises**
- RuntimeError: no library given or active. → `to_latex_without_library_raises`
- ExpressionParseError: a symbol not in the library. → `to_latex_unknown_symbol_raises`

**Not tested, on purpose**
- fn template without `{}`, op template with < 2 `{}`. (decided: SymbolLibrary should reject them)

**Regressions**
- A u- right operand was not bracketed: `X_{0} - - X_{1}`. → `to_latex_brackets[unary-minus-right-operand]`
- Labels with leading zeros (`C_00`). (decided: rare; label is the whole token)

## Node.height, Node.__len__

**Behaviour**
- Height is the longest root-to-leaf path; len counts all nodes. → `height_and_len`

**Edge cases**
- A leaf has height 1 and length 1. → `height_and_len[leaf]`
- Trees deeper than Python's recursion limit work too. → `height_and_len_of_a_deep_tree`

## Node.__str__

**Behaviour**
- Joins infix tokens: active library, else compound operands bracketed. → `str_joins_infix_tokens`

**Regressions**
- Warned (once per node) when no library was active. → `str_never_warns`

## Node.__copy__

**Behaviour**
- A deep copy: same tokens, changing it leaves the original. → `copy_is_independent`

## is_float

**Behaviour**
- True exactly when float() accepts the value, "nan" and "inf" included. → `is_float`

**Edge cases**
- None, a list, complex give False; bool gives True (decided). → `is_float_non_string_values`

**Regressions**
- A list or complex raised TypeError instead of returning False. → `is_float_non_string_values`

## tokens_to_tree

**Behaviour**
- Infix parses by the module-docstring conventions. → `infix_follows_conventions`
- Positive-precedence fn is prefix, zero postfix; prefix binds tightest. → `function_fixity_follows_precedence_sign`
- One expression in each notation parses to the same tree. → `notations_parse_to_same_tree`
- None uses the active library. → `uses_active_library`
- An explicit library beats the active one. → `explicit_parameter_takes_precedence_over_context`

**Guarantees**
- The input token list is not changed. → `tokens_not_mutated`

**Edge cases**
- An empty list raises in every notation (decided). → `malformed_tokens_raise_parse_error[empty-infix]`, `malformed_tokens_raise_parse_error[empty-postfix]`
- `nan` is rejected in every notation (decided). → `malformed_tokens_raise_parse_error[nan-infix]`, `malformed_tokens_raise_parse_error[nan-prefix]`, `malformed_tokens_raise_parse_error[nan-postfix]`

**Raises**
- TypeError: not a list of strings; a number names its string form. → `non_string_tokens_raise_type_error`
- ExpressionParseError: malformed tokens, naming the problem. → `malformed_tokens_raise_parse_error`
- RuntimeError: no library given or active. → `tokens_to_tree_no_active_context_raises`
- ValueError: unknown notation. → `bad_notation_raises_value_error`

**Not tested, on purpose**
- `1_0`, `" 2 "`, `infinity` parse as numbers. (decided: float() accepts them; compiler review)

**Regressions**
- A bad notation raised a bare Exception. → `bad_notation_raises_value_error`
- Prefix/postfix errors gave no reason. → `malformed_tokens_raise_parse_error[empty-prefix]`, `malformed_tokens_raise_parse_error[postfix-leftover]`
