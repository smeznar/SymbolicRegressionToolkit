# SRToolkit.utils.expression_compiler

Tests: `tests/utils/test_expression_compiler.py`

Covers `_eval_cython.py` too: every test runs the pure-Python evaluator through `backend="stack_py"`.
Cases on all three backends compare with NumPy evaluated in the test (rtol 1e-12, nan/inf exact).
Not tested anywhere, on purpose: the exact wording of error messages (tests match the argument name).

## compile_expr

**Behaviour**
- C is read in parameter_labels order, one entry per label. → `compile_expr_matches_numpy_formula`
- A leaf or X-free expression gives one value per row. → `leaf_broadcasts_to_every_row`
- Every built-in fn/op matches NumPy, incl. nan/inf/0/-0 inputs. → `builtin_symbol_matches_numpy`
- All three backends agree on random expressions. → `backends_agree_on_random_expressions`
- Expression specs are ignored: C holds fixed values too. → `expression_specs_are_ignored`
- No library: the Expression's own, else the active one. → `library_defaults_to_expression_then_active`
- The default backend is "stack" (both functions). → `default_backend_is_stack`
- Returns a new float64 array, computed in float64. → `returns_new_float64_array`
- Integer literals compute in float64 (2/0 is inf). → `numeric_literals_evaluate_as_float64`
- No warning when compiling or calling, on undefined, overflowing or empty input. → `no_floating_point_warnings`
- Custom var, fn, op, lit following the conventions work. → `custom_symbols_evaluate_on_every_backend`

**Guarantees**
- X and C are not modified. → `inputs_not_mutated`
- Read-only X, C (and y, compile-time X) are accepted. → `read_only_inputs_are_accepted`
- No depth limit: a 300-term nested sum evaluates. → `deep_expression_evaluates`

**Edge cases**
- One row gives shape (1,); an empty X an empty float64 array. → `compile_expr_single_and_empty_rows`
- C None or empty if constant-free, extras ignored, int list ok (decided). → `C_none_empty_extra_or_list`
- An explicit symbol_library wins over the Expression's (decided). → `explicit_library_overrides_expression_library`
- Stack backends run cython_id, codegen python_str (decided). → `cython_id_overrides_python_str_in_stack_backends`
- ^ follows C pow: (-inf)^0.5 is inf (decided). → `power_of_minus_inf_follows_c_pow`
- A custom constant "C[{}]" alone gives one value per row. → `scalar_custom_constant_fills_every_row`
- "stack": a custom fn returning too few values raises, not reads past them. → `custom_symbol_of_wrong_length_raises_in_stack`

**Raises**
- TypeError: expr is not a token list or Expression. → `compile_rejects_invalid_arguments[expr-string]`
- ExpressionParseError: malformed tokens. → `compile_rejects_invalid_arguments[malformed]`
- ValueError: unknown backend. → `compile_rejects_invalid_arguments[unknown-backend]`
- ValueError: custom var not "X[:, k]" with k >= 0, naming it. → `custom_variable_must_read_one_column`
- ValueError: invalid cython_id, at compile time (decided). → `invalid_cython_id_is_rejected_at_compile_time`
- ValueError from f: X not 2-D or too narrow; C short, None, 2-D, scalar. → `call_rejects_bad_X_or_C`

**Regressions**
- A negative literal under a tight template ("{}**2") lost its sign. → `negative_literal_keeps_its_sign`
- Too short a C made the Cython evaluator read past the array. → `call_rejects_bad_X_or_C`
- Nesting deeper than 128 crashed "stack" (64: IndexError in stack_py). → `deep_expression_evaluates`
- "stack" rejected read-only arrays. → `read_only_inputs_are_accepted`
- codegen computed integer literals as Python ints (2/0 raised). → `numeric_literals_evaluate_as_float64`
- stack_py/codegen kept X's dtype (int overflow), codegen returned a view. → `returns_new_float64_array`
- "stack" and codegen leaked NumPy floating-point warnings. → `no_floating_point_warnings`
- A var "X[:, -1]" made "stack" read out of bounds. → `custom_variable_must_read_one_column`
- A 2-D or scalar C was not rejected with a ValueError. → `call_rejects_bad_X_or_C`
- codegen computed (-inf)^0.5 as nan (NumPy's sqrt shortcut). → `power_of_minus_inf_follows_c_pow`

**Not tested, on purpose**
- A custom fn/op that is not element-wise. (decided: undefined)
- Ill-conditioned expressions beyond rtol 1e-12 across backends. (decided: rounding, not a bug)
- Codegen temp names, instruction layout, arity/cython_id ">= 0" variants. (decided: internal, equivalent)

## compile_expr_rmse

**Behaviour**
- f is sqrt(mean((prediction - y)**2)), C in label order. → `rmse_matches_numpy_formula`
- Precomputing on X gives the same RMSE as not precomputing. → `precompute_equals_no_precompute`
- With X, C-free parts are evaluated once, not on every call. → `precompute_evaluates_constant_free_parts_once`
- nan if a prediction or target is nan; inf on overflow. → `rmse_nan_and_overflow`
- Returns a plain float, also for int inputs. → `rmse_returns_python_float`
- No warnings, also for an inf - inf or overflowing residual. → `no_floating_point_warnings`

**Guarantees**
- Calls with varying C do not disturb later calls. → `repeated_calls_give_same_result`
- Arrays changed in place between calls are re-read and rechecked. → `reused_arrays_are_read_and_checked_again`
- X, C and y are not modified. → `inputs_not_mutated`
- stack_py never calls the compiled evaluator (decided). → `stack_py_never_uses_compiled_extension`

**Edge cases**
- One row gives |prediction - y|; an empty X gives nan. → `rmse_single_and_empty_rows`
- C and y may be Python lists of ints (decided). → `rmse_accepts_lists_for_C_and_y`

**Raises**
- ValueError from f: y not of shape (n_samples,). → `rmse_rejects_bad_y`
- ValueError from f: X rows differ from the compile-time X. → `rmse_rejects_X_with_other_row_count`
- ValueError: compile-time X not 2-D or too narrow. → `rmse_rejects_invalid_compile_time_X`
- ValueError from f: bad X or C, as for compile_expr. → `call_rejects_bad_X_or_C`

**Regressions**
- Custom symbols reading a library module alias raised NameError. → `custom_symbols_evaluate_on_every_backend`
- With X=, the call-time X was unchecked (wrong RMSE, out-of-bounds read). → `rmse_rejects_X_with_other_row_count`
- A y of the wrong length was read out of bounds or broadcast silently. → `rmse_rejects_bad_y`
- The compile-time X was not checked (out-of-bounds read). → `rmse_rejects_invalid_compile_time_X`
- stack_py's precompute ran on the compiled evaluator. → `stack_py_never_uses_compiled_extension`
- codegen returned np.float64 instead of float. → `rmse_returns_python_float`

**Not tested, on purpose**
- dtype=None on float64 results of the pure-Python evaluator. (decided: equivalent for float64 stacks)

## CYTHON_AVAILABLE (module constant)

**Behaviour**
- True exactly when the compiled extension is built. → `cython_available_matches_built_extension`
- No extension: one RuntimeWarning, on the first "stack" compile. → `fallback_warns_once_on_first_stack_compile`
