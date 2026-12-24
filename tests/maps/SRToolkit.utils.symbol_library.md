# SRToolkit.utils.symbol_library

Tests: `tests/utils/test_symbol_library.py`

Not tested anywhere, on purpose: the exact wording of error messages. Tests match the key words a
user needs (the bad value, the argument to change).

## Symbol

**Behaviour**
- op/fn unit rule defaults to the predefined rule of the same token and type, else DIMENSIONLESS; leaves get None. → `symbol_default_unit_rule`
- extras: only a symbol with the token, type and `python_str` of a predefined one starts with its extras. → `predefined_extras_need_the_predefined_meaning`
- Given extras are added or replace, None removes. → `given_extras_are_merged`

**Guarantees**
- A symbol cannot be changed after creation. → `symbol_is_immutable`
- extras are read-only and do not follow later changes to the given dict. → `extras_cannot_be_changed`
- Symbols with extras can be pickled, copied, hashed and passed to `dataclasses.asdict`. → `extras_survive_saving_and_copying`

**Edge cases**
- Precedence 0 is accepted for op and fn. → `symbol_precedence_boundaries_accepted`
- Default LaTeX: op `{} \text{tok} {}`, fn `\text{tok} {}`, const `C_{{{}}}` (`{K_a}_{{{}}}` with "_"). → `default_latex_template_by_type`
- LaTeX with indexed or repeated slots, doubled braces; a var's plain LaTeX. → `symbol_latex_templates_accepted`
- extras: every kind of valid value, also empty, False and 0; own keys on any type. → `valid_extras_are_accepted`

**Raises**
- ValueError: bad type, negative op precedence, unit rule on a leaf or with the wrong arity. → `symbol_invalid_raises`
- TypeError: unit_rule is not a UnitRule. → `symbol_invalid_raises[rule-not-UnitRule]`
- ValueError: a known extras key with an invalid value or on the wrong type, naming symbol and key. → `invalid_extras_raise`
- TypeError: extras not a dict, a key not a string, a value that cannot be saved. → `invalid_extras_raise[not-a-dict]`, `invalid_extras_raise[non-str-key]`, `invalid_extras_raise[unsaveable-value]`

**Regressions**
- A symbol changed with `dataclasses.replace` kept the predefined derivative of the old function. → `replaced_symbol_gets_its_own_predefined_extras`
- var/lit default LaTeX is plain: x_1 gives x_{1}, x_1_2 gives x_{1_2}, g gives \text{g} (was the invalid \text{x_1}). → `default_latex_of_leaf`
- LaTeX without a slot per argument dropped operands; single braces crashed to_latex. → `symbol_invalid_raises[latex-fn-no-slot]`, `symbol_invalid_raises[latex-single-braces]`, `symbol_invalid_raises[latex-op-one-arg]`, `symbol_invalid_raises[latex-const-no-slot]`

**Not tested, on purpose**
- Leaf precedence is not checked; callers must pass LEAF. (decided: documented, not enforced)
- A misspelled extras key counts as an own key. (decided)
- A mutable own value in extras can be changed in place; `==` raises if one holds an array. (rare)

## Predefined extras (module docstring)

**Behaviour**
- derivative: the rules of all predefined operators and functions, for operands of either sign, against finite differences. → `predefined_derivative`
- undefined: exactly when the result is not finite although the operands are. → `predefined_undefined`
- commutative, associative, identity, right_identity, absorbing: as defined, and every one that holds is given. → `predefined_operator_properties`
- parity, inverse: as defined, and every one that holds is given. → `predefined_function_properties`
- floor and ceil have no derivative (decided). → `floor_and_ceil_have_no_derivative`

## Symbol.to_dict

**Behaviour**
- Writes every field; unit_rule only for op and fn. → `symbol_to_dict_fields`
- A symbol of each type survives a JSON round trip. → `symbol_round_trip_through_json`
- extras are saved only where they differ from the predefined ones. → `only_changed_extras_are_saved`

## Symbol.from_dict

**Behaviour**
- Rebuilds an equal symbol from to_dict output. → `symbol_round_trip_through_json`
- Rebuilds the extras, also in a library. → `extras_survive_saving_and_copying`

**Edge cases**
- Missing cython_id gives -1; a missing or None unit_rule gives the default rule. → `symbol_from_dict_optional_keys`

**Raises**
- KeyError: a missing key. ValueError: a bad type or unit-rule kind. → `symbol_from_dict_invalid_raises`

## SymbolLibrary

**Behaviour**
- Keeps the catalogue order, not the listed order. → `constructor_keeps_predefined_order[catalogue-order]`
- `SymbolLibrary()` holds only C; no symbols and const_symbol=None give an empty library. → `constructor_keeps_predefined_order[no-args]`, `constructor_keeps_predefined_order[empty]`
- Selected tokens are the predefined symbols. → `selected_symbols_equal_predefined`
- const_symbol names the free constant; None gives none. → `const_symbol_names_the_free_constant`
- X_i reads column i of X. → `variables_read_their_columns`
- modules is copied; {} for None. → `modules_and_namespace`

**Guarantees**
- Each free constant reads the next value of C, on every backend. → `free_constant_reads_c_on_every_backend`

**Edge cases**
- Duplicate tokens merge. → `constructor_keeps_predefined_order[duplicates-merged]`
- const_symbol may contain "_". → `const_symbol_names_the_free_constant[underscore]`

**Raises**
- ValueError: an unknown token, the "np" alias. ImportError: an unimportable module. → `constructor_invalid_raises`
- ValueError: a negative num_variables. → `negative_num_variables_raises`
- ValueError: const_symbol is a predefined token or a variable. → `const_symbol_colliding_with_token_raises`
- ValueError: an empty const_symbol. → `empty_const_symbol_raises`

**Regressions**
- const_symbol="+" raises (it replaced the + operator). → `const_symbol_colliding_with_token_raises[op]`
- A negative num_variables raises (it gave 0 variables). → `negative_num_variables_raises`

## SymbolLibrary.add_symbol

**Behaviour**
- Stores the given fields; a custom unit rule defaults to DIMENSIONLESS. → `add_symbol_stores_record`
- The same token replaces the symbol and keeps its position. → `add_symbol_replaces_same_token_in_place`
- A var without python_str (None or "") reads the next free column; an explicit one is used as given. → `variables_read_their_columns`
- Passes extras on to the symbol, also all those of another symbol. → `given_extras_are_merged`, `extras_of_a_symbol_can_be_given_to_another`

**Edge cases**
- Empty library: the first var reads column 0. → `first_var_of_empty_library_reads_column_0`
- The free constant may be re-added as const. → `add_symbol_replaces_same_token_in_place`
- A const can be added to a library without one. → `remove_free_constant`

**Raises**
- ValueError: a second free constant, the free constant as lit, a bad type. → `add_symbol_invalid_raises`
- TypeError: unit_rule is not a UnitRule. → `add_symbol_invalid_raises[rule-not-UnitRule]`
- ValueError: python_str=None for fn or lit. → `add_symbol_none_python_str_raises`
- A failed add leaves the library unchanged. → `add_symbol_invalid_raises`

**Regressions**
- A re-added var keeps its column (it moved to a new one). → `readding_var_does_not_consume_column`

**Not tested, on purpose**
- python_str="" for a const is accepted. (covered) → `remove_free_constant`

## SymbolLibrary.remove_symbol

**Behaviour**
- Deletes the token. → `remove_symbol`
- Removing the free constant leaves constant_symbol None, and labels no longer resolve. → `remove_free_constant`

**Raises**
- KeyError: the token is not in the library. → `remove_symbol`

## SymbolLibrary.constant_symbol

**Behaviour**
- The free constant's token, or None. → `const_symbol_names_the_free_constant`, `remove_free_constant`

## SymbolLibrary.get

**Behaviour**
- Returns the registered symbol. → `selected_symbols_equal_predefined`
- A labelled constant (C_0, C_17, C_01, K_3, K_a_3) gives the free constant. → `labelled_constant_resolves`
- An unknown token (bracket, number, name) gives None. → `unknown_token_is_none_absent_and_keyerror`

**Edge cases**
- Not labels: C_, C_x, C1, K_1 for constant C, C_1 without a free constant. → `unknown_token_is_none_absent_and_keyerror`
- A registered C_1 wins over the label rule. → `registered_lit_wins_over_label`
- A non-str token gives None. → `get_non_str_token_is_none`

**Regressions**
- An unhashable token gives None (it raised TypeError). → `get_non_str_token_is_none[unhashable]`

## SymbolLibrary.__getitem__

**Behaviour**
- Gives the same symbol as get. → `labelled_constant_resolves`

**Raises**
- KeyError naming the token, when get gives None. → `unknown_token_is_none_absent_and_keyerror`

## SymbolLibrary.__contains__

**Behaviour**
- True exactly when get finds a symbol. → `labelled_constant_resolves`, `unknown_token_is_none_absent_and_keyerror`

**Edge cases**
- False for a non-str token. → `get_non_str_token_is_none`

## SymbolLibrary.__iter__, SymbolLibrary.__len__, SymbolLibrary.__str__

**Behaviour**
- Tokens in insertion order; len counts them; str joins them with ", ". → `iter_len_str_agree`

**Guarantees**
- Adding appends at the end; adding and removing update len. → `add_remove_update_order_len_and_index`

**Edge cases**
- Empty library: no tokens, 0, "". → `iter_len_str_agree[empty]`

## SymbolLibrary.get_symbols_of_type

**Behaviour**
- The tokens of a type, in order. → `get_symbols_of_type`

**Edge cases**
- [] when the library has none of that type. → `get_symbols_of_type[none-of-type]`

**Raises**
- ValueError: an unknown type. → `get_symbols_of_type_unknown_type_raises`

**Regressions**
- An unknown type raises (it gave []). → `get_symbols_of_type_unknown_type_raises`

## SymbolLibrary.module_namespace

**Behaviour**
- Maps np to NumPy and each alias to its module. → `modules_and_namespace`

**Guarantees**
- A new dict each call; changing it or the original modules dict leaves the library alone. → `modules_and_namespace`

**Not tested, on purpose**
- ImportError here: the constructor already imports the modules. (covered) → `constructor_invalid_raises[unimportable-module]`

## SymbolLibrary.symbols2index

**Behaviour**
- Maps each token to its position in insertion order. → `add_remove_update_order_len_and_index`

**Guarantees**
- Indices shift after a removal. → `add_remove_update_order_len_and_index`

## SymbolLibrary.from_symbol_list

**Behaviour**
- 25 variables by default; const_symbol=None gives no constant. → `from_symbol_list_defaults`
- const_symbol names the free constant. → `const_symbol_names_the_free_constant[from_symbol_list]`

**Edge cases**
- Listing C or an in-range X_i is accepted, without duplicates. → `from_symbol_list_defaults`
- Error hints: an out-of-range variable names X_0..X_n and num_variables; C names const_symbol. → `from_symbol_list_error_hints`

**Raises**
- ValueError: an unknown token. → `constructor_invalid_raises[unknown-token-from-list]`
- ValueError: a negative num_variables, a colliding or empty const_symbol. → `negative_num_variables_raises[from_symbol_list]`, `const_symbol_colliding_with_token_raises[from_symbol_list]`, `empty_const_symbol_raises[from_symbol_list]`

**Regressions**
- A whole expression as a token gets a hint naming add_symbol (issue #7). → `from_symbol_list_error_hints[whole-expression]`
- With no variables the hint says so, not X_0..X_-1. → `from_symbol_list_hint_without_variables`

## SymbolLibrary.default_symbols

**Behaviour**
- Every predefined token in catalogue order; 54 tokens with the default 25 variables. → `default_symbols_catalogue`
- The documented unit rules. → `default_unit_rules`
- Precedences: leaves LEAF, prefix fn > 0, postfix fn <= 0, operators 100/200/300. → `default_precedences`
- Variables render as X_{i}. → `default_symbols_catalogue`

**Guarantees**
- Every token computes what its name says, checked against NumPy. → `default_symbols_evaluate_as_named`

**Raises**
- ValueError: a negative num_variables, a predefined or empty const_symbol. → `negative_num_variables_raises[default_symbols]`, `const_symbol_colliding_with_token_raises[default_symbols]`, `empty_const_symbol_raises[default_symbols]`

## SymbolLibrary.__enter__, SymbolLibrary.__exit__

**Behaviour**
- A with block activates the library and returns it; leaving restores the previous one, also after an exception. → `with_block_activates_and_restores`

**Guarantees**
- A with block applies to its own thread only. → `set_default`

**Regressions**
- The same library works in nested and concurrent with blocks (exit raised RuntimeError). → `same_library_in_overlapping_with_blocks`

## SymbolLibrary.get_active

**Behaviour**
- The innermost with block's library, else the set_default library. → `with_block_activates_and_restores`, `set_default`

**Raises**
- RuntimeError: no with block and no default. → `with_block_activates_and_restores`

## SymbolLibrary.get_or_default

**Behaviour**
- The active library, else the set_default library, else a new default_symbols() library. → `get_or_default`

**Guarantees**
- The fallback is new on each call, so changes to it are not kept. → `get_or_default`

## SymbolLibrary.set_default

**Behaviour**
- Sets the fallback library; None clears it. → `set_default`

**Guarantees**
- The default is global: other threads see it. → `set_default`

## SymbolLibrary.to_dict

**Behaviour**
- Keys: format_version 1, type, symbols in order, modules, num_variables. → `library_to_dict_fields`
- Saves the type strings op, fn, lit, const and var. → `library_round_trip_keeps_type_strings`

## SymbolLibrary.from_dict

**Behaviour**
- A round trip keeps the symbols, the free constant, the modules and the next var column. → `library_round_trip_keeps_type_strings`
- A hand-written file with each type string loads. → `library_round_trip_keeps_type_strings`

**Edge cases**
- A library without a free constant loads with constant_symbol None. → `library_round_trip_keeps_type_strings`
- Old saves: no format_version (means 1), no type, no modules and no preamble, a NumPy preamble; preamble is ignored when modules is given. → `library_from_dict_legacy`

**Raises**
- ValueError: format_version not 1, a bad preamble line, two constants, the np alias, an invalid symbol. → `library_from_dict_invalid_raises`
- KeyError: no symbols or num_variables. ImportError: an unimportable module. → `library_from_dict_invalid_raises`

**Regressions**
- A key that differs from its symbol, or a wrong type, raises (it loaded). → `library_from_dict_invalid_raises[key-differs-from-symbol]`, `library_from_dict_invalid_raises[wrong-type]`
- A non-dict symbols value raised AttributeError, now ValueError. → `library_from_dict_invalid_raises[symbols-not-dict]`, `library_from_dict_invalid_raises[symbol-entry-not-dict]`

## SymbolLibrary.__copy__, SymbolLibrary.__deepcopy__

**Behaviour**
- Same symbols, free constant and modules; changing either library leaves the other alone. → `copy_is_independent`
