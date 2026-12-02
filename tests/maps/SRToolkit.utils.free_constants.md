# SRToolkit.utils.free_constants

Tests: `tests/utils/test_free_constants.py`

Not tested anywhere, on purpose: the exact wording of error messages. Tests match the key words a
user needs (the bad value, the argument to change).

## Constant

**Behaviour**
- Specs equal after normalisation compare and hash equal. → `equal_specs_compare_and_hash_equal`
- Changing any one field makes two specs unequal. → `specs_differing_in_one_field_are_unequal`

**Guarantees**
- A spec cannot be changed after creation. → `fields_cannot_be_reassigned`

**Edge cases**
- Infinite bounds and a value on either bound are accepted. → `accepts_domain_edges`
- bounds become a tuple of two floats (list, numpy scalars, array). → `normalises_bounds_to_tuple_of_floats`
- value becomes a float (int, numpy float). → `normalises_value_to_float`
- Label, inherited bounds, template with a value, fixed outside bounds are accepted. → `accepts_fields_checked_later`

**Raises**
- TypeError: label, prior, bounds, value or fixed of the wrong type (bool, complex, str). → `invalid_arguments_raise`
- ValueError: bounds not increasing or NaN, value NaN/inf/outside bounds, fixed without value. → `invalid_arguments_raise`

**Not tested, on purpose**
- Huge ints in bounds or value raise OverflowError. (decided: rare, OverflowError is clear)
- bounds accepts any 2-element iterable, not only list, tuple, array. (decided: not enforced)
- np.bool_ is not special-cased beyond the fixed TypeError case. (covered) `invalid_arguments_raise[numpy-bool-fixed]`

## Constant.to_dict, Constant.from_dict

**Behaviour**
- to_dict has the five keys, unset ones None, bounds a list. → `to_dict_layout`
- from_dict after a JSON round trip gives an equal spec. → `round_trip_through_json`
- Unknown keys in the dict are ignored. → `from_dict_ignores_unknown_keys`
- A missing key raises ValueError naming every missing key. → `from_dict_missing_keys_raise`

**Raises**
- ValueError: invalid values, as for Constant. → `from_dict_invalid_values_raise[reversed-bounds]`
- TypeError: invalid types, or a sampler class that is not a sampler. → `from_dict_invalid_values_raise[str-value]`
- ImportError: an unimportable sampler class (decided detail). → `from_dict_invalid_values_raise[unimportable-sampler]`

**Regressions**
- A missing key raised a bare KeyError, not a ValueError naming it. → `from_dict_missing_keys_raise`

## uniform_default

**Behaviour**
- Returns a template with prior U(lower, upper), not mirrored, and those bounds. → `uniform_default_is_uniform_template`
- Each call returns a new equal spec with its own prior. → `uniform_default_returns_new_spec_each_call`

**Raises**
- TypeError, ValueError: invalid or non-finite constant_bounds, naming constant_bounds. → `uniform_default_invalid_bounds_raise`

**Regressions**
- Bad type or order said "Constant 'bounds'", not constant_bounds. → `uniform_default_invalid_bounds_raise[scalar]`

## _spec_key (internal)

**Behaviour**
- The key does not depend on the order of the specs. → `order_independent`
- Prior numbers count as floats however typed. → `compares_prior_numbers_as_floats`
- A change in any field or in the set of specs changes the key. → `changes_with_each_field`

**Guarantees**
- No specs give "", which adds nothing to seeds. → `spec_key_is_empty_without_specs`
