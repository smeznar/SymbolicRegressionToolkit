# SRToolkit.utils.units

Tests: `tests/utils/test_units.py`

Not tested anywhere, on purpose: the exact wording of error messages (16 surviving mutants). Tests
match the key words a user needs (the bad name or value, `int|Fraction`, `kind`, `exponent`).

## Unit

**Behaviour**
- Names expand to base dimensions: base, derived, merged, fractional, custom, None. → `unit_expands_names_to_base_dimensions`
- Each predefined unit, m to T, has its SI base dimensions. → `predefined_units_have_si_base_dimensions`
- Equal when the dimensions match, however built; equal units hash alike. → `equality_and_hash_ignore_construction_path`

**Guarantees**
- Changing the input dict afterwards leaves the unit alone. → `unit_is_independent_of_input_mapping`
- Assigning an existing or new attribute raises AttributeError. → `assigning_an_attribute_raises[unit-existing]`, `assigning_an_attribute_raises[unit-new]`
- Survives deepcopy and pickle. → `copy_and_pickle_round_trip`

**Edge cases**
- A zero exponent is dropped; Fraction(2, 1) equals 2. → `unit_expands_names_to_base_dimensions`, `equality_and_hash_ignore_construction_path[fraction-vs-int]`
- custom_units may be a single string; an unused custom name is ignored. → `unit_expands_names_to_base_dimensions[detail-custom-single-string]`, `unit_expands_names_to_base_dimensions[implied-unused-custom-ignored]`

**Raises**
- ValueError: an unknown or unconfirmed name; the message lists the predefined units. → `unit_rejects_invalid_input`
- ValueError: a custom name that is not a str or not an identifier. → `unit_rejects_invalid_input`
- ValueError: a predefined name (T, C, m) in custom_units. → `predefined_name_in_custom_units_raises`
- TypeError: an exponent that is a float, a string or a bool. → `unit_rejects_invalid_input`

## Unit.dimensions

**Behaviour**
- Non-zero Fraction exponents in name order (uppercase first). → `dimensions_are_name_ordered_and_read_only`

**Guarantees**
- Read-only: item assignment raises TypeError and changes nothing. → `dimensions_are_name_ordered_and_read_only`

## Unit.__mul__, Unit.__truediv__, Unit.__pow__

**Behaviour**
- * adds exponents, / subtracts them, ** multiplies them by an int or Fraction. → `unit_arithmetic`
- Custom dimensions combine like predefined ones. → `unit_arithmetic[custom-div]`

**Guarantees**
- Commutative *, a/b == a*b**-1, (a*b)**k == a**k*b**k, (a/b)*b == a. → `unit_arithmetic_laws`

**Edge cases**
- m/m and J**0 are dimensionless. → `unit_arithmetic[div-self]`, `unit_arithmetic[detail-pow-zero]`

**Raises**
- TypeError: ** with a float, a string or a bool. → `pow_rejects_non_rational_exponent`
- TypeError: * or / with a number, on either side. → `arithmetic_with_non_unit_raises_type_error`

## Unit.__str__, Unit.__repr__

**Behaviour**
- "1" if dimensionless, else name-ordered factors, e.g. "kg m^2 s^-2", "m^(1/2)". → `str_and_repr`
- repr is Unit('<str>'). → `str_and_repr`

**Edge cases**
- A negative fraction prints as "m^(-1/2)". → `str_and_repr[detail-negative-fraction]`

## Unit.to_dict

**Behaviour**
- {name: str(exponent)} in name order; {} if dimensionless. → `to_dict_exact_form`
- A unit, custom ones included, survives a JSON round trip. → `dict_json_round_trip`

## Unit.from_dict

**Behaviour**
- Exponents as int, Fraction, "1" or "1/2"; derived names expand. → `from_dict_reads_names_and_exponents`
- Predefined names (T) mean the predefined unit; others are custom, unconfirmed. → `from_dict_reads_names_and_exponents`

**Edge cases**
- A decimal string such as "0.5" is read exactly. → `from_dict_reads_names_and_exponents[detail-decimal-string]`

**Raises**
- ValueError: a non-identifier name. → `from_dict_rejects_invalid_data[non-identifier]`
- ValueError: a float, bool, non-number, empty, bracketed or x/0 exponent. → `from_dict_rejects_invalid_data`

## UnitRule

**Behaviour**
- SAME, MULTIPLY, DIVIDE, EXPONENT, DIMENSIONLESS have their kind and no exponent. → `rule_attributes`
- Equal by kind and exponent; equal rules hash alike. → `rule_equality_is_by_kind_and_exponent`

**Guarantees**
- Assigning an existing or new attribute raises AttributeError. → `assigning_an_attribute_raises[rule-existing]`, `assigning_an_attribute_raises[rule-new]`
- Survives deepcopy and pickle. → `copy_and_pickle_round_trip[rule]`, `copy_and_pickle_round_trip[power-rule]`

**Edge cases**
- power(1) is not SAME. → `rule_equality_is_by_kind_and_exponent[power1-vs-same]`

## UnitRule.arities

**Behaviour**
- SAME, DIMENSIONLESS (1, 2); MULTIPLY, DIVIDE, EXPONENT (2,); power (1,). → `rule_attributes`

## UnitRule.power

**Behaviour**
- Kind "power" with k as a reduced Fraction, from an int or a Fraction. → `rule_attributes`

**Edge cases**
- power(0) is accepted. → `rule_attributes[detail-power-zero]`

**Raises**
- TypeError: k is a float, a string or a bool. → `power_rejects_non_rational_k`

## UnitRule.__repr__

**Behaviour**
- UnitRule.SAME, UnitRule.power(2), UnitRule.power(Fraction(1, 2)); eval rebuilds it. → `rule_repr_builds_the_rule`

**Edge cases**
- A whole Fraction prints as an int: power(Fraction(4, 2)) is power(2). → `rule_repr_builds_the_rule[power-whole-fraction]`

## UnitRule.to_dict

**Behaviour**
- {"kind": kind}, plus "exponent": str(k) for power. → `rule_to_dict_and_round_trip`
- Every rule survives a JSON round trip. → `rule_to_dict_and_round_trip`

## UnitRule.from_dict

**Behaviour**
- A power exponent as int, Fraction, "2" or "1/2". → `rule_from_dict_forms`

**Edge cases**
- A decimal string is read exactly; other keys are ignored. → `rule_from_dict_forms[detail-decimal-string]`, `rule_from_dict_forms[detail-other-keys-ignored]`

**Raises**
- ValueError: kind missing, unknown or an attribute name (SAME). → `rule_from_dict_rejects_invalid_data`
- ValueError: a power exponent missing, float, bool, non-number or x/0. → `rule_from_dict_rejects_invalid_data`

**Regressions**
- A non-string kind raises ValueError (it raised TypeError). → `rule_from_dict_rejects_invalid_data[detail-non-string-kind]`
