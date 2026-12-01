# SRToolkit.utils.serialization

Tests: `tests/utils/test_serialization.py`

Round-trip tests (encode, JSON dump/load, decode) check both functions together; they compare
types, dtypes, shapes and key order, with nan matching nan.

## to_json_safe, from_json_safe

**Behaviour**
- Python scalars come back with the same type, incl. big ints, bool, nan and inf. → `round_trip_scalars`
- Arrays keep dtype and shape: 0-d, empty axes, float32, int/uint extremes, bool, <U3. → `round_trip_arrays`
- Object arrays keep shape and decode each element: ragged arrays, mixed, 2-d. → `round_trip_object_arrays`
- Nested tuples, empty containers and dict key order survive. → `round_trip_containers`
- Non-str keys survive: None, bool, int, float, nested tuples; 1 and "1" stay distinct. → `round_trip_dict_keys`
- A str-keyed dict using a reserved key comes back as data, not a marker. → `round_trip_dict_keys[reserved-__ndarray__]`, `round_trip_dict_keys[reserved-__tuple__]`, `round_trip_dict_keys[reserved-__dict__]`

**Guarantees**
- Any generated supported value survives; the encoded form is unchanged by JSON. → `round_trip_property`

**Edge cases**
- Numpy scalars, also in values and keys, come back as the equal Python scalar. → `round_trip_scalars[np.float32-widens]`, `round_trip_scalars[np.uint64-max]`, `round_trip_containers[nested-numpy-scalars]`, `round_trip_dict_keys[np.int64-key]`
- int, float and str subclasses (IntEnum, str Enum) come back as the base type. → `round_trip_scalars[IntEnum-to-int]`, `round_trip_scalars[str-enum-to-str]`, `round_trip_scalars[float-subclass-to-float]`
- OrderedDict, defaultdict, list subclass, namedtuple, ndarray subclass lose their class. → `round_trip_containers`, `round_trip_arrays[ndarray-subclass]`
- Byte order is kept; Fortran memory order is not. → `round_trip_arrays[>f8-byte-order]`, `round_trip_arrays[fortran-order]`
- An object array of equal-length lists keeps shape (2,). → `round_trip_object_arrays[equal-length-lists-keep-shape-(2,)]`

## to_json_safe

**Behaviour**
- An array becomes the marker with dtype, shape and data; marker field order is free. → `array_marker_format`
- Tuples and non-str-keyed dicts become markers; a str-keyed dict stays plain. → `container_marker_format`
- Numpy scalars become exactly bool, int, float or str. → `numpy_scalars_encode_to_exact_python_types`

**Guarantees**
- Does not mutate the input; every container in the result is new. → `encode_does_not_mutate_input_and_returns_new_containers`

**Edge cases**
- 0-d array: data is a scalar. nan and inf stay floats. → `array_marker_format[0-d-scalar-data]`, `array_marker_format[nan-inf-floats]`
- Object array elements are encoded recursively. → `array_marker_format[object-ragged]`
- A str-keyed dict with a reserved key is escaped through `__dict__`. → `container_marker_format[reserved-key-escaped]`

**Raises**
- TypeError naming the type and location: complex, bytes, set, datetime64, objects. → `unsupported_value_raises_type_error_with_location`
- TypeError: arrays of unsupported dtype, masked arrays, longdouble (where wider than 64 bits). → `unsupported_value_raises_type_error_with_location`
- TypeError at `dict key at <dict path>`: an unsupported key, also inside a tuple key. → `unsupported_value_raises_type_error_with_location[frozenset-key-nested]`, `unsupported_value_raises_type_error_with_location[bad-element-in-nested-tuple-key]`
- path replaces "obj" in the location at every nesting level. → `path_prefixes_error_location`

**Regressions**
- A MaskedArray subclass is named by its class (was "ndarray of dtype ..."). → `unsupported_value_raises_type_error_with_location[masked-array-subclass]`

## from_json_safe

**Behaviour**
- An array marker without dtype (old saves) decodes with NumPy's default dtype. → `legacy_marker_decodes_with_numpy_defaults`

**Guarantees**
- Does not mutate the input; every container in the result is new. → `decode_does_not_mutate_input_and_returns_new_containers`

**Edge cases**
- A marker is recognised by its key, whatever its value (`"__ndarray__": False`). → `legacy_marker_decodes_with_numpy_defaults[recognised-by-key-presence]`
- Scalars and tuples are returned as is; markers inside a tuple are not decoded. → `non_container_values_returned_unchanged`

**Raises**
- KeyError: an array marker without "data", also when nested. → `marker_without_data_raises_key_error`
