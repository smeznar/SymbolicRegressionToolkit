# SRToolkit.dataset.data_split

Tests: `tests/test_data_split.py`

Not tested anywhere, on purpose: `==` between two splits (raises numpy's ValueError; default dataclass
behaviour, decided), and validation of `arrays` (none: a missing "X", unequal lengths or non-arrays are
accepted, decided).

## DataSplit, DataSplit.X, DataSplit.y

**Behaviour**
- X and y return the stored "X" and "y" arrays themselves, not copies. → `x_and_y_return_the_stored_arrays`
- y is None without a "y" array; other arrays are kept. → `y_is_none_without_targets`
- data_source defaults to None and keeps a given source. → `data_source_defaults_to_none_and_keeps_given_source`

**Edge cases**
- X on a split without an "X" array raises KeyError (decided, not documented). → `x_missing_raises_key_error`

**Not tested, on purpose**
- With a source the arrays are not saved and are regenerated on load. (covered) by tests/test_dataset.py
  TestDataSplits::test_aux_split_with_source_regenerated_not_stored
- Without a source the arrays are saved with the dataset. (covered) by tests/test_dataset.py
  TestDataSplits::test_aux_entry_added_later_is_saved
