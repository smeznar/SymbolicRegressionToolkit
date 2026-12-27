# SRToolkit.evaluation.results

Tests: `tests/evaluation/test_results.py`

Not tested anywhere, on purpose: the wording of error and warning messages (decided: tests match the
exception or warning type and the argument name only), and the parameter rounding in the printed model
line (decided: display formatting).

## ResultAugmenter, ResultAugmenter.__init_subclass__, ResultAugmenter.write_results

**Behaviour**
- A subclass's `_type` is its import path and resolves back to the subclass. → `subclass_type_is_its_import_path`

**Not tested, on purpose**
- Storing `name` on the instance. (covered) `augments_all_or_selected` (name is the augmentation key)

## ResultAugmenter.format_eval_result, ResultAugmenter.format_model_result

**Behaviour**
- Eval result: one indented `key: value` line per entry, without `_type`. → `default_format_eval_result_is_one_line_per_entry`
- Model result: `key=value` pairs joined by ", ", without `_type`. → `default_format_model_result_joins_pairs`

## ResultAugmenter.sort_key

**Not tested, on purpose**
- NotImplementedError by default, naming the class. (decided: tested through `top_models_by_raises`
  in tests/utils/test_types.py)

## ResultAugmenter.to_dict, ResultAugmenter.from_dict

**Behaviour**
- A subclass need not implement the optional hooks; they raise NotImplementedError. → `optional_hooks_raise_not_implemented`

**Regressions**
- to_dict was abstract, so a subclass without it could not be created. → `optional_hooks_raise_not_implemented[to_dict]`

## Results, Results.__getitem__, Results.__iter__, Results.__len__

**Behaviour**
- Indexing (incl. negative) and iteration follow the order of adding; can iterate repeatedly. → `list_access_follows_order_of_adding`

**Edge cases**
- A new Results has length 0, iterates nothing and prints nothing. → `new_results_is_empty`

**Raises**
- TypeError: float, str or slice index. → `invalid_index_raises[float]`, `invalid_index_raises[str]`, `invalid_index_raises[slice]`
- IndexError: index past the end or before the start. → `invalid_index_raises[past-end]`, `invalid_index_raises[before-start]`

**Regressions**
- A NumPy integer index raised TypeError (only `int` passed the check). → `numpy_integer_index_is_accepted`

## Results.__add__, Results.__iadd__

**Behaviour**
- `a + b` is a new Results, a's results first; operands unchanged. → `add_returns_new_results_these_first`
- `a += b` appends b's results to a itself; b unchanged. → `iadd_appends_in_place`
- Both warn when the same score of one dataset comes from different test data; results without a dataset name are not checked (decided). → `merge_warns_on_different_test_data`

**Raises**
- TypeError: non-Results operand (via NotImplemented). → `non_results_operand_raises_type_error`

**Regressions**
- A non-Results operand raised AttributeError. → `non_results_operand_raises_type_error`

## Results._add_results (internal)

Tested through `Evaluator.get_results` and `Results.from_checkpoint`.

**Behaviour**
- `metadata["dataset_name"]` moves to `dataset_name`; the rest of the metadata stays. → `dataset_name_moves_out_of_metadata`
- Approach name, top_k, threshold, default constant and limits are stored. → `result_stores_the_run_settings`
- With a summary the result is compact: top models, an empty history. → `compact_result_keeps_top_models_and_no_history`
- Reevaluated models rank by their new errors, alike in full and compact results. → `reevaluated_models_rank_alike_in_full_and_compact`
- Trace measures describe the search, also after a reevaluation. → `search_measures_ignore_reevaluation`
- Warns above the large-run model limit, not for a compact result. → `large_run_warns`

**Guarantees**
- A result is a snapshot: later evaluations do not change it. → `result_is_unchanged_by_later_evaluations`
- The large-run warning points at the user's call site. → `large_run_warning_points_at_the_caller`

**Not tested, on purpose**
- Deep copy of `limits` (decided: defensive, unobservable, the Evaluator never edits it in place; accepted mutation survivor).
- The caller-frame test is deselected under mutmut (its trampoline shifts the frame).

## Results.print_results

**Behaviour**
- `None` prints every experiment in order with a header; an index prints one without. → `prints_every_experiment_in_order`, `prints_only_the_selected_experiment`
- `model_scope` pareto (default) / best / top / all selects the models of the detailed output. → `model_scope_selects_models`
- A model line shows expression, error and parameters under `Models:`. → `detailed_model_line_shows_expression_error_params`
- A model whose error improved after the search also shows `(search: ...)`. → `detailed_print_shows_the_search_error_of_improved_models`
- Augmentation data is printed as its augmenter formats it, optionally filtered. → `augmentations_shown_as_formatted`
- An augmenter that formats to "" leaves the output unchanged. → `empty_formatted_text_prints_nothing`
- Metadata is printed only with `detailed`. → `prints_each_field_of_a_result`
- A run that is not deterministic is marked as not reproducible. → `marks_not_reproducible_run`
- A run that read the targets is marked. → `marks_run_that_read_the_targets`
- A single-pass run is marked, instead of the line on the targets. → `marks_single_pass_run`

**Edge cases**
- "all" on a compact result raises before anything is printed; only printed results are checked. → `model_scope_all_on_compact_raises_before_printing`, `model_scope_all_skips_check_for_unprinted_compact`
- No models: no Models section, empty best expression, nan error. → `detailed_print_without_models`

**Raises**
- ValueError: unknown `model_scope`. → `unknown_model_scope_raises`

**Regressions**
- An unknown `model_scope` acted as "all". → `unknown_model_scope_raises`
- An augmenter formatting to "" still printed its `--- name ---` header. → `empty_formatted_text_prints_nothing`

**Edge cases (details)**
- Dataset, approach, success, stop reason, time and metadata are printed when set. → `prints_each_field_of_a_result`
- Unset dataset, approach and empty metadata are not printed. → `unset_dataset_and_approach_are_not_printed`
- Data whose `_type` is no augmenter class prints in the default format under its `--- name ---` header. → `unknown_augmenter_type_prints_generic`

**Not tested, on purpose**
- `Models:` and `Metadata:` label wording beyond the one `Models:` check (decided: wording).
- Model augmentation holding only `_type` prints no line (decided: trivial; the empty-text rule is pinned by `empty_formatted_text_prints_nothing`).

## Results.augment

**Behaviour**
- `None` augments all results; an index only that one. → `augments_all_or_selected`
- A list of augmenters is applied in order. → `augmenters_applied_in_order`
- A raising augmenter warns and is skipped; the others run, its partial data stays. → `raising_augmenter_is_skipped_with_warning`

**Raises**
- IndexError / TypeError: bad `experiment_number`. → `invalid_index_raises[past-end]`

**Regressions**
- The skip warning named neither the call site nor the index. → `augment_warning_points_at_the_caller_and_names_the_index`

## Results.save, Results.load

**Behaviour**
- Load gives back what was saved (explicit file, existing or new directory, `str` or `Path`); save changes nothing. → `save_load_round_trip`
- The file has no whitespace. → `saved_file_has_no_whitespace`
- A failed save keeps the previous file whole and leaves no temp file. → `failed_save_keeps_previous_file`
- The temp file is written next to the target. → `save_writes_its_temporary_file_next_to_the_target`

**Edge cases**
- Empty Results round-trips. → `empty_results_round_trip`
- A file without `format_version` or `"type"` loads as format 1 Results. → `missing_version_and_type_load_as_results`

**Raises**
- save: ValueError for a wrong extension, OSError for an uncreatable directory. → `save_errors`
- load: FileNotFoundError, ValueError for extension or unsupported version. → `load_errors`
- load: ValueError for JSON that is not a saved Results (other type, not a dict). → `load_rejects_json_that_is_not_results`
- load: FileNotFoundError for a missing extensionless directory. → `load_errors[missing-extensionless-dir]`

**Regressions**
- The saved file had mode 0600 instead of the umask's. → `saved_file_has_a_normal_files_mode`
- load raised ValueError for a missing extensionless path instead of FileNotFoundError. → `load_errors[missing-extensionless-dir]`
- load of another JSON type gave KeyError / AttributeError. → `load_rejects_json_that_is_not_results`

**Not tested, on purpose**
- JSON indentation and the open mode of `load` (equivalent mutants).
- Round trips of augmentation types (covered) by the types and result_augmentation maps.

## Results.from_checkpoint

**Behaviour**
- Equals the `get_results` result plus stop reason, also with the writer open or mid-run. → `from_checkpoint_equals_get_results`
- `keep_all_models=False` gives the compact result of `get_results`. → `from_checkpoint_compact_equals_get_results`
- Gives the errors and constants of the search, not reevaluated ones. → `from_checkpoint_gives_the_search_values`
- Default arguments (top_k 100), wall time and limits are as for `get_results`. → `from_checkpoint_defaults_wall_time_and_limits_as_get_results`
- The seed is in the result, its file and the one from a checkpoint. → `seed_is_recorded`
- Settings such as metadata come from the last session. → `from_checkpoint_uses_last_session_settings`
- Reads committed calls without blocking the writer. → `from_checkpoint_sees_committed_calls_without_blocking_writer`
- The checkpoint reference is the file's absolute path. → `from_checkpoint_sets_absolute_reference`
- The saved symbol library is restored and used by best_expression. → `from_checkpoint_restores_symbol_library`
- A run with a non-deterministic ranking stays marked. → `from_checkpoint_keeps_not_deterministic`

**Edge cases**
- Missing header entries: symbol_library None, deterministic True, targets_accessed and single_pass None. → `from_checkpoint_without_saved_library`
- Nothing committed: no skips, no wall time, empty trace. → `from_checkpoint_before_any_commit`

**Raises**
- FileNotFoundError: missing file. → `from_checkpoint_errors[missing]`
- ValueError: not a checkpoint; `top_k=0` on a compact result, checked before the file. → `from_checkpoint_errors[not-a-checkpoint]`, `from_checkpoint_errors[compact-top-k-0]`

**Regressions**
- Close committed without saving skips and wall time. → `from_checkpoint_equals_get_results[unstopped-closed]`

**Not tested, on purpose**
- Defaults of `limits`/`skips` inside from_checkpoint (equivalent: the values are always passed).
- False over resumed sessions if any was not deterministic. (covered) `test_resumed_run_stays_not_deterministic` in test_evaluator.py
- targets_accessed over resumed sessions. (covered) `test_read_is_kept_by_checkpoint_and_resume` in test_evaluator.py

## Results.from_checkpoint (EvalResult.open_checkpoint)

The checkpoint-reading `EvalResult.open_checkpoint` (defined in `SRToolkit.utils.types`) is tested here, since the types map defers to these tests.

**Behaviour**
- Opens the checkpoint read-only; its models are the full run's, at the incumbents' indices. → `open_checkpoint_reads_all_models`
- `path` overrides a moved file; the reference is unchanged. → `open_checkpoint_path_override`

**Raises**
- ValueError / FileNotFoundError: no reference, missing file, other run, not a checkpoint, extra part. → `open_checkpoint_errors`

**Edge cases**
- The extension hint appears only when every differing part is a limit (decided, types review). → `open_checkpoint_hints_at_an_extension_only_when_limits_differ`

**Regressions**
- An unreadable header left the store open. → `open_checkpoint_closes_the_store_when_the_header_is_unreadable`
