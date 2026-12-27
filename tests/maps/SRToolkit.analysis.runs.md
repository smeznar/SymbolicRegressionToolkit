# SRToolkit.analysis.runs

Tests: `tests/analysis/test_runs.py`

Decided: a result that holds the same model twice is misuse, `iter_models` is not tested with it. A grid
raises for a noise kind it does not have; elsewhere a known kind that no run has is not an error.

## select

**Behaviour**
- Done jobs of a grid are the runs, the others are missing. → `done_and_missing_runs`
- Values of a filter are alternatives, filters are combined, dataset names work without the hash. → `filters_combine`
- `where` comes after the filters, reads each run once and ignores the missing ones. → `where_on_a_grid`, `where_sees_only_runs_that_pass_the_filters`
- A noisy result gets the name of its clean dataset; a kind filter keeps runs without noise. → `noise_is_read_from_the_result`

**Guarantees**
- Selecting from a grid reads no result. → `reads_no_file_until_load`
- Narrowing Runs equals filtering the grid at once. → `narrowing_equals_selecting_at_once`
- Loaded results describe the same runs as the grid. → `loaded_results_describe_the_same_runs`

**Edge cases**
- An empty list selects nothing, for every filter. → `empty_filter_selects_nothing`

**Raises**
- ValueError: a value no run has, named in the message. → `unknown_value_raises`
- ValueError: a noise kind the grid does not have. → `kind_not_in_the_grid_raises`
- ValueError: two results of one run, unless filtered out. → `results_with_a_seed`
- TypeError: a wrong source, also inside a list. → `wrong_source_raises`

**Regressions**
- A known kind raised if no run had noise. → `noise_kind_of_only_clean_runs`
- A grid's dataset made with `with_noise` counted as clean. → `noise_of_the_dataset_itself`
- Other "noise" metadata of the user raised. → `other_noise_metadata_is_ignored`
- Results without a dataset name were taken for the same run. → `results_with_a_seed`

## Run, Run.load

**Behaviour**
- Each load reads the file again. → `reads_no_file_until_load`
- repr has only the public fields. → `run_repr_shows_the_public_fields`
- The checkpoint of a moved grid is found next to the result. → `checkpoint_of_a_moved_grid`

**Raises**
- FileNotFoundError: a missing run. → `done_and_missing_runs`
- ValueError: a result scored by another ranking. → `result_of_another_ranking_is_refused`

## Runs, Runs.__len__, Runs.__iter__, Runs.__getitem__, Runs.__repr__

**Behaviour**
- Length, iteration, index and repr. → `runs_behave_like_a_list`
- A slice is Runs, without missing ones. → `slice_gives_runs`

## Runs.__add__

**Behaviour**
- A run in both is kept once, the missing ones of both are kept, the operands do not change. → `overlap_is_kept_once`
- A run missing in one and done in the other is done. → `missing_run_done_elsewhere`

**Raises**
- ValueError: two results of one run, also a grid's run and its loaded result. → `two_results_of_one_run_raise`, `loaded_results_describe_the_same_runs`

## collect

**Behaviour**
- One row per done run: what identifies it, the values, the functions; results are read one at a time. → `rows_of_a_grid`
- A value only some runs have is None for the others; a stored nan or None is kept. → `augmentation_only_some_runs_have`

**Edge cases**
- No runs give no rows. → `no_runs`

**Raises**
- ValueError: a name no run has; the message lists the available ones. → `value_of_no_run_raises`
- ValueError: `all_models` of a compact result. → `all_models_that_were_not_kept_raise`
- ValueError: two columns of one name. → `repeated_column_raises`

**Regressions**
- Augmentations with a dot in their name were not found. → `names_with_dots`

## iter_models

**Behaviour**
- Each scope or list of scopes gives its models once, for full, compact and reloaded results. → `scopes`
- A full result gives all its models, not its top_k. → `full_result_gives_every_model`
- "all" of a compact result reads the checkpoint, with the refit and augmentations of the kept models. → `all_gives_the_kept_versions`
- `augmented_by` does not need the checkpoint. → `augmented_by`

**Guarantees**
- Adding a scope never loses an augmented model. → `augmented_copy_in_one_scope_is_found`

**Raises**
- ValueError: not all models were kept and there is no checkpoint; FileNotFoundError: it is gone. → `unreachable_models_raise`
- ValueError: an unknown scope or augmentation, when called. → `invalid_arguments_raise`
