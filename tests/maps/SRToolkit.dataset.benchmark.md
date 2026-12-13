# SRToolkit.dataset.benchmark

Tests: `tests/test_benchmark.py`

Not tested anywhere, on purpose: the `format_version` and `type` keys of `to_dict` (decided), the
shallow copy of the benchmark metadata in `add_dataset` (decided), `to_dict` output aliasing internal
state (decided), the exact wording of error messages (tests match the argument name or key words).
Equivalent through the public API: `add_dataset` stores ground-truth constant specs in the given order
(`Dataset` sorts them by label itself) and a misspelled `data_source` key in the entry (`Dataset.from_dict`
reads a missing one as None). The private entry dict is not tested.

## Item 35: tests of other modules (internal)

These tests build the built-in benchmarks and move to their own modules in item 35. They are listed here
so that every test in the file is referenced.

- Feynman entries (format 5) score and constrain as recorded. → `builtin_scores_unchanged`
- Built-in benchmarks carry a FallbackSource; force_generate pins sampling. → `builtin_benchmarks_use_fallback_source`
- SRSD bonus 6 squares epsilon (regression, SRSD catalogue). → `srsd_bonus_6_squares_epsilon`

## Benchmark

**Behaviour**
- Bare Datasets are named BM_1, BM_2; a tuple keeps its name. → `init_names_datasets_from_one`

**Raises**
- ValueError: a malformed element or a duplicate name. → `init_invalid_datasets_raises`

**Regressions**
- The removed base_dir argument is rejected. → `init_has_no_base_dir`
- The caller's metadata dict was shared. → `init_copies_metadata`

## Benchmark.add_dataset_instance

**Behaviour**
- A renamed copy is stored; the caller's Dataset is unchanged. → `add_dataset_instance_stores_renamed_copy`

**Raises**
- ValueError: re-using a name keeps the first entry's data (also for add_dataset, add_from_samplers). → `add_duplicate_name_raises`

## Benchmark.add_dataset

**Behaviour**
- An (X, y) entry is listed, cached at add and builds the given arrays. → `add_dataset_xy_builds_same_data`
- A bare X gets y from ground_truth when the ranking needs targets. → `add_dataset_computes_y_from_ground_truth`
- A later add under the same keys replaces the cached data. → `add_dataset_replaces_cached_data`
- data_source wins over dataset and is used at first build only. → `add_dataset_data_source_is_lazy`
- A given original_equation is kept; None derives it. → `add_dataset_original_equation`
- dataset_metadata is benchmark metadata merged under it. → `dataset_metadata_merged_over_benchmark`
- Every Dataset argument reaches the built Dataset. → `add_dataset_forwards_dataset_arguments`

**Raises**
- ValueError: no data, column mismatch, missing or unfixed ground truth, unimportable ranking. → `add_dataset_invalid_raises_and_writes_nothing`

**Edge cases**
- Further rejected inputs (0 evaluations, unknown ranking, one- or three-tuples). → `add_dataset_rejects_detail_inputs`
- A ground truth failing on bare X raises ValueError chained. → `add_dataset_chains_ground_truth_eval_error`
- bed on a bare X needs no ground truth. → `add_dataset_bed_without_ground_truth`
- A SampleSource inside a FallbackSource needs a ground truth. → `fallback_sample_source_needs_ground_truth`
- Auto names skip taken ones; a failed add uses no index. → `add_dataset_auto_name_skips_used_and_failed`

**Regressions**
- An (X, y) entry without ground_truth warned. → `add_dataset_without_ground_truth_does_not_warn`

## Benchmark.add_from_samplers

**Behaviour**
- Data is drawn and cached at first build, not at add. → `add_from_samplers_generates_on_first_build`
- The same seed gives the same data, another seed other data. → `add_from_samplers_seed_reproducible`
- A {token: sampler} mapping assigns each sampler to its column. → `add_from_samplers_accepts_sampler_mapping`
- No library: the Expression's, else default_symbols(n). → `add_from_samplers_default_library`
- Same arguments and seed give Dataset.from_samplers' X, y and config. → `add_from_samplers_matches_dataset_from_samplers`

**Raises**
- ValueError: missing samplers, an unfixed constant, 0 evaluations. → `add_from_samplers_invalid_raises`

## Benchmark.create_dataset

**Behaviour**
- Each call returns a new Dataset; edits do not leak back. → `create_dataset_returns_independent_copies`
- n_samples draws seeded fresh rows; the stored data is unchanged. → `create_dataset_n_samples_draws_fresh_rows`

**Raises**
- ValueError: unknown name, no samplers, n_samples < 1, lost cached data. → `create_dataset_invalid_raises`

**Edge cases**
- A bad saved config keeps its error type; ValueError names the dataset. → `create_dataset_config_errors`

## Benchmark.list_datasets

**Behaviour**
- Sorted by variable count then name; filtered by count. → `list_datasets_sorts_and_filters`
- verbose prints name, count and equation, and builds nothing. → `list_datasets_verbose_lines`

**Edge cases**
- An empty benchmark lists and prints nothing. → `list_datasets_empty`
- No equation: name and count only, aligned, no trailing spaces; "1 variable". → `list_datasets_verbose_without_equation_and_instance`

## Benchmark.to_dict, Benchmark.from_dict

**Behaviour**
- from_dict(to_dict()) rebuilds every entry's data, also via JSON. → `to_dict_from_dict_roundtrip`

**Guarantees**
- from_dict leaves its input dict unchanged, also through the loaded metadata. → `from_dict_does_not_mutate_input`

**Edge cases**
- An entry without num_variables counts its library's variables. → `from_dict_infers_num_variables_from_library`
- Only benchmark_name given: version 1.0.0, no datasets. → `from_dict_minimal_dict`
- Entries of formats 2-4 build the cached data. → `from_dict_reads_old_entry_formats`

**Raises**
- ValueError: a .zip path points to share.load. → `from_dict_rejects_zip_path`
- ValueError: a dict without benchmark_name. → `from_dict_missing_benchmark_name_raises`
