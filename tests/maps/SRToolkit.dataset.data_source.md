# SRToolkit.dataset.data_source

Tests: `tests/test_data_source.py`

Not tested anywhere, on purpose: the exact wording of error messages and warnings (tests match the argument or
dataset name and key words), the stacklevel of the FallbackSource warning, and the `is_volatile` attribute
(removed; asserting an attribute's absence is a change detector).

## DataSource, DataSource.from_dict, DataSource.to_dict, DataSource.materialize

**Behaviour**
- from_dict rebuilds each source from its JSON'd to_dict, nested or not. → `from_dict_round_trips_each_source`
- from_dict(None) returns None (data supplied directly). → `from_dict_none_returns_none`
- A user-defined subclass round-trips without a registry. → `from_dict_reconstructs_user_subclass`
- to_dict holds the parameters and the fully-qualified class path. → `to_dict_lists_parameters_and_class_path`

**Raises**
- ValueError: a subclass's from_dict(None). → `subclass_from_dict_none_raises`
- ValueError, ImportError, TypeError: a dict naming no importable DataSource. → `from_dict_invalid_raises`

**Edge cases**
- A subclass without its own from_dict cannot be rebuilt (NotImplementedError). → `from_dict_without_override_raises`

**Not tested, on purpose**
- A None entry in FallbackSource's `sources` dict. (decided: not a user case; to_dict never writes one)
- DataSource.materialize is abstract. (covered) → `from_dict_reconstructs_user_subclass`

## UrlSource, UrlSource.from_dict, UrlSource.to_dict, UrlSource.materialize

**Behaviour**
- `<key>.npz` at the root or under `data/` lands at cache_path; timeout 60 s. → `materialize_extracts_dataset_file`
- Only the own benchmark and version part of a share archive is taken. → `materialize_takes_own_part_of_share_archive`
- Every data file is written, test and aux keys too, overwriting old ones. → `materialize_writes_sibling_files_and_overwrites`

**Edge cases**
- Only .npz, .npy and the top-level readme are extracted. → `materialize_extracts_only_data_files_and_readme`

**Raises**
- RuntimeError, ValueError: unreachable or unusable archive; nothing is written. → `materialize_invalid_archive_raises`
- RuntimeError: no file for the key, even when an old file exists. → `materialize_missing_key_raises_even_with_old_file`

**Regressions**
- An old cached file hid a missing key; refresh kept the stale data. → `materialize_missing_key_raises_even_with_old_file`
- Every archive member was extracted, not only data files and the readme. → `materialize_extracts_only_data_files_and_readme`

**Not tested, on purpose**
- TimeoutError propagation. (covered) → `materialize_extracts_dataset_file`

## SampleSource, SampleSource.from_dict, SampleSource.to_dict

**Behaviour**
- Missing n_samples and seed default to 10000 and None. → `from_dict_fills_defaults`
- "samplers" is saved only if set, pairs as UniformSampling; round trip. → `to_dict_from_dict_samplers`

**Raises**
- TypeError, ValueError: n_samples not a positive int. → `invalid_n_samples_raises`
- TypeError: samplers not a list of samplers and pairs; ValueError: a bad pair. → `invalid_samplers_raise`

**Edge cases**
- Empty samplers and a NumPy array as a pair are TypeErrors. (detail) → `invalid_samplers_raise[empty]`, `invalid_samplers_raise[numpy-array]`
- A set or a generator raises TypeError (a set was accepted in arbitrary order). (regression) → `invalid_samplers_raise[set]`, `invalid_samplers_raise[generator]`

**Regressions**
- Any n_samples was accepted and failed only when generating. → `invalid_n_samples_raises`

## SampleSource.materialize

**Behaviour**
- n_samples rows, column j drawn from sampler j; parent dirs created. → `materialize_draws_each_column_from_its_sampler`
- y is the ground truth, with its constants, evaluated on X. → `materialize_y_is_ground_truth_on_x`
- A ranking without targets (BED) gets X only; a free C is allowed. → `materialize_without_targets_writes_only_x`
- Rows with a non-finite target are redrawn; y still matches X. → `materialize_redraws_non_finite_rows`
- Rows with |y| above the float32 range are redrawn. → `materialize_redraws_targets_above_float32`
- Same seed gives the same data, another seed other data. → `materialize_seed_determines_data`
- seed=None gives different data on each call. → `materialize_unseeded_differs_between_calls`
- The source's own samplers replace the config's. → `materialize_uses_own_samplers`

**Guarantees**
- NumPy's global random state is left untouched. → `materialize_leaves_global_random_state_untouched`
- The config dict is not mutated. → `materialize_does_not_mutate_config`

**Edge cases**
- n_samples = 1 gives one row. → `materialize_draws_each_column_from_its_sampler[n=1]`
- Library and samplers read at top level or in background_knowledge. → `materialize_reads_both_config_layouts`
- No library in the config: default symbols, an active library is ignored. → `materialize_reads_both_config_layouts[active-library-ignored]`

**Raises**
- ValueError: no samplers, unknown ranking alias, no usable ground truth. → `materialize_unusable_config_raises`
- ValueError: a free constant, or a target that is never finite. → `materialize_unusable_config_raises[free-constant]`, `materialize_unusable_config_raises[never-finite]`
- TypeError, ImportError: a bad import-path ranking. → `materialize_bad_ranking_path_raises`
- ValueError: constant specs that do not fit the ground truth. → `materialize_bad_constant_specs_raise`
- ValueError: own samplers not one per variable of the library. (detail) → `materialize_own_samplers_wrong_count_raises`

**Regressions**
- np.random.seed reset NumPy's global state, also for BED (no targets). → `materialize_leaves_global_random_state_untouched`
- A free constant used to reach the Cython backend, which read past the empty array (issue #4). → `materialize_bad_constant_specs_raise[labelled]`, `materialize_bad_constant_specs_raise[spec-not-fixed]`

**Not tested, on purpose**
- The fallback name 'unnamed' when the config has no dataset_name. (decided: wording; Dataset.to_dict always writes it)
- The exact wording of the error messages. (wording)

## FallbackSource, FallbackSource.materialize, FallbackSource.from_dict, FallbackSource.to_dict

**Behaviour**
- The first succeeding source is used; later ones are not tried. → `materialize_stops_at_first_success`
- A failed download warns, then the data is sampled. → `materialize_samples_when_download_fails`

**Raises**
- RuntimeError: all sources fail, chained from the last error; all but the last warn. → `materialize_all_fail_raises_chained`
- ValueError: an empty source list, in the constructor and in from_dict. → `empty_sources_raises`

## NoisySource, NoisySource.from_dict, NoisySource.to_dict, NoisySource.materialize

**Behaviour**
- to_dict holds the base source, base key, level, kind (default gaussian), seed. → `to_dict_lists_parameters_and_class_path[noisy]`
- from_dict rebuilds it from its JSON'd to_dict, base source nested. → `from_dict_round_trips_each_source[noisy]`
- A missing base is cached first; y gets with_noise's noise, X unchanged. → `materialize_builds_base_then_adds_noise`
- A cached base is reused; the base source is not called. → `materialize_reuses_cached_base`

**Raises**
- ValueError: from_dict(None). → `subclass_from_dict_none_raises[noisy]`
- ValueError: the base data has no y. (detail) → `materialize_raises[base-no-y]`
- Errors of the base source propagate unchanged. → `materialize_raises[source-fails]`
- TypeError / ValueError: a non-real, negative or infinite level, an unknown kind, a seed that is not an int (None, a bool). → `invalid_raises`

**Not tested, on purpose**
- The config is passed to the base source under the base name. (decided: covered by the base cache path) → `materialize_builds_base_then_adds_noise`
- Drift of the base data. (decided: a data_cache concern, tested there)
- The base source must round-trip through to_dict (resolve rebuilds it). (decided: true of every source)
