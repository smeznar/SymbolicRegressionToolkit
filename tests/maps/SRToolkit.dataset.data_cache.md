# SRToolkit.dataset.data_cache

Tests: `tests/test_data_cache.py`

Not tested anywhere, on purpose: the `stacklevel` of the drift warning (decided), a UrlSource archive
overwriting sibling files and writing no sidecar (decided, recorded only), and the drift warning repeating on
every cache hit (decided).

## data_root, dataset_path

**Behaviour**
- data_root is `$SRTOOLKIT_DATA_DIR`, or the SRToolkit data folder from platformdirs if unset or empty, plus "data". → `data_root_follows_environment_variable`
- ValueError if the variable is a relative path, which named another folder after a chdir. → `relative_data_dir_raises`
- Path is root/benchmark/<version slug>/<key>.npz; split keys nest; nothing is created. → `dataset_path_layout`

## resolve

**Behaviour**
- On a miss the source writes the .npz at dataset_path (X and y). → `resolve_miss_writes_npz_at_dataset_path`
- A cache hit returns the file unchanged, without a warning. → `resolve_hit_returns_cached_file_unchanged`
- force=True regenerates even when cached. → `resolve_force_regenerates`
- A changed source, samplers, ground truth or constants warns, without regenerating. → `resolve_changed_config_warns`
- force=True records the new config: no warning afterwards. → `resolve_force_records_new_config`
- A UrlSource miss extracts the whole archive. → `resolve_url_source_extracts_whole_archive`

**Guarantees**
- Fields that generate no data and equivalent forms (old layout, key order) do not warn. → `resolve_equivalent_config_does_not_warn`
- The drift hash of a fixed config never changes, so old sidecars stay valid. → `drift_hash_is_stable_across_releases`

**Edge cases**
- config=None on a cached dataset returns its path untouched. → `resolve_without_config_returns_cached_path`
- A config without data source is not drift-checked (decided). → `resolve_sourceless_config_skips_drift_check`
- A missing or unreadable sidecar skips the check (decided). → `resolve_missing_or_corrupt_sidecar_skips_check`
- A failing source leaves no .npz and no sidecar behind (decided). → `resolve_failing_source_leaves_nothing`
- A source failing under force=True keeps the cached file (decided). → `resolve_failed_force_keeps_cached_file`

**Raises**
- FileNotFoundError without a data source and nothing usable cached. → `resolve_without_source_raises`
- Errors raised by the data source propagate. → `resolve_source_error_propagates`

**Regressions**
- Changing only the ground truth or its constants used to go unnoticed. → `resolve_changed_config_warns[ground-truth]`, `resolve_changed_config_warns[gt-constants]`
- A partial .npz from a failing source used to be left and read as cached. → `resolve_failing_source_leaves_nothing`
- A sidecar holding non-dict JSON used to crash with AttributeError. → `resolve_missing_or_corrupt_sidecar_skips_check[not-a-dict]`
- The drift warning used to omit the version and point at data_cache.refresh. → `resolve_changed_config_warns`

## list

**Behaviour**
- One sorted entry per dataset; splits and non-.npz files are not listed. → `list_reports_cached_datasets`
- version is rebuilt from the folder name and works with remove. → `list_version_round_trips_through_remove`
- size_bytes is the total of what remove deletes for that dataset. → `list_size_counts_everything_remove_deletes`

**Edge cases**
- An empty or missing cache gives an empty list. → `list_empty_cache`
- Stray files are never listed (decided). → `list_and_gc_ignore_stray_files`

**Regressions**
- size_bytes used to count only the .npz; path used to be a str. → `list_size_counts_everything_remove_deletes`, `list_reports_cached_datasets`

## gc

**Behaviour**
- Only the highest version per benchmark is kept. → `gc_keeps_highest_version_per_benchmark`
- keep_latest=False deletes every version; benchmark folders stay. → `gc_keep_latest_false_removes_every_version`

**Edge cases**
- Nothing to remove returns an empty list. → `gc_nothing_to_remove_returns_empty`
- Folders that are not versions are deleted. → `gc_deletes_non_version_folders`
- Without any valid version the last by name is kept. → `gc_without_valid_versions_keeps_last_by_name`
- Stray files are never deleted (decided). → `list_and_gc_ignore_stray_files`
- Equal versions (1_0 vs 1_0_0) keep the last by folder name (decided). → `gc_breaks_version_ties_by_folder_name`

**Regressions**
- A non-version folder next to version folders used to raise TypeError. → `gc_deletes_non_version_folders`

## remove

**Behaviour**
- Removes a dataset, a version or a whole benchmark, returning the deleted paths. → `remove_granularity`
- Removing a dataset deletes its .npz, sidecar and splits, and only those. → `remove_dataset_deletes_its_files_and_splits`

**Edge cases**
- A missing target returns an empty list. → `remove_missing_target_returns_empty`

**Raises**
- ValueError for a key without a version. → `remove_key_without_version_raises`

**Regressions**
- A key without a version used to be ignored, deleting the whole benchmark. → `remove_key_without_version_raises`
