# SRToolkit.share

Tests: `tests/test_share.py`

Not tested anywhere, on purpose: the exact wording of messages and warnings, the README text,
manifest keys other than `format_version` and `kind` (module doc: not a stable contract), and the
`stacklevel` of warnings (cannot be checked under mutmut, whose trampoline adds a stack frame).
Tests match the key token a user needs (class, split label, file name, argument).

## save

**Behaviour**
- A dataset, benchmark or grid loads on an empty cache with every split equal. → `round_trip_ships_every_split`, `benchmark_round_trip_ships_test_and_aux`, `grid_round_trip`
- Archive has manifest (format_version, kind), config (= to_dict), README, data members. → `archive_layout`
- data="auto" ships a split only if no source can regenerate it, incl. nested fallbacks. → `auto_ships_only_unreproducible_splits`
- data="auto" decides each split (train, test, aux) on its own. → `auto_decides_each_split_on_its_own`
- A referenced split is regenerated from its source on load. → `referenced_split_regenerated_on_load`
- A config-held dataset missing from the cache is materialised, each split from its own source. → `config_dataset_round_trips_each_split_from_its_own_source`
- data="none" ships nothing; warns only about splits with no source or cached data. → `none_ships_nothing_and_warns_only_about_unreachable_splits`
- results=True ships finished runs, which the recipient's grid then skips. → `grid_round_trip`
- A UrlSource pointing at an archive's URL gets the shipped data. → `url_source_reads_data_from_archive_url`
- A supplied bundle is shipped and annotates the dict of the class it defines. → `supplied_bundle_shipped_and_annotates_config`
- An installed bundle the object uses is re-packed unless one is supplied. → `installed_bundle_repacked_unless_supplied`
- An uncovered class does not stop covered ones being shipped. → `uncovered_class_does_not_stop_covered_ones`
- A loaded object saves again with its installed bundle. → `loaded_object_saves_again_with_its_installed_bundle`
- Returns path as a Path; creates parent directories; a non-.zip suffix warns. → `save_path`
- save replaces an existing file at path. → `save_replaces_existing_file`

**Guarantees**
- The object is not changed. → `save_does_not_mutate_obj`
- The archive has a new file's mode, not a temp file's. → `archive_gets_the_mode_of_a_new_file`
- A failed save leaves path unchanged; a failed final move leaves no temp file. → `failed_save_writes_nothing`, `failed_write_leaves_no_partial_file`

**Edge cases**
- A split with an empty or unreachable source is shipped under "auto"; custom sources always are. → `auto_ships_only_unreproducible_splits`
- A config `_bundle` without `_version` uses the newest installed. → `config_bundle_without_version_uses_latest_installed`
- A stale `_bundle` note on an uncovered class is dropped. → `stale_annotation_of_an_uncovered_class_is_dropped`
- A class nested in a custom config (another bundle's or a built-in) is no conflict. → `nested_class_is_no_conflict`
- Classes of two bundles in one dict: warns, strict raises. → `two_bundles_classes_in_one_config_conflict`
- A supplied bundle no class uses warns and is not shipped. → `unused_supplied_bundle_warns_and_is_not_shipped`
- The same split under two keys is shipped once. → `same_split_under_two_keys_ships_once`

**Raises**
- TypeError: object not shareable. → `save_rejects[not_shareable]`
- ValueError: bad data, results for a non-grid, no benchmark name, bad or missing bundle file, two bundles for one class, the same bundle twice, strict with an uncovered class. → `save_rejects`
- ValueError: one dataset key saved with different data (train or test split). → `same_dataset_key_with_different_data_raises`
- ValueError: the cache holds other data under a dataset's name. → `save_rejects[cache_holds_other_data]`
- FileNotFoundError: a split with no source missing from the cache. → `save_rejects[null_split_missing_from_cache]`
- The source's own error when data must be generated and fails. → `save_rejects[source_fails]`

**Regressions**
- A dotless `*_class` alias ("rmse") was warned as an uncovered custom class. → `alias_is_not_a_custom_class`
- A loaded benchmark's to_dict() gained `num_variables` on instance entries. → `benchmark_round_trip_ships_test_and_aux`

**Not tested, on purpose**
- Message wording, README content, manifest extras, warning stacklevel. (wording)
- Which note wins when several `_bundle` notes name one class. (decided: unspecified, rare)
- Equal configs with different arrays. (decided: unreachable; the check compares configs only)

## load

**Behaviour**
- Reads an http URL and leaves no download behind. → `load_from_url`
- Reads an https URL with the module timeout. → `load_from_https_url`
- results_dir defaults to the archive stem, beside it or in cwd. → `results_dir_default`
- A bundle not installed warns and none of its code runs. → `missing_bundle_warns_and_runs_nothing`
- install_bundles=True installs and binds class paths to the installed bundle. → `install_bundles_installs_and_binds`
- An already installed bundle is not reinstalled. → `installed_bundle_is_skipped`
- A dataset whose custom class is unavailable raises on load. → `dataset_with_unavailable_custom_class_raises_on_load`
- An uncovered class warns on save and on load, with no bundle. → `uncovered_class_warns_on_save_and_load`
- A shipped result does not overwrite an existing file. → `shipped_results_do_not_overwrite_existing`
- Data is round-tripped through the cache. → `round_trip_ships_every_split`, `benchmark_round_trip_ships_test_and_aux`

**Edge cases**
- Loaded benchmarks and grids build datasets only on use. → `benchmark_and_grid_stay_lazy`
- A cached file with equal arrays (NaN included) gives no warning. → `identical_cache_file_gives_no_warning`
- A differing cache file is replaced and its source recorded, so no stale-cache warning. → `differing_cache_file_replaced_without_stale_cache_warning`
- A member escaping its destination raises before any copy. → `unsafe_member_rejected_before_copying`

**Raises**
- FileNotFoundError: missing path. → `load_rejects[missing_path]`
- URLError: URL not found. → `load_rejects[url_not_found]`
- TimeoutError: a server that never answers. → `load_times_out_on_a_silent_server`
- ValueError: .srtk bundle, not a zip, no manifest, old layout, newer format_version, unknown kind, results_dir for a dataset or benchmark or a grid archive without suffix. → `load_rejects`
- ValueError: member escaping its destination. → `unsafe_member_rejected_before_copying`
- ValueError: hand-made archive missing a part save writes. → `load_rejects_incomplete_archive`

**Regressions**
- A missing format_version said a newer SRToolkit was needed. → `load_rejects[no_format_version]`
- An archive missing a part save writes raised KeyError. → `load_rejects_incomplete_archive`

**Not tested, on purpose**
- Message wording, warning stacklevel. (wording)
- How a `.../x.srtk?query` URL is classified. (decided: unspecified, rare)
