# SRToolkit.bundle

Tests: `tests/test_bundle.py`

The bundle store is redirected to `tmp_path` and `input()` is a scripted queue (both external
boundaries). Not tested anywhere, on purpose: the exact wording of messages and prompts; JSON
indentation, zip compression and the `utf-8` spelling (equivalent mutants); the `sys.path` insert
itself, which runs at `import SRToolkit` before any test (its effect is checked).

## pack

**Behaviour**
- Manifest records name, version, author, deps, min version, a sha256 per file. → `pack_manifest_records_metadata_and_checksums`
- Each config is copied to `<stem>.srtk.json` with `_bundle`/`_version`; original kept. → `pack_writes_annotated_config_copy`
- An existing out_path is overwritten. → `pack_overwrites_out_path`
- Valid names and PEP 440 versions are stored; the version normalised. → `pack_stores_name_and_normalised_version`

**Edge cases**
- Defaults give empty author, deps and min version. → `pack_manifest_records_metadata_and_checksums[defaults]`
- An invalid source leaves an existing out_path untouched. → `pack_invalid_source_leaves_out_path_untouched`
- A failing config leaves the archive and the earlier config copies. → `pack_failed_config_keeps_earlier_outputs`

**Raises**
- FileNotFoundError: a missing source or config file. → `pack_missing_file_raises`
- ValueError: bad name, version (incl. epoch, local) or python_deps entry. → `pack_invalid_input_raises`
- ValueError: empty files, non-.py, `__init__.py`, duplicate basename. → `pack_invalid_input_raises`
- ValueError: a config that already has `_bundle` or `_version`. → `pack_invalid_input_raises[config-has-_bundle]`, `pack_invalid_input_raises[config-has-_version]`

**Regressions**
- Name and version were not checked; `1.0-1` and `1.0.1` shared a folder. → `pack_invalid_input_raises`, `pack_stores_name_and_normalised_version[normalised]`
- `__init__.py`, an empty file list and bad python_deps were accepted. → `pack_invalid_input_raises[init-py]`, `pack_invalid_input_raises[empty-files]`, `pack_invalid_input_raises[bad-python-dep]`

## read_manifest

**Behaviour**
- Reads the manifest of a tampered bundle; installs nothing, store untouched. → `read_manifest_skips_install_and_checksums`

**Raises**
- FileNotFoundError: a missing path (also install). → `invalid_bundle_raises[read_manifest-missing]`, `invalid_bundle_raises[install-missing]`
- ValueError: not a zip, no manifest, or a manifest missing keys (also install). → `invalid_bundle_raises`

**Regressions**
- A non-zip raised BadZipFile; install raised FileNotFoundError without a manifest. → `invalid_bundle_raises[read_manifest-not-zip]`, `invalid_bundle_raises[install-not-zip]`, `invalid_bundle_raises[install-no-manifest]`

## install

**Behaviour**
- Classes import as `<import_prefix>.<module>.<Class>`; relative imports work. → `install_makes_classes_importable`
- Only `y`/`yes` (any case) installs and returns True; else returns False. → `install_prompt_answer_decides`
- Missing deps are printed as a pasteable `pip install` line and asked about. → `install_missing_deps_prints_pip_and_asks`, `install_pip_hint_quotes_each_requirement`
- `yes=True` installs without any prompt, even with missing deps. → `install_yes_skips_all_prompts`
- Reinstalling a name and version replaces the old files. → `install_same_version_replaces`
- Checksums and the SRToolkit version are checked before any prompt. → `install_failed_check_raises_before_prompt`

**Edge cases**
- End of input and Ctrl-C cancel. → `install_prompt_answer_decides[end-of-input]`, `install_prompt_answer_decides[ctrl-c]`
- srtk_min_version equal to the installed SRToolkit installs. → `install_accepts_exactly_the_min_srtk_version`
- Messages are ASCII (non-UTF-8 consoles). → `install_prints_only_ascii`
- Files under `src/` the manifest does not list are copied unchecked. → `install_copies_unlisted_src_files`

**Raises**
- ValueError: checksum mismatch. → `install_failed_check_raises_before_prompt[checksum]`
- ValueError: a bundle differing only in `-` vs `_` is installed. → `install_rejects_name_differing_only_in_dash`
- RuntimeError: SRToolkit older than the bundle needs. → `install_failed_check_raises_before_prompt[srtk-version]`

**Regressions**
- A first install in a session was not importable (stale import caches). → `install_makes_classes_importable`
- `yes` was a refusal; there was no `yes=` flag and no return value. → `install_prompt_answer_decides[yes]`, `install_yes_skips_all_prompts`
- A too-old installed dependency counted as present. → `install_missing_deps_prints_pip_and_asks[wrong-version]`
- `my_b` replaced the install folder of `my-b`. → `install_rejects_name_differing_only_in_dash`

**Not tested, on purpose**
- An installed pre-release satisfies a requirement (decided: needs a faked environment).

## uninstall, list_installed

**Behaviour**
- `uninstall(name, version)` removes that version and its folder only. → `uninstall_version_removes_only_it`
- `version=None` removes the latest by PEP 440 (0.10.0 > 0.9.0). → `uninstall_without_version_removes_latest`
- Entries have the documented keys; `path` is the install folder as a str. → `list_installed_entry_fields`
- Entries are sorted by name, then PEP 440 version. → `list_installed_sorted_by_name_then_version`

**Edge cases**
- Empty when nothing is installed. → `read_manifest_skips_install_and_checksums`
- uninstall drops the entry when the folder was deleted by hand. → `uninstall_after_manual_delete_deregisters`

**Raises**
- KeyError: an unknown bundle or version. → `uninstall_unknown_raises`

**Regressions**
- After copying the data folder, uninstall deleted the original's files. → `copied_store_is_independent`
- list_installed returned entries in install order. → `list_installed_sorted_by_name_then_version`

## bind_config

**Behaviour**
- A class is found by name, whatever the author's package layout. → `bind_config_rewrites_by_class_name`
- `SRToolkit.` paths and dotless aliases are left unchanged. → `bind_config_keeps_builtin_and_alias`
- Nested dicts and lists are rewritten; the top-level keys dropped. → `bind_config_rewrites_nested_and_strips_keys`
- A custom estimator in saved settings (`estimation.estimator_class`) is rebound. → `bind_config_rewrites_estimator_setting`
- A nested dict with its own `_bundle` is left for its own from_dict. → `bind_config_skips_nested_bundle_dict`
- Version: explicit, else the config's for that bundle, else the latest. → `bind_config_version_choice`
- `from_dict` binds a config with `_bundle` automatically. → `from_dict_binds_bundled_config`
- `Grammar.from_dict` binds a bundled constraint saved with `_bundle`. → `grammar_from_dict_binds_bundled_constraint`

**Guarantees**
- The input config is not modified. → `bind_config_rewrites_nested_and_strips_keys`
- Binding imports and runs no bundle code. → `bind_config_does_not_run_bundle_code`

**Edge cases**
- A class in several files: the file named like the original module wins. → `bind_config_prefers_matching_module_stem`
- Files that do not parse, `__init__.py` and `src/` subfolders are skipped. → `bind_config_does_not_run_bundle_code`, `bind_config_ignores_init_and_nested_files`

**Raises**
- ValueError: no bundle_name and no `_bundle`. → `bind_config_errors[no-bundle-name]`
- KeyError: unknown bundle or version. → `bind_config_errors[unknown-bundle]`, `bind_config_errors[unknown-version]`
- LookupError (exact type): unknown or ambiguous class. → `bind_config_errors[unknown-class]`, `bind_config_errors[ambiguous-class]`

**Regressions**
- Aliases like `"rmse"` raised ValueError. → `bind_config_keeps_builtin_and_alias[alias]`
- A nested `_bundle` dict was bound against the outer bundle. → `bind_config_skips_nested_bundle_dict`
- An explicit bundle_name took the config's `_version`. → `bind_config_version_choice[other-bundle]`
- An ambiguous class silently picked one file. → `bind_config_errors[ambiguous-class]`

## BundleManifest, BundleManifest.import_prefix, BundleManifest.to_dict, BundleManifest.from_dict, BundleManifest.verify

**Behaviour**
- import_prefix is `srtk_bundles.<name>_<version>`, `-` and `.` as `_`. → `import_prefix_replaces_dash_and_dot`
- from_dict inverts to_dict through JSON. → `manifest_json_round_trip`
- verify raises ValueError naming a missing or changed file. → `verify_rejects_missing_or_changed_file`

**Raises**
- ValueError: from_dict of a dict missing a key, naming it. → `manifest_from_dict_missing_key_raises`

**Regressions**
- Missing keys were filled with defaults or raised KeyError. → `manifest_from_dict_missing_key_raises`

## SRToolkit.bundle (package)

**Behaviour**
- `__all__` is the public API; read_manifest returns the exported class. → `public_api`
- `import SRToolkit` puts the store's parent (`$SRTOOLKIT_DATA_DIR`) on sys.path. → `import_srtoolkit_puts_store_on_sys_path`
- Other files in that folder shadow no module (it came first on sys.path). → `files_in_data_folder_shadow_no_module`

**Regressions**
- `enable_bundle_imports` was public but redundant; BundleManifest not exported. → `public_api`

## _auto_bind, _import_class, _class_refs (internal)

**Behaviour**
- _auto_bind binds a `_bundle` config, else returns the same object. → `auto_bind_copies_only_bundled_configs`
- _import_class returns the named class. → `import_class_returns_class`
- _class_refs yields every `*_class` with its enclosing (bundle, version) pairs. → `class_refs_yields_paths_with_enclosing_bundles`

**Raises**
- ImportError: unimportable path; the message hints at bind_config. → `import_class_errors`
- TypeError: not a subclass of base, not a class, or base itself. → `import_class_errors`
- TypeError: Approach.from_dict rejects a class of the wrong kind. (covered) `test_approach.py::TestFromDict::test_errors`

## bundle_class_index, _repack (internal)

**Behaviour**
- Top-level classes of top-level `src/*.py` map to their stems. → `bundle_class_index_maps_names_to_stems`
- _repack rebuilds the installed bundle's manifest; overwrites, makes parents. → `repack_reproduces_installed_bundle`

**Raises**
- FileNotFoundError / BadZipFile: bundle_class_index of a bad path. → `bundle_class_index_bad_path_raises`
- KeyError: _repack of a bundle that is not installed. → `repack_unknown_bundle_raises`
- ValueError: _repack of an install folder without .py files. → `repack_without_sources_raises`

**Regressions**
- bundle_class_index indexed `src/` subfolders that binding ignores. → `bundle_class_index_maps_names_to_stems`
