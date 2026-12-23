# SRToolkit.utils.settings

Tests: `tests/utils/test_settings.py`

Not tested anywhere, on purpose: the wording of error messages beyond the field or section name
(decided); `Settings().get(SettingsSection)` (decided: misuse); `format_version=True` / `1.0` loading
(decided: hand-edited files only); NaN or inf inside `bed_gt` (decided: accepted, BED handles it); the
stored type of float fields (decided: only equality by value is pinned). What the evaluator, the
parameter estimator and BED ranking do with these settings is tested in those modules. Error-message
wording beyond the `<section>.<field>` name (the `[Settings]` prefix and the exact field spelling in
the `estimation.num_starts`, `least_squares.method`, `least_squares.max_nfev` and `least_squares.loss`
messages) is not pinned: six mutants that change only that text survive (decided: equivalent).

## SettingsSection, SettingsSection.changed, SettingsSection.to_dict, SettingsSection.from_dict, SettingsSection.__eq__

**Behaviour**
- `changed()` holds only fields whose saved form differs from the default. → `changed_lists_fields_differing_from_defaults`
- A codec field is saved through its value's `to_dict()`. → `to_dict_saves_codec_field_through_its_to_dict`
- `from_dict(to_dict())` rebuilds an equal section, custom ones too. → `from_dict_round_trips_each_section`
- Equal iff same class and same `to_dict()`, arrays compared by value. → `section_equality`

**Guarantees**
- Sections are immutable and unhashable. → `settings_and_sections_are_immutable`, `settings_and_sections_are_unhashable`

**Raises**
- TypeError: unknown field or wrong type. → `section_from_dict_rejects_invalid[unknown_field]`, `section_from_dict_rejects_invalid[wrong_type]`
- ValueError: value out of range. → `section_from_dict_rejects_invalid[out_of_range]`

## EvaluatorSettings, EstimationSettings, LevenbergMarquardtSettings, MinimizeSettings, LeastSquaresSettings, RMSESettings

**Behaviour**
- Each field has its documented default. → `sections_have_documented_defaults`, `default_simplify_rules_are_default_rules`
- Each section's `name` is its key in `Settings`. → `builtin_section_names`
- `method` in any letter case is stored in SciPy's spelling. → `method_is_stored_in_scipy_spelling`
- `estimator_class` keeps an alias (`levenberg_marquardt`, `thorough`, `minimize`, `least_squares`) or an import path, not imported yet. → `estimator_accepts_aliases_and_import_paths`

**Edge cases**
- `max_constants=0` and `max_expr_length=0` are accepted; negative means no limit. → `sections_accept_domain_boundaries`
- Smallest allowed values and every literal choice are accepted (`least_squares`: `dogbox`, each robust loss). → `sections_accept_domain_boundaries`
- A numpy int is stored as a Python int. → `numpy_ints_are_stored_as_int`
- `f_scale=2` (an int) is accepted. → `sections_accept_domain_boundaries`
- `tol=1` equals `tol=1.0`; an `np.float32` tol survives JSON. → `float_fields_compare_by_value`

**Raises**
- `levenberg_marquardt`: invalid fields raise, as below. → `levenberg_marquardt_rejects_invalid`
- TypeError: wrong type, bools in int and float fields included. → `evaluator_rejects_invalid`, `minimize_rejects_invalid`, `least_squares_rejects_invalid`, `rejects_invalid_num_starts`, `rejects_invalid_estimator`
- ValueError: out of range, `max_consecutive_skips=0`, unknown or unsupported method (`lm` for least squares), unknown loss, empty estimator. → `evaluator_rejects_invalid`, `minimize_rejects_invalid`, `least_squares_rejects_invalid`, `rejects_invalid_num_starts`, `rejects_invalid_estimator`
- ValueError: an estimator that is no alias and has no dot (`lsq`). → `rejects_unknown_estimator_name`
- ValueError: a case variant of an alias (`Minimize`), by decision. → `estimator_alias_is_case_sensitive`

**Regressions**
- A non-str `backend` or `fold_constants` raised ValueError, not TypeError. → `rejects_non_str_choice`

## BEDSettings

**Behaviour**
- Defaults and name as documented. → `sections_have_documented_defaults[BEDSettings-num_points_sampled-64]`, `builtin_section_names[bed]`
- A 2-D `bed_gt` with `num_consts_sampled` columns is kept (array_like). → `bed_gt_with_matching_columns_is_kept`

**Edge cases**
- `bed_gt` is stored as a read-only copy. → `bed_gt_is_a_read_only_copy`

**Raises**
- TypeError: non-int counts. → `bed_rejects_invalid[points_float]`, `bed_rejects_invalid[points_bool]`, `bed_rejects_invalid[consts_str]`
- ValueError: `num_points_sampled=0`, non-positive `num_consts_sampled`, wrong `bed_gt` shape. → `bed_rejects_invalid[points_0]`, `bed_rejects_invalid[consts_0]`, `bed_rejects_invalid[gt_wrong_columns]`

**Regressions**
- Only `-1` meant "every row of X"; now any negative value does. → `any_negative_num_points_sampled_is_accepted`
- A non-numeric `bed_gt` was accepted; it now raises TypeError. → `rejects_non_numeric_bed_gt`

## HoldoutSettings

**Behaviour**
- Defaults `enabled=True`, `metric=None`, `scope=("top", "pareto")`; name "holdout".
  → `sections_have_documented_defaults`, `builtin_section_names[holdout]`
- Every listed metric, scope and enabled value is kept. → `accepts_every_listed_value`
- A list of scopes is kept in order. → `scope_accepts_a_list`

**Raises**
- TypeError: non-bool `enabled`, non-str `metric` / `scope`. → `invalid_values_raise[enabled-int]`, `invalid_values_raise[scope-none]`
- ValueError: unknown metric or scope, also inside a list; a ranking name (`"bed"`) is rejected (decided).
  → `invalid_values_raise[scope-every-in-list]`, `invalid_values_raise[metric-unknown]`, `invalid_values_raise[metric-bed]`

## RefitSettings

**Behaviour**
- Defaults `enabled=True`, `scope=("top", "pareto")`, `steps=None`; name "refit". → `sections_have_documented_defaults`, `builtin_section_names[refit]`
- A list of scopes is kept in order. → `scope_accepts_a_list`
- Steps keep their order; `expressions` defaults to `None`. → `steps_keep_order_and_entries`
- `steps=None`: all with 20 starts of `thorough`, then the 10 best with all. → `default_steps_are_all_with_20_starts_then_10_best`
- A list with the default's scopes is the default. → `changed_lists_fields_differing_from_defaults[refit_default_scope_as_list]`
- Equal iff the steps' saved forms are, custom sections included. → `section_equality`

**Edge cases**
- Every scope and `enabled=False` are kept. → `sections_accept_domain_boundaries`
- A numpy int in `expressions` survives JSON. → `from_dict_round_trips_through_json[refit_numpy_expressions]`

**Raises**
- TypeError: wrong type of a field or step entry, unknown step key. → `refit_rejects_invalid`
- ValueError: unknown or empty scope, no steps, no `settings`, `expressions` below 1. → `refit_rejects_invalid`

**Not tested, on purpose**
- The step dicts stay mutable. (decided: not pinned)
- What the refit does in a run. (covered) by `test_refit_finds_constants_the_search_missed` and the tests after it in tests/test_dataset.py

## Settings, Settings.evaluator, Settings.estimation, Settings.levenberg_marquardt, Settings.minimize, Settings.least_squares, Settings.rmse, Settings.bed, Settings.holdout, Settings.refit, Settings.__eq__, Settings.__repr__, Settings.__reduce__, Settings.__setattr__

**Behaviour**
- `levenberg_marquardt` is stored, with its smallest values, and saved. → `levenberg_marquardt_section_is_stored_and_saved`
- A section is the given instance, a dict over defaults, or the defaults; `least_squares` included. → `section_properties_return_given_or_default`
- `holdout=` as a dict over the defaults. → `section_properties_return_given_or_default[holdout_dict]`
- `refit=` as a dict over the defaults. → `section_properties_return_given_or_default[refit_dict]`
- `repr` shows only the changed fields of changed sections. → `repr_shows_only_changed_sections`
- Equal iff their `to_dict` forms are equal. → `settings_equality`

**Guarantees**
- Immutable and unhashable. → `settings_and_sections_are_immutable[settings_section]`, `settings_and_sections_are_unhashable[settings]`
- Copies and pickles are equal to the original. → `copy_and_pickle_preserve_settings`

**Raises**
- ValueError: key is not the class's name, wrong class or subclass, dict for a custom section. → `constructor_rejects_invalid`
- TypeError: not a section, unknown field, wrong type, unsaveable value. → `constructor_rejects_invalid`
- TypeError: a section given by position. → `sections_are_keyword_only`

## Settings.get

**Behaviour**
- Returns the stored section, or `cls()` when absent. → `get_returns_stored_section_or_defaults`

**Raises**
- TypeError: the section under `cls.name` is of another class. → `get_rejects_section_of_another_class`

## Settings.replace

**Behaviour**
- An instance replaces or adds a section, a dict updates it, others are kept. → `replace_updates_or_replaces_sections`

**Guarantees**
- The settings it is called on are unchanged. → `replace_leaves_self_unchanged`

**Raises**
- TypeError and ValueError as the constructor; a dict for an absent custom section. → `replace_rejects_invalid`

## Settings.to_dict, Settings.from_dict

**Behaviour**
- `to_dict` holds the format version and only changed fields. → `to_dict_saves_only_changed_fields`
- `from_dict` rebuilds equal settings from JSON, input unchanged. → `from_dict_round_trips_through_json`
- The steps of `refit` are rebuilt, custom sections included. → `from_dict_round_trips_through_json[refit_two_steps]`
- A `_bundle` key resolves custom sections to the bundle. → `from_dict_binds_bundle_section_classes`

**Edge cases**
- Saved settings without a `sections` key load as defaults (decided). → `from_dict_without_sections_gives_defaults`

**Raises**
- ValueError: unsupported version, unknown section without `section_class`. → `settings_from_dict_rejects_invalid[bad_version]`, `settings_from_dict_rejects_invalid[unknown_section]`
- ImportError: `section_class` cannot be imported. → `settings_from_dict_rejects_invalid[class_not_importable]`
- TypeError: malformed sections or a class that is not a section. → `settings_from_dict_rejects_invalid[sections_not_dict]`, `settings_from_dict_rejects_invalid[class_is_base]`

**Regressions**
- A non-dict section's error did not name the section. → `settings_from_dict_rejects_invalid[section_not_dict]`
