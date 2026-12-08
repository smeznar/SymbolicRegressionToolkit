# SRToolkit.evaluation.parameter_estimator

Tests: `tests/evaluation/test_parameter_estimator.py`

Not tested anywhere, on purpose: the exact wording of error messages, and the exact seeded starting
points (how the seed is hashed). Tests match the argument a message names and compare seeded fits
with each other, never with fixed draws.

## ParameterEstimator

**Behaviour**
- Attributes hold the arguments as passed. → `attributes_hold_passed_arguments`
- None gives the active library, Settings() and uniform_default((-5, 5)). → `none_arguments_use_defaults`

**Raises**
- TypeError: settings not a Settings, default_constant not a Constant. → `wrong_type_raises`
- TypeError: a seed that is a float or a bool, naming seed. → `non_int_seed_raises`
- ValueError: y not 1-D or not one value per row of X, at construction. → `invalid_y_raises`
- ValueError: a default_constant without prior or bounds, or with label, value, fixed. → `incomplete_default_constant_raises`

**Regressions**
- A float seed was truncated by int(): seed=3.7 acted as seed=3. → `non_int_seed_raises`
- A badly shaped y raised only at the first fit, not at construction. → `invalid_y_raises`

**Not tested, on purpose**
- Changing pe.X or pe.y after construction. (decided: attributes are "as passed")
- X itself is not validated; a bad X fails in the compiler at the first fit. (decided)

## ParameterEstimator.estimate_parameters

**Behaviour**
- Fits by minimising RMSE, on every backend. → `recovers_coefficient`
- Parameters come in parameter_labels order. → `parameters_follow_parameter_labels`
- A label used twice is one parameter. → `repeated_label_is_one_parameter`
- Without free parameters the expression is just evaluated, minimize not called. → `no_free_parameters_evaluated_directly`
- Fixed specs keep their value, free ones are fitted. → `fixed_kept_free_fitted`
- The fit stays in a spec's bounds; an infinite end is unbounded. → `spec_bounds_limit_fit`
- Constants without a spec use default_constant's bounds. → `default_constant_bounds_apply`
- The first start is a spec's value. → `first_start_at_spec_value`
- A start is the prior's ppf of a uniform draw, or a direct draw without ppf. → `prior_draw_uses_ppf_when_available`
- Constants without a spec start from default_constant's prior. → `prior_draw_uses_ppf_when_available[default-no-ppf]`
- A draw outside the bounds is clipped to the nearest bound. → `draw_outside_bounds_clipped`
- rmse is the lowest finite RMSE at any evaluated point, with its parameters. → `rmse_is_lowest_finite_evaluation`
- rmse is kept when the optimizer's own run ends undefined. → `rmse_kept_when_optimizer_ends_undefined`
- Undefined on X: non-finite rmse and the first start's final point. → `undefined_everywhere_returns_first_start`
- Constant limits are not applied. → `limits_not_applied`
- An Expression is evaluated in the estimator's symbol library. → `expression_read_in_estimator_library`, `parameters_follow_estimator_library`

**Guarantees**
- X, y, the token list and the specs are not changed by a fit. → `inputs_not_mutated`
- A fit emits no numpy RuntimeWarning, also with an infinite RMSE. → `fit_emits_no_runtime_warning`
- The same seed gives the same fit, also for a prior without ppf. → `same_seed_same_fit`
- A fit does not depend on earlier fits. → `fit_independent_of_earlier_fits`
- The start changes with the seed, the tokens and the specs. → `start_changes_with`
- Spec order and list-vs-Expression do not change the start. → `start_unchanged_by`
- seed=None draws fresh starts. → `no_seed_gives_fresh_starts`
- Starts are equal across processes with different hash seeds. → `starts_reproducible_across_processes`
- num_starts=k: the first start is the single-start fit's. → `first_start_is_single_start_fit`
- Further starts ignore spec values and draw from the prior; fixed stay fixed. → `further_starts_draw_from_prior`
- Further starts recover a fit whose first start is undefined. → `further_starts_recover_undefined_first_start`

**Edge cases**
- A fixed value outside the bounds is accepted. → `no_free_parameters_evaluated_directly[all-fixed-outside-bounds]`

**Raises**
- TypeError: expr not a token list or Expression. → `invalid_expr_raises`
- ExpressionParseError: a malformed expression. → `invalid_expr_raises[malformed]`
- ValueError: a spec value outside its bounds, or a spec for an unknown label. → `invalid_expr_raises`

**Regressions**
- COBYLA could return constants outside their bounds (a point it tried). → `spec_bounds_limit_fit[upper-1-cobyla]`
- SciPy's finite differences at an infinite RMSE leaked a numpy RuntimeWarning. → `fit_emits_no_runtime_warning`

**Not tested, on purpose**
- Which of tied starts is the best one. (decided: not part of the contract)
- Whether an undefined rmse is nan or inf. (decided: non-finite is the contract)
- The exact seeded draws and how the seed is hashed. (decided: change detectors)

## ParameterEstimator.estimate_parameters_with_info

**Behaviour**
- rmse and parameters equal estimate_parameters'. → `matches_estimate_parameters`
- Keys: converged; message only if not converged; best_start only if k > 1. → `info_keys`
- evaluations and iterations sum over starts; the best start's flag and message. → `info_matches_optimizer_runs`
- info is empty when the optimizer did not run. → `info_empty_without_free_parameters`
- best_start is 0 when no evaluation was finite. → `never_finite_best_start_is_first`
- iterations is 0 for COBYLA, which reports no nit. → `cobyla_reports_zero_iterations`

**Guarantees**
- Method, tol, max_iter (maxfun for TNC) and gtol reach SciPy. → `minimize_settings_reach_optimizer`
- Every allowed method fits without an optimizer or bounds warning. → `every_method_fits`

**Not tested, on purpose**
- evaluations is SciPy's nfev, which can differ from objective calls. (decided: nfev)
