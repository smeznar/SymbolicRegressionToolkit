# SRToolkit.evaluation.parameter_estimator

Tests: `tests/evaluation/test_parameter_estimator.py`

Not tested anywhere, on purpose: the exact wording of error messages, and the exact seeded starting
points (how the seed is hashed). Tests match the argument or estimator a message names and compare
seeded fits with each other, never with fixed draws. ScipyMinimize being bit-identical to the 2.0
fit is not pinned (a golden snapshot would be a change detector).

## ParameterEstimator, ParameterEstimator.prepare

**Behaviour**
- Attributes hold the arguments as passed, the data as read-only views. → `attributes_hold_passed_arguments`
- None gives the active library, Settings() and uniform_default((-5, 5)). → `none_arguments_use_defaults`
- prepare runs once; a subclass may set deterministic per instance. → `prepare_runs_once_and_may_set_deterministic`

**Raises**
- TypeError: settings not a Settings, default_constant not a Constant, a float or bool seed. → `invalid_argument_raises`
- ValueError: y not 1-D or not one value per row of X, at construction. → `invalid_argument_raises[y-2-D]`, `invalid_argument_raises[y-wrong-length]`
- ValueError: a default_constant without prior or bounds, or with label, value, fixed. → `incomplete_default_constant_raises`
- TypeError: a class implementing neither fit_one nor fit, naming the class. → `without_fit_or_fit_one_raises`

**Regressions**
- A float seed was truncated by int(): seed=3.7 acted as seed=3. → `invalid_argument_raises[seed-float]`
- A badly shaped y raised only at the first fit, not at construction. → `invalid_argument_raises[y-2-D]`, `invalid_argument_raises[y-wrong-length]`

**Not tested, on purpose**
- X itself is not validated; a bad X fails in the compiler at the first fit. (decided)
- Wording of the TypeError beyond the argument name. (wording)

## ParameterEstimator.estimate_parameters

**Behaviour**
- Fits by minimising RMSE, on every backend. → `recovers_coefficient`
- Parameters come in parameter_labels order. → `parameters_follow_parameter_labels`
- A label used twice is one parameter. → `repeated_label_is_one_parameter`
- Without free parameters the expression is just evaluated, minimize not called. → `no_free_parameters_evaluated_directly`
- The fit stays in a spec's bounds; an infinite end is unbounded. → `spec_bounds_limit_fit`
- Constants without a spec use default_constant's bounds. → `default_constant_bounds_apply`
- A draw outside the bounds is clipped to the nearest bound. → `draw_outside_bounds_clipped`
- Constant limits are not applied. → `limits_not_applied`
- A token that is a literal in the estimator's library is not a parameter. → `parameters_follow_estimator_library`
- A start is the prior's ppf of a uniform draw, or a direct draw without ppf. → `prior_draw_uses_ppf_when_available`
- Constants without a spec start from default_constant's prior. → `prior_draw_uses_ppf_when_available[default-no-ppf]`

**Guarantees**
- X, y, the token list and the specs are not changed by a fit. → `inputs_not_mutated`
- A fit emits no RuntimeWarning, also with an infinite RMSE or overflowing residuals. → `fit_emits_no_runtime_warning`
- The same seed gives the same fit, also for a prior without ppf. → `same_seed_same_fit`
- A fit does not depend on earlier fits. → `fit_independent_of_earlier_fits`
- The start changes with the seed, the tokens and the specs. → `start_changes_with`
- Spec order and list-vs-Expression do not change the start. → `start_unchanged_by`
- seed=None draws fresh starts. → `no_seed_gives_fresh_starts`
- Starts are equal across processes with different hash seeds. → `starts_reproducible_across_processes`
- An estimator's own draws never change the starts; each start has its own rng. → `estimator_draws_do_not_change_starts`
- num_starts=k: the first start is the single-start fit's. → `first_start_is_single_start_fit`
- Further starts ignore spec values and draw from the prior; fixed stay fixed. → `further_starts_draw_from_prior`
- Further starts recover a fit whose first start is undefined. → `further_starts_recover_undefined_first_start`

**Edge cases**
- A fixed value outside the bounds is accepted. → `no_free_parameters_evaluated_directly[all-fixed-outside-bounds]`

**Raises**
- TypeError: expr not a token list or Expression. → `invalid_expr_raises[str-expr-estimate_parameters]`, `invalid_expr_raises[int-expr-estimate_parameters]`
- ExpressionParseError: a malformed expression. → `invalid_expr_raises[malformed-estimate_parameters]`
- ValueError: a spec value outside its bounds, or a spec for an unknown label. → `invalid_expr_raises[value-out-of-bounds-estimate_parameters]`, `invalid_expr_raises[unknown-label-estimate_parameters]`

**Regressions**
- COBYLA could return constants outside their bounds (a point it tried). → `spec_bounds_limit_fit[upper-1-cobyla]`
- SciPy's finite differences at an infinite RMSE leaked a numpy RuntimeWarning. → `fit_emits_no_runtime_warning[minimize-infinite-rmse]`

**Not tested, on purpose**
- Whether an undefined rmse is nan or inf. (decided: non-finite is the contract)
- The exact seeded draws and how the seed is hashed. (decided: change detectors)
- A first start at the spec's value. (covered) `further_starts_draw_from_prior`
- Fixed specs keep their value while free ones are fitted. (covered) `further_starts_draw_from_prior`, `full_predict_and_residuals`, `recovers_coefficient`
- An Expression is read in the estimator's library. (covered) `parameters_follow_estimator_library[expression]`
- Dtype-only variants of the bounds and fixed values, the performance-only X precompute and fused RMSE path, the compiled-backend choice. (decided: equivalent mutants, same values)
- The "got <type>" part of messages and the hint text of the constructor errors. (wording)
- `np.empty` content when no parameter is free (never read), `asarray` dtype of the parameters of a non-numeric array (misuse), the second draw of a ppf-less prior. (decided: equivalent or not worth a test)

## ParameterEstimator.estimate_parameters_with_info

**Behaviour**
- objective and parameters equal estimate_parameters'. → `matches_estimate_parameters`
- info is empty when the optimizer did not run. → `info_empty_without_free_parameters`
- The best start's info; evaluations and iterations sum over starts; best_start added. → `info_combines_starts`

**Raises**
- Same errors as estimate_parameters, through this entry point. → `invalid_expr_raises[str-expr-estimate_parameters_with_info]`, `invalid_expr_raises[malformed-estimate_parameters_with_info]`

## ParameterEstimator.fit, ParameterEstimator.fit_one, StartResult

**Behaviour**
- The start with the lowest finite in-bounds loss wins, earliest on ties, else start 0. → `chosen_start_is_lowest_valid_loss`
- A start is chosen by loss and scored by objective, which is reported. → `best_start_is_chosen_by_loss_and_scored_by_objective`
- Default fit calls fit_one once per row of x0s, in order, with its rng. → `default_fit_calls_fit_one_per_start`
- The data is read-only to an estimator, via self and via the problem. → `data_is_read_only`
- A metric may be a callable, which is minimised and reported. → `callable_metric_is_minimised_and_reported`

**Raises**
- ValueError: wrong result count, parameter shape or loss, naming the estimator. → `broken_contract_raises`
- ValueError / TypeError: a non-callable metric, or a name not in FIT_METRICS (r2, nrmse). → `invalid_metric_raises`

**Regressions**
- A start with loss -inf fails (bug A, fixed): the selection requires a finite loss. → `chosen_start_is_lowest_valid_loss[minus-inf-fails]`

**Not tested, on purpose**
- The defensive NotImplementedError of fit_one. (decided: reached only by a subclass that overrides fit and still calls the base fit_one; the constructor rejects a class with neither, so not tested)
- A `StartResult` with a missing loss. (covered) `broken_contract_raises[loss-None]`

## FitProblem, FitProblem.n_free, FitProblem.bounds

**Behaviour**
- n_free, free, lower, upper (inf where unbounded), bounds(), metric and backend. → `free_parameters_and_bounds`

## FitProblem.full, FitProblem.predict, FitProblem.residuals

**Behaviour**
- full puts fixed values back; predict uses it; residuals = predict - y. → `full_predict_and_residuals`

## FitProblem.in_bounds

**Behaviour**
- Every free value within its bounds, ends included; nan is outside. → `in_bounds`

## FitProblem.objective

**Behaviour**
- The named metric on (X, y). → `objective_is_named_metric`

**Not tested, on purpose**
- Non-finite where the expression is undefined. (covered) `undefined_everywhere_returns_first_start`, `not_finite_at_x0_fails_without_optimizer`

## BestPoint, BestPoint.offer

**Behaviour**
- Keeps the point iff its value is finite, strictly lower and in bounds; none gives (None, inf). → `offer_keeps_best_finite_in_bounds`
- The kept point is a copy. → `offer_stores_a_copy`

## ScipyMinimize, ScipyMinimize.prepare, ScipyMinimize.fit_one

**Behaviour**
- The best finite in-bounds point evaluated is kept, not the optimizer's final one. → `rmse_kept_when_optimizer_ends_undefined`
- info keys: converged, message only if not converged, best_start only if k > 1. → `info_keys`
- evaluations and iterations sum SciPy's nfev and nit; the best start's flag and message. → `info_matches_optimizer_runs`
- The minimize section (method, tol, max_iter, gtol) reaches SciPy. → `minimize_settings_reach_optimizer`
- Every allowed method fits without an optimizer or bounds warning. → `every_method_fits`

**Edge cases**
- iterations is 0 for COBYLA, which reports no nit. → `cobyla_reports_zero_iterations`
- Undefined on X everywhere: non-finite objective and the first start's final point. → `undefined_everywhere_returns_first_start`

**Not tested, on purpose**
- evaluations is SciPy's nfev, which can differ from objective calls. (decided: nfev)

## ScipyLeastSquares, ScipyLeastSquares.prepare, ScipyLeastSquares.fit_one

**Behaviour**
- Fits within bounds; unbounded gives the exact coefficient. → `fits_within_bounds`
- The least_squares section reaches SciPy as given. → `least_squares_settings_reach_optimizer`
- Squares are minimised whatever the metric; the metric is reported. → `minimises_squares_whatever_the_metric`
- With the linear loss the best point evaluated is returned, not the final one. → `linear_loss_returns_best_evaluated_point`
- info: converged = status > 0, evaluations incl. finite differences, iterations = njev, message. → `info_reports_optimizer_run`

**Edge cases**
- Not finite at x0: the start fails at x0 and the optimizer does not run. → `not_finite_at_x0_fails_without_optimizer`
- A robust loss with an undefined or out-of-bounds final point fails the start. → `robust_loss_bad_final_point_fails_start`

**Regressions**
- A start on a bound is moved inside by 1e-3 of the width, or of max(1, |bound|) when the other side is unbounded; a start inside is unchanged (bug B, fixed). → `start_on_bound_moved_inside`
- SciPy's ValueError on residuals that become non-finite mid-fit ends the start without raising: linear loss keeps the best point (loss inf here), a robust loss fails (nan); info says not converged, with a message (bug C, fixed). → `optimizer_error_fails_start[linear]`, `optimizer_error_fails_start[robust]`

**Not tested, on purpose**
- A robust loss moving the fit towards an inlier (SciPy's own behaviour). (covered) `least_squares_settings_reach_optimizer`, `robust_loss_bad_final_point_fails_start`
- The `njev or 1` fallback and the rare overflow of the RMSE of a finite residual vector. (decided: equivalent / not worth a test)

## estimator_class

**Behaviour**
- An alias or a module.ClassName path gives the class; its name is the alias. → `spec_resolves_to_class`

**Raises**
- ValueError: unknown or wrong-case alias, empty string. → `invalid_spec_raises[unknown-alias]`, `invalid_spec_raises[empty]`, `invalid_spec_raises[alias-case]`
- TypeError: a non-string spec, or a class that is not a ParameterEstimator. → `invalid_spec_raises[not-str]`, `invalid_spec_raises[not-estimator]`
- ImportError: a missing module, or a module without the attribute. → `invalid_spec_raises[missing-module]`, `invalid_spec_raises[missing-attribute]`

**Regressions**
- Aliases are matched exactly: "Minimize" raises ValueError (decision 2, fixed). → `invalid_spec_raises[alias-case]`
