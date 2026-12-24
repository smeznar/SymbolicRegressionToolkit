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
- Changing a built-in section that the estimator does not read warns, naming it. → `ignored_section_warns`
- `num_starts=None` runs `default_num_starts` starts: 2, 400 for `"thorough"`, or a subclass's own. → `default_num_starts_used_when_none`
- Settings that are read, or left at their defaults, do not warn. → `no_warning_for`

**Edge cases**
- Custom estimators, subclasses of built-in ones included, never warn (decided). → `no_warning_for[custom]`, `no_warning_for[builtin-subclass]`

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
- num_starts=k: the first starts are those of a fit with fewer starts, also for a prior without ppf. → `first_start_is_single_start_fit`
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
- The best start's info; evaluations and iterations sum over starts; best_start added, also after stopping early. → `info_combines_starts`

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
- ValueError: no results or too many, a wrong parameter shape or loss, naming the estimator. → `broken_contract_raises`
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
- predict and a callable metric may use other data than `X`. → `callable_metric_may_predict_on_other_data`

## FitProblem.jacobian

**Behaviour**
- Equals `differentiate` for every predefined symbol, with constants on either side, where predict is finite. → `equals_symbolic_derivative`
- Belongs to the `c_free` given, in a new array each time. → `follows_c_not_the_last_evaluation`
- One row per free parameter: fixed ones have none, repeated ones are summed. → `free_parameters_only`
- Custom symbols use their own rules; a given rule replaces the predefined one. → `custom_symbols_use_their_rules`, `given_rule_replaces_the_predefined_one`
- None if a symbol applied to a free parameter has no rule; elsewhere none is needed. → `needs_rules_only_around_free_parameters`
- None with "codegen" or over the memory limit. → `jacobian_is_none_with_codegen`, `none_over_the_memory_limit`

**Edge cases**
- No free parameters: shape (0, n_samples). → `free_parameters_only`
- A power whose base is 0: derivatives by the base and by the exponent, without a warning. → `power_of_a_zero_constant`, `power_at_zero`

**Raises**
- ValueError naming the symbol: a derivative rule that cannot be used. → `unusable_rule_raises`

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

## LevenbergMarquardt, LevenbergMarquardt.prepare, LevenbergMarquardt.fit

**Behaviour**
- Fits within bounds and reports convergence, also from a start on a bound. → `lm_fits_within_bounds`
- Squares are minimised whatever the metric; the metric is reported. → `lm_minimises_squares_whatever_the_metric`
- Derivatives in one pass, by finite differences where there are none or they are not finite; no warnings. → `fits_with_and_without_one_pass`
- evaluations counts the finite differences, one per constant and Jacobian, only where used (decided). → `evaluations_count_finite_differences`
- Screening finds a better start, with and without a prior ppf. → `screening_picks_better_start`
- `screening_points=1` begins at the drawn start itself. → `screening_picks_better_start`
- Further draws outside the bounds are clipped to the nearest bound. → `screened_draws_clipped_to_bounds`
- Points are compared on `screening_rows` evenly spaced rows; negative is all. → `screening_compares_on_screening_rows`
- A start at a spec's value begins exactly there; further starts are screened. → `value_start_not_screened`
- The first of k starts gives exactly the single-start fit. → `lm_first_start_is_single_start_fit`
- info: converged, evaluations (without screening), iterations, message if not converged. → `lm_info_reports_run`
- A step within `ftol` or `xtol` ends the fit, a larger one does not. → `tolerances_stop_fit`
- `max_steps` ends the fit; it counts the steps tried, also those not taken. → `lm_info_reports_run[max_steps-1]`, `rejected_step_counts_towards_max_steps`

**Guarantees**
- The same seed gives the same fit, whatever was fitted before. → `lm_fit_depends_only_on_seed`
- A constant held at its bound does not stop the others. → `other_constants_fitted_with_one_at_its_bound`
- Small-valued data are fitted equally well. → `lm_fits_within_bounds`, `other_constants_fitted_with_one_at_its_bound`

**Edge cases**
- A start at the exact fit, or very far from it (1e9). → `lm_fits_within_bounds`
- A start at the best fit of a wrong form converges there. → `lm_minimises_squares_whatever_the_metric[at-optimum]`
- A prior of zero width does not stop the fit. → `lm_fits_within_bounds`
- One screening row. → `screening_compares_on_screening_rows[1-row]`
- The first and the last row are among the `screening_rows` (decided). → `screening_compares_on_screening_rows[3-rows]`
- A product of constants with the wrong sign still fits (decided). → `fits_from_a_hard_start[wrong-sign]`
- A start undefined on one side still fits (decided). → `fits_from_a_hard_start[undefined-side]`
- A constant that cannot move either way does not stop the others. → `fits_from_a_hard_start[undefined-sides]`
- Undefined everywhere: fails without raising or warning, one evaluation per start. → `undefined_everywhere_fails`, `fit_emits_no_runtime_warning[lm-undefined]`
- Overflowing residuals or derivatives emit no warning. → `fit_emits_no_runtime_warning[lm-overflow]`, `fit_emits_no_runtime_warning[lm-derivative-overflow]`

**Raises**
- ValueError: a derivative rule that cannot be used, no silent fallback (decided). → `lm_unusable_rule_raises`

**Regressions**
- Constants with narrow bounds or tiny values, and large float32 targets, were returned as drawn, as converged. → `lm_fits_whatever_the_scale`
- A last step within `xtol` was not taken, which could leave an exact form above the success threshold. → `tolerances_stop_fit[xtol-above]`
- A start could begin where the expression is undefined on a row that was not screened, and fail. → `screened_point_undefined_on_other_rows_skipped`
- Data without rows raised ZeroDivisionError. → `no_rows_fails`

**Not tested, on purpose**
- The overflow warning on construction with targets above about 1e154. (decided: likely misuse)
- Running on one thread (timing). (decided)
- How good the default fits are: benchmarks, not a contract. (decided)
- The retry after a singular matrix: only reachable with subnormal residuals. (decided)
- Numerical tuning: damping factors, difference step size, prior width as unit, the "exact fit" threshold. (not a contract)
- A `StartResult.loss` scaled by the number of rows: it ranks the starts the same. (equivalent)
- The text of the messages. (wording)

## ThoroughLevenbergMarquardt, ThoroughLevenbergMarquardt.fit

**Behaviour**
- Stops at an exact fit (RMSE at most 1e-9 std of `y`), else runs every start; `starts` and `exact` say so. → `thorough_stops_at_exact_fit`
- The first start is that of `LevenbergMarquardt`, with its settings section. → `thorough_first_start_is_that_of_lm`
- A drawn start is fitted with a loss that huge errors cannot dominate, then by least squares. → `drawn_start_resists_outliers_then_fits_squares`
- One pass and finite differences take the same steps, also with that loss. → `same_steps_with_and_without_one_pass`
- The other starts alternate, drawn first, then near the best (decided); evaluations are summed. → `further_starts_alternate_between_prior_and_best`
- The best result is refined whatever `ftol` and `xtol` are. → `best_result_refined_whatever_the_tolerances`
- A start near the best begins at the best of `screening_points` points around it. → `start_near_best_is_screened`

**Guarantees**
- Every start stays within the bounds. → `thorough_starts_stay_within_bounds`
- The same seed gives the same fit, whatever was fitted before. → `lm_fit_depends_only_on_seed[thorough]`
- Undefined or overflowing values emit no warning. → `fit_emits_no_runtime_warning[thorough-undefined]`, `fit_emits_no_runtime_warning[thorough-overflow]`

**Edge cases**
- Undefined everywhere: every start runs and fails, without raising. → `undefined_everywhere_fails[thorough]`

**Not tested, on purpose**
- Recovery rates and timing: benchmarks, not a contract. (decided)
- How near the best a start near the best begins. (tuning)
- A constant `y`, where only an RMSE of exactly 0 is an exact fit. (decided)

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

**Regressions**
- SciPy's Powell raises ValueError at some perfect fits, which ended the run; the best point is kept (other methods still raise). → `powell_raising_keeps_best_point`
- A ValueError of the metric was taken for SciPy's own with Powell. → `powell_passes_on_errors_of_the_metric`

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
