# SRToolkit.analysis.success

Tests: `tests/analysis/test_success.py`

Decided: the curve describes the search, runs solved only by the refit are counted beside it. Unsolved
runs stay unsolved after they stopped, unless they were not allowed to go on: after these the curve
is a lower bound (no Kaplan–Meier estimate).

## success_curve

**Behaviour**
- The share of runs solved within each budget, at the budgets given or where it changes. → `share_solved_within_each_budget`
- One curve per dataset, approach and noise; missing runs are counted. → `one_curve_per_condition_of_a_grid`
- A given threshold replaces the runs' own. → `threshold`
- Budgets are in the count asked for. → `count`
- nan and a lower bound after the first unsolved run that was not allowed to go on. → `unknown_after_an_unsolved_run_stopped`
- Which stop reasons make the share unknown. → `unsolved_run_that_could_have_gone_on`
- Runs solved only by the refit are unsolved and counted. → `refit_is_not_part_of_the_curve`

**Edge cases**
- No runs give no curves. → `no_runs`
- A run that ended before its first call is unsolved. → `run_without_calls`

**Raises**
- ValueError: no threshold, or different ones on one dataset, also of different approaches. → `unclear_threshold_raises`
- ValueError: a count that a run does not know; the error names the run. → `unknown_count_raises`

**Not tested, on purpose**
- TypeError for a wrong source (covered) by `select` in test_runs.py.

## SuccessCurve, SuccessCurve.num_runs

**Behaviour**
- Holds the condition, threshold, count and each run's outcome. → `share_solved_within_each_budget`
- low and high are the 95 % Wilson interval. → `wilson_interval`

## SuccessCurves.average

**Behaviour**
- Weights each dataset the same; known up to the earliest end. → `each_dataset_counts_the_same`
- One per approach and noise; adds up missing runs, also of datasets without a curve. → `one_curve_per_approach_and_noise`

**Edge cases**
- An average of curves without an end goes on to the longest run. → `curves_without_an_end`

**Raises**
- ValueError: approaches have different datasets. → `different_datasets_raise`

## SuccessCurves, SuccessCurves.plot

**Behaviour**
- A step line per approach; one without a limit keeps its last value. → `draws_the_curves`
- The lower bound is dotted, without a band. → `lower_bound_is_dotted`
- Bands from low to high are drawn on request; averages have none. → `intervals`
- Equal curves are moved up and down by their width. → `equal_curves_stay_visible`
- Axis labels, a logarithmic budget and percentages. → `axes_say_what_they_show`
- In a figure's block, plots share their budgets, and known curves go on. → `same_budgets`
- share_x=False leaves each its own. → `own_budgets`
- Limits set by the user are kept. → `limits_of_the_user_are_kept`
- Dataset, noise and noise kind choose the curves. → `arguments_choose_the_curves`

**Edge cases**
- More than 8 approaches warn, unless highlighted. → `many_approaches_warn`
- That warning points at the user's call. → `many_approaches_warning_points_at_the_caller`
- Budgets in different counts are not shared. → `different_counts_are_not_shared`
- Given budgets are joined by lines, in increasing order. → `given_budgets_are_joined_by_lines`

## SuccessCurves.caption

**Behaviour**
- Threshold, runs, early ends, intervals and refits, if there are any. → `what_the_reader_must_know`
- Why curves are dotted, and why runs count as unsolved after they stopped. → `why_runs_stopped`
- Is for the dataset, noise and noise kind given. → `arguments_choose_the_curves`
- With the axes of a plot, it explains what is dotted only in a shared range. → `dotted_only_in_a_shared_range`
- Says that it is an average, with thresholds per dataset and no intervals. → `average`
- Counts those of approaches without a curve. → `missing_runs_of_approaches_without_a_curve`

**Not tested, on purpose**
- Inside a full block (covered): it draws nothing, `what_the_reader_must_know`.
