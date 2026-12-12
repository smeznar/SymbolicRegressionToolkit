# SRToolkit.evaluation.callbacks

Tests: `tests/evaluation/test_callbacks.py`

## ExprEvaluated, ExprSkipped, BestExpressionFound, ExperimentEvent

**Behaviour**
- A run sends start, eval/best and skip events, then end. → `dataset_run_sends_events_in_order`
- Eval, best and skip events carry counts, errors and one id. → `expr_events_carry_counts_and_new_best`
- Start and end get the run's ExperimentEvent; end its EvalResult. → `experiment_event_describes_the_run`
- A hook's reason stops the run; the evaluator's own check wins. → `hook_stop_reason_ends_the_run`
- on_skip is still called after the run has stopped. → `on_skip_fires_after_stop`

**Regressions**
- Without a dataset threshold the event got None, not RMSE's default 1e-7. → `event_threshold_is_rankings_default`

**Not tested, on purpose**
- Dataclass field storage. (covered) by `expr_events_carry_counts_and_new_best`, `experiment_event_describes_the_run`

## Callback, Callback.on_expr_evaluated, Callback.on_best_expression, Callback.on_skip, Callback.on_experiment_start, Callback.on_experiment_end

**Behaviour**
- Callback() is instantiable and every hook returns None. → `default_hooks_return_none`

## Callback.get_state, Callback.set_state

**Behaviour**
- get_state is {} and set_state does nothing by default. → `default_state_is_empty`

**Edge cases**
- A non-JSON get_state makes saving the snapshot raise TypeError. → `unserialisable_state_fails_snapshot`

## Callback.to_dict, Callback.from_dict, Callback.from_config_dict

**Behaviour**
- to_dict is JSON-safe with the params; from_config_dict rebuilds. → `config_round_trip`

**Raises**
- TypeError: from_config_dict with a class of another kind. → `from_config_dict_rejects_bad_config[not-a-callback]`
- ImportError: from_config_dict with a class that cannot be imported. → `from_config_dict_rejects_bad_config[not-importable]`
- KeyError: from_config_dict without callback_class. → `from_config_dict_rejects_bad_config[no-class-key]`

## CallbackDispatcher, CallbackDispatcher.get_callbacks, CallbackDispatcher.add, CallbackDispatcher.remove

**Behaviour**
- Starts empty; add appends, remove removes, order is kept. → `add_and_remove_keep_order`

**Guarantees**
- The input list and get_callbacks's result are copies. → `does_not_mutate_callers_list`

**Regressions**
- add changed the caller's list; get_callbacks returned the internal one. → `does_not_mutate_callers_list`

**Raises**
- ValueError: removing a callback that was never added. → `remove_unregistered_raises`

**Not tested, on purpose**
- Message of the remove error. (decided: only the type is fixed)

## CallbackDispatcher.on_expr_evaluated, CallbackDispatcher.on_best_expression, CallbackDispatcher.on_skip

**Behaviour**
- First stop reason returned, all callbacks called; False and "" name the class. → `returns_first_reason_and_calls_all`

**Regressions**
- numpy.bool_(False) did not stop the run like False. → `returns_first_reason_and_calls_all[numpy-false]`

## CallbackDispatcher.on_experiment_start, CallbackDispatcher.on_experiment_end

**Behaviour**
- Start and end events reach every callback. → `lifecycle_events_reach_all`

## CallbackDispatcher.get_state, CallbackDispatcher.set_state

**Behaviour**
- get_state lists import path and state per callback, in order. → `get_state_lists_class_and_state`
- States go by position; a moved non-empty one is dropped with a warning. → `set_state_matches_position_and_class[same-order]`, `set_state_matches_position_and_class[swapped]`, `set_state_matches_position_and_class[class-absent]`, `set_state_matches_position_and_class[moved-empty]`

**Edge cases**
- Fewer or more saved states than callbacks; the extra is dropped silently. → `set_state_matches_position_and_class[fewer-states]`, `set_state_matches_position_and_class[more-states]`

## ProgressBarCallback, ProgressBarCallback.on_experiment_start, ProgressBarCallback.on_expr_evaluated, ProgressBarCallback.on_experiment_end, ProgressBarCallback.to_dict, ProgressBarCallback.from_dict

**Behaviour**
- The bar is sized to the budget and labelled. → `bar_total_and_desc`
- The bar jumps to evaluation_number, continues, closes at the end. → `bar_follows_evaluation_number`
- A negative max_evaluations gives an unbounded bar. → `no_limit_gives_unbounded_bar`
- Config round trip. (covered) → `config_round_trip`

**Edge cases**
- Without on_experiment_start no bar is shown and nothing fails. → `no_bar_without_start`

**Regressions**
- A negative budget gave a bar of total -1, not an unbounded one. → `no_limit_gives_unbounded_bar`
- A run without a limit never closed its bar (tqdm truthiness). → `no_limit_bar_closed_at_end`

**Not tested, on purpose**
- The bar's unit label " expr". (decided: cosmetic, accepted survivor)

## EarlyStoppingCallback, EarlyStoppingCallback.on_expr_evaluated, EarlyStoppingCallback.on_best_expression, EarlyStoppingCallback.to_dict, EarlyStoppingCallback.from_dict

**Behaviour**
- Stops when a new best is strictly below threshold. → `stops_below_threshold`
- Stops once max_evaluations calls are counted. → `stops_at_max_evaluations`
- None for a limit never takes the experiment's limit. → `none_ignores_experiment_limits`

**Edge cases**
- max_evaluations=1, the smallest budget, stops at call 1. → `stops_at_max_evaluations[smallest-budget]`

**Raises**
- ValueError: max_evaluations < 1 or a NaN threshold. → `rejects_invalid_limits`

**Regressions**
- threshold was required; None took the experiment's limits instead. → `none_ignores_experiment_limits`

## TimeLimitCallback, TimeLimitCallback.on_experiment_start, TimeLimitCallback.on_expr_evaluated, TimeLimitCallback.on_skip, TimeLimitCallback.get_state, TimeLimitCallback.set_state, TimeLimitCallback.to_dict, TimeLimitCallback.from_dict

**Behaviour**
- Returns "time_limit" at the next event once the limit has elapsed. → `stops_once_limit_elapsed`
- get_state is {"elapsed": seconds since start}. → `state_is_elapsed_time`
- set_state continues from "elapsed", started or not. → `set_state_continues_from_elapsed`

**Edge cases**
- Unstarted, or after set_state({}), the timer never runs. → `never_stops_before_start`
- Any positive limit is valid, e.g. 0.5 s. → `accepts_sub_second_limit`
- An inf limit is accepted and never stops. → `infinite_limit_never_stops`

**Raises**
- ValueError: a limit that is not strictly positive, or NaN. → `rejects_invalid_limit[zero]`, `rejects_invalid_limit[negative]`, `rejects_invalid_limit[zero-timedelta]`, `rejects_invalid_limit[nan]`
- TypeError: a non-number such as a str, naming time_limit. → `rejects_invalid_limit[str]`

**Regressions**
- NaN was accepted; a str gave an error not naming time_limit. → `rejects_invalid_limit[nan]`, `rejects_invalid_limit[str]`

## LoggingCallback, LoggingCallback.on_experiment_start, LoggingCallback.on_best_expression, LoggingCallback.to_dict, LoggingCallback.from_dict

**Behaviour**
- Without log_file each new best is printed; it never stops. → `logs_new_best_to_stdout`
- Placeholders give each experiment its own file, appended to. → `log_file_per_experiment`

**Edge cases**
- Without on_experiment_start the name keeps its placeholders. → `placeholders_unresolved_without_start`
- seed None renders "None"; missing parent dirs are created. → `log_file_name_details`
- One event gives one line even if (un)locking fails. → `writes_when_lock_fails[lock-fails]`

**Raises**
- KeyError: an unknown placeholder, naming it, at start. → `unknown_placeholder_raises_at_start`

**Regressions**
- A failed unlock wrote the line a second time. → `writes_when_lock_fails[unlock-fails]`
