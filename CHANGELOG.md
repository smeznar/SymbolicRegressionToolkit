### SymbolicRegressionToolkit-2.1.0

#### Added
- **Budgets on more than calls.** `Budget(generated=, proposed=, unique=, scored=, steps=, time=)` (in `SRToolkit.utils.types`) ends a run at the first limit it reaches: everything the approach put forward including skips, calls to `evaluate_expr`, distinct expressions, distinct expressions that were scored, steps of the approach, or wall time (seconds or a `timedelta`). Datasets, benchmarks, `Evaluator`, `extend_run`, `ExperimentJob.extend` and `EarlyStoppingCallback` take one as `budget=`; an `int` limits the calls, `None` is no limit.
- **Run history.** A run records its calls, skips and steps in one ordered history (`EvalResult.history`), including which model a skipped expression repeats and when each step ended. `EvalResult.counts` gives the length of the run in every count, and `trace()`, `best_so_far()`, `calls_to_threshold()` and `best_error_within()` take `count=` to measure progress in it, e.g. `count="scored"` or (except `trace()`) `count="steps"`. `ModelResult.scored` tells whether an expression reached the ranking.
- **Reads of the targets are recorded.** Approaches should evaluate expressions only through `evaluate_expr`. Reading `evaluator.y` is allowed but discouraged, because the budget does not limit what is computed from it, so `EvalResult.targets_accessed` tells whether `y` was read before evaluation stopped (`None` for results saved before 2.1). It is kept in saved results and checkpoints and shown by `print_results`. `Evaluator.y` can no longer be assigned.
- **Single-pass approaches.** A subclass of `SinglePassApproach` implements only `propose(X, y, seed)`, for methods that compute their expressions from the data at once (e.g. sparse regression or a pretrained transformer); the framework scores what it returns. `EvalResult.single_pass` marks these runs, also in `print_results`. See `examples/custom_approach_single_pass.py`.
- **Constraints on unfinished expressions.** `PartialExpression` is an expression tree with holes, for approaches that write an expression one symbol at a time. An `ExpressionConstraint` can implement `partial_check(partial)`, which tells whether an unfinished expression can still become valid, and `allowed_symbols(constraints, partial, hole)` returns the symbols that may come next. All built-in constraints except `OutputBounds` implement it. `RequiredVariables` takes `max_size`, a limit on the size of the expression, so that such approaches keep enough room for the variables that are still missing.
- **Backtracking and simpler grammar constraints.** `Derivation.undo(steps=1)` takes back the last applied rules, constraint states included. The slot passed to a `GrammarConstraint` has `depth`, `count(symbols)`, `rule_count(rule)` and `inside(symbols)`, so most constraints need no state. For rules about the structure, `aggregate(rule, combine, hole_value)` collects information from the bottom of the parse tree up to its root, with the rule applied. `update` must now return new states instead of changing the old ones.
- **EDHiE follows the constraints of the task while decoding.** Every position gets the most likely symbol that the required constraints allow, custom ones with a `partial_check` included. This changes only expressions that would break a constraint; `EDHiE(constrained_decoding=False)` decodes as before.
- **ProGED follows the constraints of the task while sampling.** A grammar rule is chosen only among those that the required constraints allow, custom ones with a `partial_check` included. This gives more distinct valid expressions, but changes their probabilities and can change the results of a seed; `ProGED(constrained_sampling=False)` samples as before. With your own grammar, write the brackets its expressions need: without them, guided sampling can miss some valid expressions.
- `EDHiE(kl_capacity=...)` trains the HVAE with a rising target for the KL term instead of a rising weight (Šega, 2026). It is off by default: on 8 Feynman datasets a capacity of 20 found fewer equations than the default loss (19% against 33% of the runs).
- `EDHiE(min_parent_weight=...)` keeps mutated children closer to their parents, for a more local search. The default is 0.75, which changes the results of a seed; 0 mutates as before.
- **Genetic programming.** `GeneticProgramming` (in `SRToolkit.approaches`) evolves a population of expression trees. Options cover initialisation, selection, replacement, mutations, length and constants, and a subclass can replace or add operations.
- **Deep Symbolic Regression.** `DSR`, the first approach shared as a bundle (`bundles/dsr/`), trains a recurrent network to write better expressions (Petersen et al., 2021). Constraints of the task guide the writing, custom ones with a `partial_check` included, and `gp=GeneticProgramming(...)` continues from each batch with genetic programming (Mundhenk et al., 2021). The [Approaches page](https://smeznar.github.io/SymbolicRegressionToolkit/latest/approaches/) lists the differences from the original.
- `Candidate(expr, values=[...], fixed=False)` gives the constants of an expression values: starting points of the fit, or with `fixed=True` the values to score. It works in `ask` too.
- `Evaluator.count_skip(reason, expr)` takes the skipped expression and returns its earlier model, if there is one. The events of evaluations, skips and new best expressions have the new fields `counts` and `wall_time`.
- **Pluggable parameter estimators.** `ParameterEstimator` is now a base class that does the plumbing of a fit (specs, fixed values, seeding, starting points, several starts, scoring); a subclass implements only `fit_one` (or `fit`, for all starts at once), with full access to the expression and the data through a `FitProblem` (bounds, `objective`, `residuals`, `predict`), and returns the constants it found with the loss it minimised (the objective or its own, e.g. with a sparsity penalty), by which the best start is chosen. The base class reports the objective of the chosen parameters, so values from different estimators can be compared. The objective is the metric the caller reports: the RMSE for `RMSERanking`, and for a `HoldoutMetric` refit its metric if it is `"rmse"`, `"mse"`, `"mae"` or a callable, otherwise the RMSE; `ParameterEstimator(..., metric=...)` takes the same, a callable `metric(predict, X, y)` being lower-is-better. Choose one with the new `estimation.estimator_class` setting: `"minimize"` (`ScipyMinimize`, with results identical to 2.0), `"least_squares"` (`ScipyLeastSquares`, `scipy.optimize.least_squares` on the residuals, configured by the new `least_squares` section) or the import path of your own class. `RMSERanking` and `HoldoutMetric` build the estimator the settings name. An estimator declares whether it is `deterministic` (per instance, so it can depend on its settings); a run whose ranking is not (`RankingFunction.deterministic`, which `RMSERanking` takes from its estimator) gets `EvalResult.deterministic = False`, kept in saved results and checkpoints and shown by `print_results`, and `HoldoutMetric` adds `deterministic: False` to its entry. An `estimation.estimator_class` that is neither an alias (matched exactly) nor an import path fails when the settings are built, and `HoldoutMetric` resolves its estimator when it is built. A resumed run stays not deterministic once any session was not, and the holdout line of `print_results` shows " (not reproducible)" when its fit was not deterministic.
- **A thorough estimator.** `estimation.estimator_class="thorough"` (`ThoroughLevenbergMarquardt`) searches much longer for the best constants: up to 400 starts, stopping at an exact fit. On a benchmark of 568 fits it finds the constants of a right expression in 99% of the fits, against 77% for the default (more of these expressions have 3 or more constants than in a typical run), at 0.2 s per fit on average with 1000 rows. It reads the `levenberg_marquardt` settings section, and its `info` adds `starts` and `exact`. A custom estimator can set its own number of starts (`default_num_starts`) and stop before the last one.
- **Refitting the best expressions.** After each finished run of a dataset with `y` (`evaluate_approach`, `extend_run`, grid jobs), its best expressions are fitted again on the training data, in the same way for every approach and seed, and reevaluated with the constants found. By default the top models and the Pareto front are fitted from 20 starts of the `"thorough"` estimator, then the 10 best in the new order from up to 400. The results have the new values: `min_error`, `best_expr`, `success`, `top_models()` and `pareto_front()` can differ from what the search found. A model's `error` and `parameters` stay what the search found; the new fields `refitted_error` and `refitted_parameters` hold the better fit, and `best_error` and `best_parameters` give the refitted values if there are any. So `best_so_far()`, `calls_to_threshold()`, `best_error_within()` and checkpoints still describe the search. With a ranking without targets (BED) only the constants change, not the errors. This takes about 15 s per run with 1000 rows; of a successful run only the best expression is refitted, which is much faster. The new `refit` settings section (`RefitSettings`: `enabled`, `scope`, `steps`, each step with its own `Settings`) configures it, `Settings(refit={"enabled": False})` turns it off, and changing it does not block resuming a run. The `Refit` augmenter does a single refit of any results and only adds data to them.
- `Evaluator.reevaluate(expr, parameters)` scores an evaluated expression with other constants once evaluation has stopped, with the run's ranking and constraints. Custom rankings with `needs_targets` must respect fixed specs in `score`, which it uses.
- **Automatic test scoring.** Every finished run of a dataset with a test split is scored on it (`evaluate_approach`, `extend_run`, grid jobs), under `test_<metric>` (e.g. `test_rmse`). The new `holdout` settings section (`HoldoutSettings`: `enabled`, `metric`, `scope`) configures it; by default the metric follows the ranking, and the top models and the Pareto front are scored. A refitted run is scored with its refitted constants. Constants are never fitted on the test split: a model without fitted ones (BED scored with a built-in metric, not refitted) gets `nan`. Changing the section does not block resuming a run. `Dataset.holdout_metric(...)` builds the same `HoldoutMetric` to score results again, e.g. with another metric or a refit.
- Augmenters take `scope="pareto"`, the models on `EvalResult.pareto_front()`, and a list of scopes, e.g. `["top", "pareto"]`, which is now the default of `HoldoutMetric`.
- `top_k` defaults to 100 instead of 20 everywhere, and `print_results(detailed=True)` lists the models on the Pareto front instead of the top models (`model_scope="top"` lists those).
- `Dataset.y` and `Dataset.test_y` are computed from the ground truth when none were given and the ranking needs targets (they were `None`), so these datasets are refitted and `Evaluator.get_metric` works on them. It is not saved with the dataset.
- **Sorting models.** `EvalResult.top_models(k, by=...)` sorts by an augmentation (`by="test_rmse"`), a function of the model or a list of these, without changing the result. Augmenters support it with the new `ResultAugmenter.sort_key`, which `HoldoutMetric` has.
- **Filtering finished results.** The augmenter `ConstraintFilter(constraints, expressions=10)` checks the top models of a result from the best one down until enough satisfy the constraints, and those on the Pareto front, e.g. checks too slow for every expression of a search. After a `Refit` it checks the refitted constants. `top_models(by="constraints")` lists the ones that passed first.
- `HoldoutMetric` records which data it scored (`data_hash`, `data_rows`).
- **Test sets for the built-in benchmarks.** Every `Nguyen`, `Feynman` and `SRSD_Feynman` dataset has a test split of 2,000 rows from the same input ranges as its training data, which is unchanged. Finished runs are scored on it (`test_rmse`); turn this off with `settings.holdout.enabled=False`. `Benchmark.add_dataset(test_source=...)` gives your own benchmarks one. On `SRSD III.12.43` (an integer input from 1 to 99) all test inputs also occur in the training data.
- `Dataset.replace(ranking_function=, success_threshold=, budget=, settings=)` returns a checked copy of a dataset that scores or limits runs differently, e.g. a benchmark dataset ranked by BED. A new ranking resets the success threshold to its default. `evaluate_approach(resume=True)` refuses the finished checkpoint of a run scored by another ranking, and so do grid jobs; `EvalResult.ranking` records the ranking, and `ExperimentGrid.load_results` refuses results of another one. `print(dataset)` says when the ranking's default threshold is used.
- `Dataset.resample_test(n, samplers=..., seed=...)` returns a copy with a new test split, e.g. drawn from wider ranges for an extrapolation test; the copy is named after its data (`<name>_test_<hash>`). `Dataset.from_samplers(..., test_samplers=...)` draws the test split from other samplers in one call, and `Dataset.resample` takes `samplers=`.
- A `(low, high)` pair stands for `UniformSampling(low, high)` wherever samplers are taken, e.g. `Dataset.from_samplers(ground_truth, [(0, 5), (1, 6)])`.
- **Noise.** `Dataset.with_noise(level, kind="gaussian", seed=...)` returns a copy with noise on the targets `y` the search runs on (standard deviation `level * std(y)`; `kind` is `"gaussian"`, `"uniform"` or `"laplace"`, or `"srbench"`: Gaussian scaled by `sqrt(mean(y**2))` as in SRBench); `X` and the test split stay clean. A seeded copy is rebuilt from the base data (`NoisySource`) instead of stored. `ExperimentGrid(..., noise_levels=[0, 0.01, 0.1], noise_kinds=["gaussian"])` makes noise an axis of the grid: each job adds its noise with its own seed, results go to `{dataset}_{kind}{level}/`, and `build_job`, `load_results` and `run_job` (`--noise`, `--noise-kind`) take the condition.
- **Selecting jobs.** `ExperimentGrid.jobs(state=, dataset=, approach=, seed=, noise=, noise_kind=)` returns the jobs that pass the filters; each takes one value or a list, and `state` also takes the groups `"unfinished"` (interrupted and crashed) and `"remaining"` (not started and unfinished). `save_commands(path, jobs=...)` writes commands for any such selection, and the `commands` subcommand takes the same filters (`--state`, `--dataset`, `--approach`, `--seed`, `--noise`, `--noise-kind`).
- `EvalResult.seed` is the seed of the run, also in saved results and those from a checkpoint (`None` for results saved before it existed).
- **Choosing runs to analyse.** The new subpackage `SRToolkit.analysis` starts with `select(source, dataset=, approach=, seed=, noise=, noise_kind=, where=)`, which picks runs from an `ExperimentGrid` (also while it is running), `Results` or a list of `EvalResult`s. The returned `Runs` only refer to the result files of a grid: `run.load()` reads one result at a time, so large grids fit in memory. `Runs` can be narrowed with `select` and joined with `+`, and their `missing` lists the grid's runs without a result.
- **Collecting values from runs.** `SRToolkit.analysis.collect(source, ["success", "counts.generated", "test_rmse.best_value"], length=lambda result: ...)` returns one dictionary per run with its dataset, approach, seed, noise and the values asked for: attributes of `EvalResult`, augmentations (a dot looks inside a dictionary) and functions of the result. `iter_models(result, scope=, augmented_by=)` goes through the models of a run, for a result with `keep_all_models=False` from its checkpoint.
- **Success curves.** `SRToolkit.analysis.success_curve(source, budgets=, threshold=, count=)` gives the share of runs solved within each budget, per dataset, approach and noise. The result holds the numbers, with 95% Wilson intervals; `plot("NG-9")` draws one dataset, `average()` averages over the datasets, and `caption()` writes what a reader has to know, e.g. missing runs and why runs stopped early. More analyses will follow the same design.
- **One look for all figures of a paper.** `SRToolkit.analysis.make_style(runs, order=, labels=, highlight=, colors=, width=, font_size=, font=)` returns a `PlotStyle` that gives each approach the same colour, marker and name in every plot. `with style.figure(rows, columns):` arranges several plots with one legend and the same range of budgets, and `style.save` writes the figure. matplotlib is a new dependency.
- **Clearer progress.** `ExperimentGrid.progress()` (and the `progress` subcommand) prints a summary of the jobs by state, a table whose cells show running (`▸n`) and interrupted or crashed (`✗n`) jobs besides `done/total`, with a noise column and a total row, then the running and unfinished jobs with their evaluations, best error and wall time so far, and the limit of the budget they are closest to. It takes the filters of `jobs`, `state` for the jobs listed, and `by=` for the axis in the columns (`"approach"`, `"dataset"` or `"noise"`); with `by=None`, or when the table is wider than the terminal, it has one row per dataset, noise condition and approach instead. Dataset names are shown without the data hash at their end (`I.16.6_bbc1dafb` as `I.16.6`) unless two would then be the same, and the `dataset` filters take these names too.
- `EvalResult.best_expression` gives the best model as an `Expression` with its constant specs, ready for `simplify(result.best_expression)`. Results carry their `symbol_library`, which `get_results` and `Results.from_checkpoint` set and which is saved with the result.
- The environment variable `SRTOOLKIT_DATA_DIR` (an absolute path) moves the data cache and the installed bundles, e.g. off a small home folder on a cluster.
- `Grammar.generate_one`, `Derivation.generate` and `Derivation.sample` take `rng`, a `numpy.random.Generator` to draw from instead of NumPy's global random state.
- **Extras on symbols.** `Symbol` and `SymbolLibrary.add_symbol` take `extras`, optional knowledge about a symbol: its derivative as a rewrite rule, the cases in which it is undefined, properties such as `commutative` or `inverse`, and any keys of your own. The predefined operators and functions have them. Saved libraries do not change.
- `differentiate(expr, wrt)` returns the derivative of an expression with respect to a variable or a constant as an `Expression`, or a list of derivatives for a list `wrt`, whose entries can be lists for higher and mixed derivatives. It uses the derivative rules in the extras, so custom symbols with a rule work too.
- `simplify` turns `a^1` into `a` (rule group `"identities"`).
- Merging results (`+`, `+=`, `ExperimentGrid.load_results`) warns when results of one dataset were scored on different test data.
- **Choose which runs share an adapted state.** `ExperimentGrid(adapted_states=)` takes a list of `AdaptedState(path, approach=, dataset=, seed=)`, one per state file (e.g. a trained model), with the runs that use it: one value, a list, or all if left out. A dict with these fields works too. Seeds can now have their own states, e.g. `[AdaptedState(f"hvae_{s}.pt", approach="EDHiE", seed=s) for s in range(10)]`. `adapt_one(seed=)` and the command `adapt --seed` adapt the state of one seed.

#### Changed
- **`adapt` takes a seed:** `adapt(X, background_knowledge, required_constraints, seed=None)`. Custom approaches that override it need the new parameter. The framework passes the run's seed, or the first one if several seeds share the adapted state, so adapting in seeded runs is now reproducible. `Dataset.adapt_or_load` takes `seed`, and `extend_run` and `ExperimentInfo` take `adaptation_seed`. `EDHiE(training_seed=)` is removed: use `adapt(..., seed=)`; saved configs with it still load, without it.
- `adapted_states` no longer takes `{approach: {dataset: path}}`: write `AdaptedState(path, approach=..., dataset=[...])` for each path. A saved `grid.json` with the old form still loads. The grid now warns about a shared state only if its datasets have different symbol libraries, and also if no run uses any of the states. A new `grid.json` has format 3, which earlier versions refuse.
- The prepare file of `ExperimentGrid.save_commands` has only the adapted states that the written jobs need.
- **`max_evaluations` is now `budget`** on `Dataset`, `Dataset.from_samplers`, `Benchmark.add_dataset`, `Benchmark.add_from_samplers`, `Evaluator`, `Dataset.extend_run`, `ExperimentJob.extend`, `EarlyStoppingCallback` and `ExperimentEvent`. No limit is `None`, not a negative number; in `extend_run` and `extend`, `None` keeps the last budget and `Budget()` removes all limits. Getting or setting `dataset.max_evaluations` raises an error that names `budget`.
- **SRSD success thresholds** follow the scale of each dataset's `y` (`1e-10 * std(y)`, higher on six datasets) instead of an RMSE of `1e-7` everywhere, which a constant could reach on 28 datasets and rounding could put out of reach on others. Success rates on SRSD are not comparable with earlier versions. The `SRSD_Feynman` docstring lists ten datasets on which success says little.
- **SRSD symbol library:** every SRSD dataset offers `1` and the physical constants `c`, `G`, `h`, `hbar`, `k_B`, `eps_0` and `m_e` as named constants, fits `C` within [-10, 10] (was [-5, 5]) and no longer offers `arcsin`, which no equation uses. With it all 120 equations can be fitted below their success threshold; before, most of the 67 with physical constants could not. The library is the same for all datasets, so it does not hint at the equation.
- **Feynman symbol library:** every Feynman dataset offers `1`, `^4` and `^5` and fits `C` within [-10, 10] (was [-5, 5]), so the right expressions are fitted more reliably. The data and thresholds are unchanged, but success rates are not strictly comparable with earlier versions.
- **Nguyen uses the natural logarithm:** `NG-7` is `ln(1+x)+ln(1+x^2)`, as published (it was log10), and the Nguyen library offers `ln` instead of `log`. Nguyen data version 1.0.1 has new targets for `NG-7`; the other datasets are unchanged.
- `Grammar.from_symbol_library` makes `C` four times as likely as each named constant, instead of sharing a fixed 20 % among the named constants. With one named constant nothing changes; with more, each is sampled more often than before. A run started before this change must not be resumed if its grammar was generated from such a library (e.g. the default one, with `pi` and `e`): it would continue with the new weights without a warning. Finish or restart it.
- **Generated data:** sampled rows whose ground truth is above the `float32` range (3.4e38) in size are redrawn, as in the original SRSD generator. SRSD data version 1.0.4 replaces 68 such rows of `III.14.14`, whose RMSE overflowed.
- A run that uses up its budget has the stop reason `"budget:<limit>"`, e.g. `"budget:proposed"` (was `"max_evaluations"`) or `"budget:time"` (was `"time_limit"`), or `"early_stopping:budget:<limit>"` from an `EarlyStoppingCallback`.
- **Grids keep only the best models of a run by default.** `keep_all_models` of `ExperimentGrid` and `ExperimentInfo` is now `False`: results have the `top_k` models, the Pareto front and a summary. `trace()` and `all_models` of such a result raise, and the other models are lost unless `keep_checkpoint=True`. Use `keep_all_models=True` for the old behaviour. It is also needed for `top_k` below 1 and for datasets whose settings refit or score all models (`scope="all"`), which raise otherwise. Saved grids keep their setting; `evaluate_approach` and `get_results` still keep all models.
- **Results that keep only their best models** (`keep_all_models=False`) have no `all_models`: reading it raises `ValueError` instead of giving only the top models. These are in `result.summary.top_models` (use `top_models()`); `SRToolkit.analysis.iter_models(result)` goes through all models from the checkpoint. `EvalResult(..., summary=...)` takes `all_models=[]`, and `ModelStore.summary(top_k)` returns only the `RunSummary`. Saved results still load.
- Saved results have no indentation, which makes the files about 3 times smaller. `python -m json.tool` formats them for reading.
- `EvalResult.trace` and `Evaluator.trace` are methods, and `EvalResult(...)` takes `history=` instead of `trace=` and `skips=` (`RunHistory.from_calls(trace)` converts a trace). The segments in `EvalResult.limits` hold `budget` instead of `max_evaluations`, and `RunSummary` has other fields. `EvalResult.status_counts` takes `count="unique"`, `"proposed"` or `"scored"` instead of `per="unique"` or `"call"`.
- `evaluator.max_consecutive_skips` and `ExprSkipped.skips_in_a_row` count the expressions in a row that used none of the budget. With a limit on calls these are the skips, as before; with e.g. `Budget(scored=1000)` also repeats.
- **ProGED and EDHiE always skip** repeated expressions and ones that break a required constraint: `skip_evaluated` and `skip_rejected` are removed. Default runs do not change; to make skips count, limit the budget's `generated` (a limit on `steps` counts ProGED's skips too, as each sample is a step). Approaches saved with these options load without them, also if they were `False`. `name`, and `training_seed` of `EDHiE`, can only be given by name.
- **Brackets no longer count towards the length of an expression.** `MaxTokens` is removed: use `MaxTreeSize`, which counts the symbols, so `X_0 + X_1` and `(X_0 + X_1)` have the same length. `max_expr_length` now adds `MaxTreeSize`, and `max_expression_length` of `EDHiE` and `generate_n_expressions` leaves out brackets too. The same limit therefore accepts more expressions than before, so results with one are not strictly comparable with those of 2.0. A saved `MaxTokens` loads as `MaxTreeSize` with a warning.
- **Grammars take the constraints of a task.** `Grammar.add_constraint` accepts an `ExpressionConstraint` that has been set up, custom ones included, and offers only rules after which the expression can still become valid. This replaces three grammar constraints, which are removed: use `NoNesting` for `NoNested`, `MaxSymbolCount` for `MaxOccurrences` and `ConsistentUnits` for `DimensionalConsistency`. They choose the same rules with two exceptions: in a rule such as `E -> sin ( E ) + F`, `F` is no longer inside the `sin`, and `ConsistentUnits` allows powers such as `X_0 ^ 2` of a variable with a unit. Each rule must be a complete piece of an expression. Saved grammars with a removed constraint raise an error that names its replacement.
- `TimeLimitCallback` is removed: use `budget=Budget(time=seconds)`, or `EarlyStoppingCallback(budget=Budget(time=seconds))` next to the dataset's budget. Saved configs with it load as the latter.
- The run's wall time, and so a time limit, continues from the last snapshot on resume.
- **Files.** Checkpoints from 2.0 can be neither read, resumed nor extended: finish these runs with 2.0. Datasets (also those in benchmarks and grids) and results are saved in format 6, which 2.0 cannot use; files saved by 2.0 still load, with `max_evaluations` converted to a budget in their limits and stop reasons. The exception is a file with a grammar that uses `NoNested`, `MaxOccurrences` or `DimensionalConsistency`: remove these from the `constraints` of the grammar in the file to load it.
- **New default for fitting constants: scores change.** Constants are fitted by the new `LevenbergMarquardt` estimator (alias `"levenberg_marquardt"`, settings section `levenberg_marquardt`), from two starts (`estimation.num_starts` was 1 and is now `None`, the estimator's own number), each chosen among 50 screened points. On a benchmark of 568 fits it takes 1 to 1.25 times as long as the old default and finds the constants of a right expression in 86–88% of the fits instead of 56–57%. Do not compare scores with those of 2.0. It minimises squared errors, so a `HoldoutMetric` refit with `metric="mae"` or a callable needs `estimator_class="minimize"` to minimise that metric. The old fits: `Settings(estimation={"estimator_class": "minimize", "num_starts": 1})`; the `minimize` settings section has no effect without it, and changing it then warns.
- `ParameterEstimator(X, y, ...)` raises `TypeError`: it is the base class of estimators now. Use `ScipyMinimize(X, y, ...)`, which takes the same arguments and gives the same results.
- With the `"minimize"` estimator, a `HoldoutMetric` refit with `metric="mae"` or a callable minimises that metric instead of the RMSE; a callable must then be lower-is-better.
- **Python 3.12 or newer** is required, with egglog 14 (for the simplifier). egglog now has prebuilt packages for every supported Python and platform, so installing never needs a Rust compiler. `typing_extensions` is no longer a dependency.
- An augmenter applied again stores its data under one new name (`name_1`, …) on the result and all its models in scope, so the names match.
- On a result that keeps only its top models, a model that is both a top model and on the front gets an augmenter's data on both copies.
- Saving never replaces cached data: `Dataset.to_dict` (and so `ExperimentGrid.add_dataset` and `share.save`) and `Benchmark.add_dataset` raise `ValueError` when the data cache holds other data under the dataset's name, and write nothing. Rename the dataset, or delete the cached data with `data_cache.remove`.
- `Benchmark.create_dataset(name, n_samples=...)` names the result `<name>_<hash>`, so its data and results stay apart from the stored data.
- `ExperimentGrid.add_dataset(benchmark)` adds nothing if one of its datasets fails.
- `ExperimentGrid.create_jobs` is replaced by `ExperimentGrid.jobs`: `create_jobs()` is `jobs(state="remaining")` and `create_jobs(skip_completed=False)` is `jobs()`. `save_commands` takes `jobs=` and `rerun=` instead of `skip_completed`: lines of done jobs get `--rerun` only with `rerun=True`. The `commands` subcommand's `--all` is now `--state all`, with `--rerun` to rerun done jobs.
- `ExpressionToLatex` and `ExpressionSimplifier` default to `symbol_library=None`, which uses each result's own library. Results saved by 2.0 load without a library.
- **Faster fitting of constants.** The default and the `"thorough"` estimator compute the derivatives by all constants in one pass over the expression instead of one evaluation per constant: on a benchmark of 1,422 fits about 1.2x faster in total with 1,000 rows and 1.4x with 10,000, and most with 4 or more constants (1.4x and 1.7x). The fitted constants change slightly, also in resumed runs. Custom symbols take part if they have a derivative rule (`extras={"derivative": [...]}`); expressions where one without a rule is applied to a constant are fitted as before, as are all with the `"codegen"` backend. Your own estimators can use `FitProblem.jacobian(c_free)`.
- Least-squares fitting is faster on large data (about 1.15x with 10,000 rows): the parts of an expression without constants are computed once per fit. The fitted constants do not change. `compile_expr(..., X=...)` does the same for your own code, as `compile_expr_rmse` already did.
- **Faster EDHiE and grammar sampling.** EDHiE trains about 4x faster, sampling its training expressions included, because the HVAE now processes all nodes of the same depth at once. Files with saved weights still load. Training with the same `training_seed` gives slightly different weights than in 2.0. Sampling expressions from a grammar (`Derivation.sample`, also used by ProGED) is up to 3x faster and gives the same expressions for the same seed.
- **EDHiE trains on 40,000 expressions by default** instead of 20,000, so training takes about twice as long. On 8 Feynman datasets it found somewhat more equations (33% against 26% of the runs, a difference that can still be chance). `EDHiE(num_expressions=20000)` trains as before.
- `Settings(...)` takes its sections by keyword only, e.g. `Settings(minimize={"max_iter": 200})`.

#### Fixed
- `Dataset.evaluate_approach` on a BED dataset without `success_threshold` no longer raises `AttributeError`; the experiment events give callbacks the threshold the evaluator uses.
- A dataset from `Benchmark.create_dataset(name, n_samples=..., seed=...)` reloaded with the stored data instead of the drawn data (e.g. in grid jobs) when the stored data was cached. Re-saving after `Dataset.resample_inplace(n, seed=...)` had the same problem; it now raises.
- Simplifying (`simplify`, the `simplify_expr` setting, the `ExpressionSimplifier` augmenter) in a process forked after SRToolkit was imported, e.g. a `multiprocessing` pool with the `"fork"` start method, no longer hangs, and `simplify` no longer warns there.
- Fitting constants with `minimize.method="Powell"` no longer ends the run when SciPy raises at a perfect fit; the best constants found are kept.
- An `Evaluator` without a checkpoint that is not closed no longer gives a `ResourceWarning` (unclosed database) on Python 3.13 and newer.
- Without the compiled extension, or with the `"stack_py"` backend, a custom symbol that writes to its argument (e.g. `np.multiply({0}, {1}, out={0})`) no longer changes the results of later calls of `compile_expr_rmse(..., X=...)`.
- `MaxTreeDepth` and `MaxTreeSize` reject very long expressions instead of failing with a `RecursionError`.
- A run that ends while another process reads its checkpoint, e.g. `ExperimentGrid.progress()`, no longer fails with `database is locked` after saving its result. It waits up to 10 seconds to compact the checkpoint, then leaves it as it is with a warning.

### SymbolicRegressionToolkit-2.0.0 (2026-12-16)

SRToolkit 2.0 reworks most of the toolkit around reproducible, resumable experiments. Runs can be checkpointed, interrupted, resumed, and extended with a larger budget. Datasets carry background knowledge (variable descriptions, physical units, constraints, a reference grammar) and held-out test data. Expressions gain per-constant specs, constraints and a new e-graph simplifier. A dataset, benchmark or experiment grid can be shared as one `.zip` with its data and custom code.

This is a major release: the core classes are renamed (`SR_evaluator` → `Evaluator`, …), settings move into a single `Settings` object, and the API checks its inputs instead of failing later. Most code written for 1.x needs small changes; see **Breaking changes** below. Datasets and benchmarks saved with 1.6 still load, but results files saved with 1.x do not.

#### Highlights
- **Checkpoints and resumable runs.** `Evaluator(checkpoint=path)` writes models to SQLite as it goes, which keeps memory constant. The first Ctrl-C or SIGTERM (e.g. a SLURM time limit) stops at the end of the current step and keeps the checkpoint. `resume=True` continues the run, and `Dataset.extend_run` / `ExperimentJob.extend` continue a finished run with a new budget, threshold or time limit. `Results.from_checkpoint` reads results from a running or crashed run. Approaches can implement a step interface (`start` / `ask` / `tell`) that the framework snapshots between steps; ProGED and EDHiE implement it.
- **Background knowledge.** `BackgroundKnowledge` holds what a task tells an approach besides the data: symbol library, samplers, constant bounds, variable and target descriptions (`VariableInfo`), advisory constraints and a reference grammar. Datasets and evaluators expose it, `describe()` renders it for people and LLM prompts (without the ground truth), and `priors()` lists it as records. Feynman and SRSD datasets describe every variable.
- **Physical units.** `SRToolkit.utils.units` (`u.m / u.s`, `Unit({"m": 1, "s": -1})`), a `UnitRule` for every operator and function, the `ConsistentUnits` constraint, and a rewritten, sound `DimensionalConsistency` grammar constraint.
- **Expression constraints.** `MaxConstants`, `MaxTokens`, `MaxTreeDepth`, `MaxTreeSize`, `RequiredVariables`, `MaxSymbolCount`, `NoNesting`, `OutputBounds` and `ConsistentUnits`, checked before scoring and/or on the fitted model. Required constraints reject an expression (status `"rejected"`); advisory ones are recorded in `ModelResult.advisory_violations`.
- **Free constants.** A labelled constant (`C_0`, `C_1`, …) is one parameter wherever it appears, and a `Constant` spec gives it a prior, bounds, a starting value or a fixed value. Constant fitting is deterministic per expression and can use several starting points (`estimation={"num_starts": k}`).
- **New simplifier.** `simplify` uses e-graphs (egglog) instead of SymPy, keeps every free constant (the result is the same hypothesis), never makes an expression undefined where it was defined, and has deterministic limits. Created by Martin Perčinić ([mpercinic](https://github.com/mpercinic)) and adapted by Sebastian Mežnar. It comes with constant folding (`fold`) and `canonicalise`, and evaluator settings to apply all three to every scored expression.
- **Sharing.** `share.save(obj, path)` writes a dataset, benchmark or experiment grid into one `.zip` with its config, data and custom code (as bundles), and `share.load(path_or_url)` restores it. It replaces the old `to_archive` / `from_url` / `export` methods.
- **Pluggable rankings.** `RankingFunction` with built-in `RMSERanking` and `BEDRanking`; `Evaluator` and `Dataset` take a built-in name or the import path of a custom ranking. BED can rank against observed targets and is fixed per dataset by default (`ranking_seed`).
- **Held-out data.** Datasets can carry a test set (`test_X` / `test_y`) and extra data (`aux_data`), and the new `HoldoutMetric` augmenter scores results on it.
- **Results of long runs.** `keep_all_models=False` keeps only the top models and a `RunSummary`. Results record the evaluation trace (`best_so_far()`, `calls_to_threshold()`, `best_error_within()`, `pareto_front()`), why the run stopped (`stop_reason`), what was skipped (`skips`), its limits and its wall time.
- **Lighter and wider.** Python 3.14 wheels (3.10–3.14). `import SRToolkit` no longer imports PyTorch (memory from about 770 MB to 150 MB). SymPy and `editdistance` are no longer dependencies. Installing from source without a C compiler falls back to the pure-Python evaluator.

#### Breaking changes
**Renamed**
- Core classes and their modules use CapWords: `SR_approach` → `Approach`, `SR_dataset` → `Dataset`, `SR_benchmark` → `Benchmark`, `SR_evaluator` → `Evaluator`, `SR_results` → `Results`, `SR_callback` / `SRCallbacks` → `Callback`. Parameters follow (`sr_evaluator` → `evaluator`, `sr_approach` → `approach`). There are no aliases; files saved with the old names still load.
- The grammar base class `Constraint` is now `GrammarConstraint`. `Derivation.generate(limit=)` is now `max_steps=`. `tokens_to_tree`'s `sl` is now `symbol_library`. `SymbolLibrary.add_symbol`'s `np_fn` is now `python_str`, and `preamble` is replaced by `modules` (`{"sp": "scipy.special"}`).

**Settings**
- Settings are one `Settings` object with a checked section per component (`evaluator`, `estimation`, `minimize`, `rmse`, `bed`, or a custom ranking's own section) instead of flat keyword arguments: `Evaluator(X, y, method="Nelder-Mead", simplify_expr=True)` becomes `Evaluator(X, y, settings=Settings(minimize={"method": "Nelder-Mead"}, evaluator={"simplify_expr": True}))`. `RankingSettings` and `default_settings()` are removed.
- Facts about the task are named arguments, not settings: `constant_bounds`, `default_constant`, `samplers`, `max_constants`, `max_expr_length`, and on datasets `ranking_resample`. `dataset.settings` replaces `dataset.kwargs`; `ranking_settings()` is removed.
- Removed: `estimation.initialization` (use `num_starts`), the `bed_X` and `domain_bounds` settings (pass points as `X` with `num_points_sampled=-1`, or give samplers). `minimize.method` accepts only methods that work with bounded constants without a Jacobian. A precomputed BED matrix goes in `bed_gt`; `ground_truth` must be an expression.

**Expressions and symbol libraries**
- Public functions take a token list or an `Expression`, not a `Node`: wrap trees with `Expression.from_tree(node, symbol_library)`. Tree leaves and numbers in token lists must be strings. `expr_to_latex(expr)` is removed (`Expression(expr).to_latex()`), and `simplify` returns an `Expression`. `ExpressionConstraint.pre_check` and `RankingFunction.score` receive an `Expression`.
- `Node`'s `left` and `right` are keyword-only: positional children were taken right before left, so `Node("+", a, b)` meant `b + a`.
- Infix `Node.to_list` writes fewer brackets (`X_0 + X_1 + X_2`), so token lists made from trees, simplified expressions and infix `edit_distance` values change.
- `C_<digits>` is one shared parameter; bare `C` is still a new parameter per occurrence.
- A symbol library always has exactly one free constant (`const_symbol="C"` by default; `None` to leave it out); `SymbolLibrary()` now contains `C`. `get(token)` and `sl[token]` replace `get_type`, `get_precedence`, `get_np_fn`, `get_cython_id`, `get_latex_str` and `get_unit_rule`. `num_variables` is private. Saved libraries still load.

**Evaluator and callbacks**
- `evaluate_expr` returns the `ModelResult` (use `.error`), or `None` once evaluation has stopped.
- `Evaluator.models` is a read-only, first-seen-order view instead of a dict, and `total_evaluations` is read-only. Removed: `Evaluator.invalid`, `ranking_function`, `parameter_estimator` (use `status`, `ranking.name`, `ranking.parameter_estimator`), `to_dict` / `from_dict` (serialise the dataset), `ModelStore.invalid_exprs`.
- `should_stop` is read-only; approaches call `stop(reason)`. Callbacks stop a run by returning a reason string (`False` still works). `EarlyStoppingCallback`'s `threshold` and `max_evaluations` default to no limit, since the evaluator enforces the experiment's own. `max_evaluations=0` raises; any negative value means no limit.
- Unknown ranking names raise `ValueError` instead of falling back to RMSE; `build_ranking`'s `fallback` is removed.
- Nothing reseeds NumPy's global random state any more (`Evaluator(seed=...)`, `SampleSource`, `Dataset.resample`, `BEDRanking`, ProGED). Code that relied on it must call `np.random.seed` itself.

**Approaches**
- Hyperparameters are constructor parameters stored on attributes of the same name: `ApproachConfig`, `ProGEDConfig`, `EDHiEConfig`, `Approach.config` and `from_config` are removed, and `Approach.to_dict` / `from_dict` need no code in a custom approach. `Approach.__init__` takes `name`.
- `adapt(X, symbol_library)` is now `adapt(X, background_knowledge, required_constraints)`. `prepare` and `save_adapted_model` are removed, and `save_adapted_state` / `load_adapted_state` must use exactly `path`. Adapted states cached by earlier versions are reused as they are; delete them to re-adapt.
- `check_dependencies` takes import names (`["torch", "pymoo"]`). EDHiE's network classes and training helpers are private.

**Results**
- `EvalResult` stores `all_models`, `trace`, `success_threshold` and `top_k`; `min_error`, `best_expr`, `success`, `num_evaluated` and `evaluation_calls` are derived, read-only properties, and `top_models(k=None)` is a method. Results are saved in format 4; results saved by 1.x cannot be loaded.
- Files written by 2.0 cannot be read by earlier versions (arrays, tuples and non-string dict keys are saved in a new form).
- The `RMSE`, `BED` and `R2` augmenters are removed; use `HoldoutMetric`. `Results.add_results` is private. `EvalResult` and `ModelResult` are imported from `SRToolkit.utils`.

**Datasets, benchmarks and experiments**
- Datasets are saved in format 5. Formats 2–4 still load; format 1 no longer does. `Dataset.symbol_library`, `samplers` (now a tuple), `constant_bounds` and `original_equation` are read-only.
- Removed in favour of `share.save` / `share.load`: `Dataset.to_archive` / `from_archive` / `from_url`, the same on `Benchmark`, `ExperimentGrid.export` / `from_export`, `data_cache.import_archive` and `extract_zip_into_version_dir`. Also removed: `ExperimentGrid.load` (`from_dict` restores adapted states), `ExperimentJob.is_complete` (use `job.status == "done"`), `DataSource.is_volatile`, `data_cache.refresh` (use `Dataset.refresh`), `Benchmark`'s `base_dir`, and the module-level sampling helpers (use the sampler classes).
- `Dataset.evaluate_approach` seeds experiment `i` with `initial_seed + i` (it was `+ i + 1`); use `initial_seed + 1` to reproduce earlier runs.
- `Dataset` validates shapes: `X` must be 2-D with one column per variable and `y` 1-D with one entry per row.

**Grammars and utilities**
- `Grammar.from_symbol_library` no longer takes `start`. `generate_n_expressions`'s `start` defaults to the grammar's own start symbol. `DimensionalConsistency` takes `Unit` objects (`variable_units, target_unit, symbol_library, named_constant_units`); files saved by earlier versions cannot be loaded.
- Regression metrics require `predict(X)` and `y` to be 1-D of length `len(X)` (a `(n, 1)` target was silently broadcast to `(n, n)`). `r2` and `nrmse` with constant targets return finite or infinite values instead of `nan`. `REGRESSION_METRICS` is read-only.
- `enable_bundle_imports` is private (`import SRToolkit` already enables bundle imports).
- SciPy 1.15 or newer is required.
- New dependency `egglog` (for the simplifier). It has no prebuilt package for Python 3.10 and 3.14 on macOS, or Python 3.14 on Windows and ARM Linux; there pip compiles it, which needs Rust ([rustup.rs](https://rustup.rs)).
- Seeded numbers differ slightly from 1.x: constant fits are seeded per expression, BED and generated data use their own random generators, EDHiE's crossover changed, and the Cython extension is built without `-ffast-math`.

#### New features
- **Evaluator:** `get_model(expr)` (look up without using the budget), `check_constraints(expr)`, `stored_tokens(expr)`, `wall_time`, `count_skip(reason)` and the `max_consecutive_skips` setting, `stop_on_signals()` and `step()` for custom loops.
- **Callbacks:** a new `on_skip` event; callbacks can save runtime state (`get_state` / `set_state`), so `TimeLimitCallback` counts time across sessions.
- **Experiment grids:** jobs lock their files so the same job never runs twice; `ExperimentJob.status` and `ExperimentGrid.progress()` show done, running, interrupted and crashed jobs; `run(rerun=True)` / `run_job --rerun`; `ExperimentGrid(snapshot_interval=...)`.
- **Datasets:** `Dataset.adapt_or_load`, samplers given as a `{token: sampler}` mapping, `original_equation` derived from the variable names (e.g. `F = m*a`), sampler and constraint descriptions (`describe()`, `summary()`).
- **Approaches:** ProGED and EDHiE take `name` (several variants in one grid), sample from the dataset's reference grammar, and skip already evaluated or rejected candidates without using budget. EDHiE adds `training_seed`, `max_expression_length` and `max_training_skips`.
- **Grammars:** `ExpansionContext.siblings`, `Grammar.unknown_tokens`, `DerivationError`, and `C_0`, `C_1`, … terminals for shared constants.
- **Utilities:** the `rmse` regression metric, public `to_json_safe` / `from_json_safe` for custom `to_dict` methods, `bundle.install(yes=True)`, `CYTHON_AVAILABLE` and `SRTOOLKIT_REQUIRE_CYTHON=1`, `ModelStore.closed`, `Results` iterable directly, and `from SRToolkit import *` works.

#### Improvements
- **Speed:** the `"stack"` backend has no depth limit, runs custom symbols about 6x faster on large data, and halves constant-fitting time on 100,000 rows. With `simplify_expr`, repeated inputs hit a cache (about 1 µs instead of tens of ms). `simplify` caps rule matches per step (`match_limit`), so no input uses gigabytes of memory.
- **Consistent backends:** `stack`, `stack_py` and `codegen` take inputs alike and give the same values, including for negative literals, integer `X` and overflow, without NumPy warnings.
- **Exact saving:** results and configs round-trip exactly (array dtype and shape, tuples, non-string dict keys, numpy scalars); unsaveable values are reported from `to_dict` with their location. `Results.save` and adapted states are written atomically.
- **Generated data:** rows whose ground truth is not finite are redrawn (SRSD data version 1.0.3 regenerates `II.24.17`, `Bonus 4` and `Bonus 7`). The data cache's change check also covers the ground truth.
- **Input validation:** across the toolkit, invalid arguments now raise `TypeError` or `ValueError` naming the parameter at construction time, instead of a bare `Exception`, `KeyError`, `AttributeError`, or a failure later in the run. This covers datasets, benchmarks, samplers, symbol libraries, grammars, constraints, callbacks, settings, approaches, bundles and saved files.

#### Bug fixes
- **Compilation:** compiled expressions no longer crash or read memory they don't own (deep nesting, too few constants or columns, a short `y`); they raise `ValueError` instead of returning garbage.
- **Simplification:** `simplify` could make an expression undefined where it was defined (`a/(b/c)` was rewritten both ways). An egglog panic no longer crashes a run, and `simplify` warns in a forked process where egglog can hang.
- **BED:** wrong values for behaviour matrices of different widths and for mixed `nan` / `inf` points; infinite outputs are now dropped point by point like `nan`.
- **Datasets:** resampled datasets silently reloaded their original data when saved; custom `constant_bounds` scored every constant as NaN after a JSON round trip; `refresh()` skipped test and aux data; SRSD Bonus 6 used `epsilon` for `epsilon**2`; `SRSD_Feynman(seed=...)` was ignored; `Benchmark.create_dataset` leaked changes into the benchmark.
- **Approaches:** ProGED ended the run on an unparsable sample; EDHiE could decode trees of a million nodes, loaded weights files with code execution enabled, and gave unreproducible seeded runs; a reused approach kept the first dataset's grammar or model.
- **Grammars:** `from_symbol_library` grammars could emit tokens that parse to a different expression (`a + b ^2` for `(a + b)^2`); scoped grammar constraints lost their scope when saved; `MaxOccurrences` could be exceeded; weight-0 rules raised `ZeroDivisionError`.
- **Constant fitting:** COBYLA could return constants outside their bounds; `HoldoutMetric` and the evaluator applied a hidden limit of 8 constants.
- **Results and callbacks:** `for result in results:` ended with an `AssertionError` (#5); augmenters with `scope="all"` ran twice; `register_callbacks` with a `CallbackDispatcher` raised `NameError` or dropped callbacks; `ProgressBarCallback` and `LoggingCallback` misbehaved for unbounded runs and failed locks.
- **Units and symbols:** `SymbolLibrary` dropped unknown names silently (#7) and failed in nested or threaded `with` blocks; LaTeX of tokens with `_` was invalid, and a unary minus as a right operand was not bracketed.
- **Docs:** fixed examples in the guides and README (#4, #5).

### SymbolicRegressionToolkit-1.6.0 (2026-06-23)
- New backends for expression evaluations (about 1.5x speedup for parameter estimation)
- SymbolLibrary can now be as a global default or used with the ContextManager (with SymbolLibrary()...:)
- Added grammars (CFG, PCFG) and the ability to add constraints to them.
- Added a TimeLimitCallback
- Added wallclock time to experiment
- Added some default constraints that work as built-ins and reference implementations
- Added guides to the documentation
- Added some tests
- Reworked how sharing code/benchmark works:
  - Code is shared through bundles, which can be installed and are directly usable after
  - Datasets/benchmarks are versioned and can be shared via .zip files, of through configs implementing DataSources
  - Configs should be shared directly and should be run through pack, so they are directly usable
  - ExperimentGrid can now be exported together with all the bundles and data it needs. Custom code is shipped only via re-packed installed bundles or explicit `.srtk` files passed to `export(additional_bundles=...)` (no more guessing a bundle from a loose source file); uncovered classes warn, or raise with `export(strict=True)`

### SymbolicRegressionToolkit-1.5.0 (2026-04-14)
- Reworked how SR_results and ResultAugmenters work
- Improved documentation
- Fixed some bugs
- Made the interface more consistent and easier to use
- Two instances of SR_benchmarks are now in separate files and allow resampling of data
- All (or at least all relevant) classes can now be saved and loaded/transformed into and from a dictionary
- Added some tests (a lot more to go)
- Added new examples

**New Features:**

- Added a base class for approaches and implemented ProGED and EDHiE
- Added a way to run generate and run experiments easily
- Added the callback system to allow custom events during experiments


### SymbolicRegressionToolkit-1.4.0 (2025-10-28)

- Updated documentation
- Rewrote the SR_dataset and SR_benchmark classes
- New readme and logo

**New Features:**

- Added ResultAugmenter to augment result of evaluation with additional measures, simplification of best expressions, etc.
- Added distance measures
- Added BED as a possible ranking measure for evaluation


### SymbolicRegressionToolkit-1.3.2 (2025-07-07)

- Updated documentation

**New Feature:**

- Added a way to generate expressions
- Expression simplification now more or less works

**Bug Fixes:**

- Feynman dataset and Nguyen datasets are now almost done
- Small fixes to different functionalities


### SymbolicRegressionToolkit-1.2.6 (2025-04-26)

- Updated documentation
- Added the change log

**New Features:**

- Expressions can now be transformed into latex code
- Added Dataset and benchmark objects that create evaluators for Symbolic Regression models
- Added modified versions of feynman and nguyen benchmarks

**Bug Fixes:**

- Fixed expressions with constants only evaluating to one value instead of an array


### SymbolicRegressionToolkit-1.1.0 (2024-12-10)

- Project restructure

**New Features:**

- Added documentation
- Expanded upon examples

### SymbolicRegressionToolkit-1.0.0 (2024-12-06)

- Initial release
- Expression compilation
- Parameter estimation
- Model evaluation
- Examples for parameter estimation and performance evaluation
