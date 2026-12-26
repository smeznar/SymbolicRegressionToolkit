# SRToolkit.approaches.ProGED

Tests: `tests/approaches/test_ProGED.py`

`run` is `Approach.run` (tests in `tests/approaches/test_approach.py`); the ProGED run-level behaviour
(stop reasons, resume) is tested here under `ProGED.ask`.

## ProGED

**Behaviour**
- The grammar argument (Grammar, string, SymbolLibrary or None) is stored as a Grammar, or None. → `constructor_converts_grammar_argument`
- The name is "ProGED" unless given. → `constructor_stores_name`
- The skip options of 2.0, given by position, raise. → `name_is_keyword_only`

**Raises**
- TypeError for another grammar type, naming the valid types and the one received. → `constructor_rejects_unsupported_grammar_type`
- ValueError for a grammar string that is not a grammar. → `constructor_rejects_invalid_grammar_string`

**Not tested, on purpose**
- A passed Grammar is kept by reference (decided: not enforced).

## ProGED.adaptation_scope

**Behaviour**
- "never" with a constructor grammar and constrained_sampling=False, else "experiment". → `adaptation_scope_depends_on_grammar_and_guiding`

## ProGED.adapt

**Behaviour**
- Samples from the reference grammar, else the generic library grammar. → `adapt_samples_like_the_sampling_grammar`
- adapt adds the required constraints to a copy of the grammar (decided); their effect is tested under `ProGED.ask`. → `each_run_follows_its_own_constraints`
- A grammar that does not fit (incomplete rule, unknown terminal) warns once and samples unguided. → `grammar_that_does_not_fit_warns_once`

**Guarantees**
- A reused instance samples the grammar of the latest task. → `adapt_rechooses_grammar_per_task`

**Edge cases**
- adapt keeps the constructor's grammar, whatever the reference grammar (decided). → `adapt_keeps_constructor_grammar`
- Advisory constraints do not shape the grammar (decided). → `adapt_samples_like_the_sampling_grammar`

**Regressions**
- adapt deep-copied the grammar, so a constraint holding e.g. a lock raised TypeError. → `adapt_accepts_a_grammar_constraint_that_cannot_be_copied`
- adapt stored the chosen grammar, so the scope became "never" on a reused instance. → `adapt_rechooses_grammar_per_task`, `adapt_samples_like_the_sampling_grammar`

**Not tested, on purpose**
- The line the warning points at (`stacklevel`; two surviving mutants).

## ProGED.start

**Behaviour**
- Same seed, same samples; another seed differs. → `same_seed_gives_same_samples`
- A seed sets NumPy's global state; None leaves it. → `start_seeds_global_numpy_state`

**Raises**
- RuntimeError mentioning adapt when there is no grammar. → `start_without_grammar_or_adapt_raises`

**Regressions**
- seed=None reseeded NumPy from entropy. → `start_seeds_global_numpy_state[none]`

**Not tested, on purpose**
- The RuntimeError wording beyond "adapt" (decided).

## ProGED.ask

**Behaviour**
- One unskipped Candidate per call, no budget spent. → `ask_proposes_one_unskipped_sample`
- A repeat is skip "evaluated"; ask does not count skips. → `ask_marks_repeat`
- A constraint breaker is skip "rejected". → `ask_marks_constraint_breaker`
- Required constraints exclude rules, advisory ones do not; False switches it off. → `required_constraints_guide_sampling`
- A constraint without a partial_check only rejects finished samples; the others still guide. → `constraint_without_partial_check_only_rejects`
- A constraint with only a post-check neither guides nor skips. → `post_check_constraint_does_not_guide`
- The grammar's own constraints hold next to the task's. → `grammar_constraints_also_apply_when_guided`
- With canonicalise_constants, labels-only differences repeat. → `ask_repeat_up_to_constant_labels`
- More than 1000 rule applications, or no allowed rule, proposes None. → `ask_failed_derivation_is_none`
- Samples follow the rule weights. → `ask_samples_follow_rule_weights`
- Limits on generated and steps count repeats; else a repeating grammar ends on the skip limit. → `repeating_grammar_run_stop_reason`
- Constraint breakers are never evaluated; guided, a dead end is a failed derivation. → `rejected_samples_are_never_evaluated`
- A grammar that never yields ends on max_consecutive_skips. → `grammar_that_never_yields_stops_on_skip_limit`
- A stopped run resumed equals a straight run, also guided and among skips. → `resume_equals_straight_run`

**Guarantees**
- Sampling is guided by default; each run follows its own constraints, and the given grammar is not changed. → `each_run_follows_its_own_constraints`
- With constrained_sampling=False, a proposed then evaluated sample is parsed once (decided: not when guided). → `a_proposed_and_evaluated_sample_is_parsed_once`

**Edge cases**
- A repeat that breaks a constraint is "evaluated" (decided). → `ask_evaluated_repeat_that_breaks_constraint_is_evaluated_skip`
- A dead end is one None, not redrawn (decided). → `ask_failed_derivation_is_not_redrawn`
- An unparseable sample is evaluated once as "invalid", then a repeat (decided). → `unparseable_sample_is_evaluated_as_invalid`

**Raises**
- An exception from a guiding constraint's check propagates (decided). → `exception_in_a_guiding_check_propagates`

**Regressions**
- An unparseable sample raised ExpressionParseError. → `unparseable_sample_is_evaluated_as_invalid`
- Samples over 50 tokens were silently redrawn, guided or not. → `ask_proposes_long_samples`
- A run of failed derivations raised a bare Exception after 100 tries. → `grammar_that_never_yields_stops_on_skip_limit`, `ask_failed_derivation_is_not_redrawn`

**Not tested, on purpose**
- The `assert` in ask (decided: mypy narrowing).
- Fresh-process resume (decided: covered by `resume_equals_straight_run` and the EDHiE fresh-process test).
- start and ask without adapt: a constructor grammar is then sampled unguided, or as adapted to the last task (decided, documented).
- Guiding can leave out valid expressions with a grammar that writes no brackets (documented; a limit of expression constraints in grammars).
- Exact skip counting (covered: evaluator step loop tests).
- The allowed rules share the weight of the excluded ones (covered: `sample_follows_weights_of_allowed_rules` in the Derivation tests).
- More distinct valid samples, and the time per guided sample (wording).
- The warning also appears without own constraints, since MaxConstants(8) is a default (covered: `unparseable_sample_is_evaluated_as_invalid`).

## ProGED.from_dict

**Behaviour**
- to_dict then from_dict (also via Approach.from_dict on JSON) keeps grammar, constrained_sampling and name; input not mutated. → `from_dict_round_trip_keeps_settings`
- The skip options of 2.0 are ignored without a warning (decided). → `from_dict_ignores_the_skip_options_of_2_0`

**Edge cases**
- A grammar of None or a missing key gives the defaults; old configs load guided (decided). → `from_dict_accepts_missing_or_none_grammar`
