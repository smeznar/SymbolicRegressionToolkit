# SRToolkit.dataset.sampling

Tests: `tests/test_sampling.py`

Not tested anywhere, on purpose: the exact wording of error messages (tests match the argument name or
key words), `ppf` outside `[0, 1)`, a negative or non-integer `sample_size` (left to NumPy), and number
formatting in `describe`. The private helpers `_sample_inputs` and `_sample_finite` are tested through
`Dataset` (`tests/test_dataset.py`).

## Sampler, Sampler.__eq__, Sampler.__hash__

**Behaviour**
- Equal to_dict means equal and the same hash, for built-ins and custom. → `equal_dicts_mean_equal_and_same_hash`
- Other bound, mirror, class or custom parameter means unequal. → `different_dicts_mean_unequal`

**Edge cases**
- 0 and 0.0 bounds give equal samplers. → `equal_dicts_mean_equal_and_same_hash[int-vs-float-bounds]`
- A custom to_dict holding a list still hashes. → `equal_dicts_mean_equal_and_same_hash[custom-unhashable-param]`
- A non-sampler with the same fields is unequal. → `different_dicts_mean_unequal[not-a-sampler]`

## Sampler.__call__, LogUniformSampling.__call__, UniformSampling.__call__, IntegerUniformSampling.__call__

**Behaviour**
- Shape (n,); same seed same draws, other seed other draws. → `call_reproducible_with_rng`
- rng=None draws from NumPy's global state, also when mirrored. → `call_without_rng_uses_global_state`
- Uniform: draws in [min, max], uniform (KS). → `uniform_draws_uniform_on_interval`
- Log: log10(abs(x)) uniform; negative bounds give negative draws. → `log_draws_log_uniform`
- Integer: both bounds drawn, each value equally likely (chi-square). → `integer_draws_each_value_uniformly`
- mirror: each half with probability ½, the magnitudes as unmirrored. → `uniform_mirror_draws_both_halves`, `log_mirror_draws_both_halves`, `integer_mirror_draws_both_ranges`

**Guarantees**
- A given rng leaves NumPy's global random state untouched. → `call_reproducible_with_rng`

**Edge cases**
- sample_size 0 and 1 give shapes (0,) and (1,). → `call_zero_and_one_samples`
- min_value == max_value always draws the bound. → `degenerate_interval_is_constant`
- UniformSampling(0, b, mirror=True) is uniform on [-b, b]. → `uniform_mirror_from_zero_is_symmetric_interval`
- Integer mirror never draws 0. → `integer_mirror_draws_both_ranges`

## Sampler.ppf, LogUniformSampling.ppf, UniformSampling.ppf, IntegerUniformSampling.ppf

**Behaviour**
- Uniform: min + u (max - min); mirrored, the monotone inverse CDF. → `uniform_ppf_values`
- Log: monotone inverse CDF, for positive, below-one and negative bounds. → `log_ppf_values`
- Integer: floor(min + u (max - min + 1)) as int64; mirrored, monotone. → `integer_ppf_values`
- The shape of u is kept. → `ppf_keeps_shape`

**Guarantees**
- ppf of uniform u is distributed like __call__ (two-sample KS). → `ppf_of_uniform_u_matches_call`

**Edge cases**
- Integer: the largest u below 1 gives max_value, never more. → `integer_ppf_just_below_one_stays_in_range`

**Raises**
- NotImplementedError: the base ppf, naming the class. → `default_ppf_raises`

**Regressions**
- Mirrored integer ppf skipped -1 and drew -4 twice on u = i/8. → `integer_mirror_ppf_grid_hits_each_value_once`

## Sampler.to_dict, LogUniformSampling.to_dict, UniformSampling.to_dict, IntegerUniformSampling.to_dict

**Behaviour**
- The own class path under "sampler_class", plus all parameters. → `builtin_to_dict_lists_parameters`

**Regressions**
- A built-in's subclass was saved, loaded and compared as its parent. → `builtin_subclass_round_trips_as_itself`

## Sampler.from_dict, LogUniformSampling.from_dict, UniformSampling.from_dict, IntegerUniformSampling.from_dict

**Behaviour**
- Rebuilds an equal sampler of the same class, through JSON. → `from_dict_round_trips_through_json`

**Raises**
- ImportError: an unimportable sampler_class. → `from_dict_invalid_raises[unimportable]`
- TypeError: a class that is not a Sampler. → `from_dict_invalid_raises[not-a-sampler]`
- NotImplementedError: a custom subclass without from_dict. → `from_dict_invalid_raises[subclass-without-from-dict]`
- KeyError: no "sampler_class" (detail). → `from_dict_invalid_raises[no-sampler-class]`
- KeyError: a built-in dict without "mirror" (decided: mirror required). → `builtin_from_dict_requires_mirror`

## Sampler.describe, LogUniformSampling.describe, UniformSampling.describe, IntegerUniformSampling.describe

**Behaviour**
- Default: ClassName(key=value, ...) from to_dict, without sampler_class. → `default_describe_lists_to_dict_params`
- Uniform: "uniform on <intervals>". → `uniform_describe`
- Log: "log-uniform on <intervals>". → `log_describe`
- Integer: "integers from <a> to <b>, uniform". → `integer_describe`

**Edge cases**
- A mirrored interval from 0 is one interval, "[-5, 5]". → `uniform_describe[mirror-from-zero]`

## LogUniformSampling, UniformSampling, IntegerUniformSampling

**Behaviour**
- Integral bounds (2.0, np.int64) are accepted and stored as int. → `integer_bounds_stored_as_int`

**Raises**
- ValueError: min_value > max_value, naming it. → `uniform_invalid_raises[min-above-max]`, `log_invalid_raises[min-above-max]`, `integer_invalid_raises[min-above-max]`
- ValueError: mirror with negative (integer: < 1) min_value. → `uniform_invalid_raises[mirror-negative-min]`, `log_invalid_raises[mirror-negative]`, `integer_invalid_raises[mirror-from-zero]`, `integer_invalid_raises[mirror-negative-min]`
- ValueError: log bounds zero or of different signs. → `log_invalid_raises[zero-min]`, `log_invalid_raises[zero-max]`, `log_invalid_raises[signs-differ]`

**Regressions**
- inf / nan bounds were accepted (int(inf) raised OverflowError). → `non_finite_bound_raises`
- Non-integral integer bounds were silently truncated by int(). → `integer_non_integral_bound_raises`
- The min > max message gave max_value + 1 instead of max_value. → `integer_invalid_raises[min-above-max]`
