# SRToolkit.dataset.nguyen

Tests: `tests/test_catalogues.py` (shared by the three catalogues; each map lists its own cases)

Not tested here, on purpose: cached data winning over changed constructor arguments (data cache
behaviour, tested in tests/test_data_cache.py), downloading the archive (network), and each entry's
description and variable names (data).

## Nguyen

**Behaviour**
- 10 entries, at most 2 variables; each ground truth uses only its library's variables; every entry's seed is the constructor's. → `catalogue_integrity[Nguyen]`
- Every entry samples 20 training and 2000 test rows with a finite ground truth, without a download. → `every_dataset_builds_from_samplers[Nguyen]`
- Data is downloaded first, then sampled with the constructor's n_samples and seed; force_generate only samples. The test split has its own archive and a distant seed. → `builtin_benchmarks_use_fallback_source[Nguyen]`
- On the shipped training and test data, every ground truth is below its success threshold; no test row is a training row. → `ground_truth_fits_shipped_data[Nguyen]`

**Regressions**
- NG-7 uses the natural logarithm, in the ground truth and the shipped data. → `nguyen_7_uses_the_natural_logarithm`

## Tests of the other catalogues (listed so every test in the shared file is referenced)

- Feynman entries score as recorded (see the Feynman map). → `builtin_scores_unchanged`
- SRSD Bonus 6 squares epsilon (see the SRSD map). → `srsd_bonus_6_squares_epsilon`
- Feynman datasets share one library (see the Feynman map). → `feynman_datasets_share_one_library`
- SRSD datasets share one library (see the SRSD map). → `srsd_datasets_share_one_library`
- The hardest SRSD equations are solvable (see the SRSD map). → `srsd_hardest_equations_are_solvable`
- SRSD thresholds follow the scale of y (see the SRSD map). → `srsd_success_thresholds_follow_the_scale_of_y`
