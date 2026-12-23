# SRToolkit.dataset.srsd_feynman

Tests: `tests/test_catalogues.py` (shared by the three catalogues; each map lists its own cases)

Not tested here, on purpose: cached data winning over changed constructor arguments (data cache
behaviour, tested in tests/test_data_cache.py), downloading the archive (network), and each entry's
description and variable names (data). Also that success says little on the 14 datasets listed in the docs.

## SRSD_Feynman

**Behaviour**
- 120 entries, at most 8 variables; each ground truth uses only its library's variables; every entry's seed is the constructor's. → `catalogue_integrity[SRSD]`
- Every entry samples 20 training and 2000 test rows with a finite ground truth, without a download. → `every_dataset_builds_from_samplers[SRSD]`
- Data is downloaded first, then sampled with the constructor's n_samples and seed; force_generate only samples. The test split has its own archive and a distant seed. → `builtin_benchmarks_use_fallback_source[SRSD]`
- On the shipped training and test data, every ground truth is below its success threshold; no test row is a training row (except III.12.43, with 99 possible inputs). → `ground_truth_fits_shipped_data[SRSD]`
- Each success threshold is 1e-10 * std(y) of the shipped data, except for the six listed datasets. → `srsd_success_thresholds_follow_the_scale_of_y`
- All datasets offer the same symbols (`1`, `pi`, `C`; no `tan`, `arcsin`), described physical constants and constants within [-10, 10]. → `srsd_datasets_share_one_library`
- The equations that need the added symbols or wider constants reach their threshold when fitted. → `srsd_hardest_equations_are_solvable`

**Regressions**
- SRSD Bonus 6 squares epsilon. → `srsd_bonus_6_squares_epsilon`

## Tests of the other catalogues (listed so every test in the shared file is referenced)

- Feynman entries score as recorded (see the Feynman map). → `builtin_scores_unchanged`
- Feynman datasets share one library (see the Feynman map). → `feynman_datasets_share_one_library`
- Nguyen NG-7 uses the natural logarithm (see the Nguyen map). → `nguyen_7_uses_the_natural_logarithm`
