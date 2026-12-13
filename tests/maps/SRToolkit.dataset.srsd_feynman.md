# SRToolkit.dataset.srsd_feynman

Tests: `tests/test_catalogues.py` (shared by the three catalogues; each map lists its own cases)

Not tested here, on purpose: cached data winning over changed constructor arguments (data cache
behaviour, tested in tests/test_data_cache.py), downloading the archive (network), and each entry's
description and variable names (data).

## SRSD_Feynman

**Behaviour**
- 120 entries, at most 8 variables; each ground truth uses only its library's variables; every entry's seed is the constructor's. → `catalogue_integrity[SRSD]`
- Every entry samples 20 rows with a finite ground truth, without a download. → `every_dataset_builds_from_samplers[SRSD]`
- Data is downloaded first, then sampled with the constructor's n_samples and seed; force_generate only samples. → `builtin_benchmarks_use_fallback_source[SRSD]`

**Regressions**
- SRSD Bonus 6 squares epsilon. → `srsd_bonus_6_squares_epsilon`

## Regressions of the other catalogues (listed so every test in the shared file is referenced)

- Feynman entries score as recorded (see the Feynman map). → `builtin_scores_unchanged`
