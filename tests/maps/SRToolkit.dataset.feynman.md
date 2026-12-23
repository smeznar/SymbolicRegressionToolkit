# SRToolkit.dataset.feynman

Tests: `tests/test_catalogues.py` (shared by the three catalogues; each map lists its own cases)

Not tested here, on purpose: cached data winning over changed constructor arguments (data cache
behaviour, tested in tests/test_data_cache.py), downloading the archive (network), and each entry's
description and variable names (data).

## Feynman

**Behaviour**
- 100 entries, at most 9 variables; each ground truth uses only its library's variables; every entry's seed is the constructor's. → `catalogue_integrity[Feynman]`
- Every entry samples 20 rows with a finite ground truth, without a download. → `every_dataset_builds_from_samplers[Feynman]`
- Data is downloaded first, then sampled with the constructor's n_samples and seed; force_generate only samples. → `builtin_benchmarks_use_fallback_source[Feynman]`

**Regressions**
- I.12.1 and I.16.6 score and constrain as recorded (format 6 entries). → `builtin_scores_unchanged`

## Regressions of the other catalogues (listed so every test in the shared file is referenced)

- SRSD Bonus 6 squares epsilon (see the SRSD map). → `srsd_bonus_6_squares_epsilon`
