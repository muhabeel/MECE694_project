# Smoke-test results (2026-11-05)

These are pipeline checks, not experimental results. Do not report these numbers.

- NSGA-II (`run_nsga2.py`): subjects 1-6, pop 12, gen 3, seed 0, outliers none;
  every classifier (lda, mlp, svm, rbf) on both datasets.
- Benchmark (`benchmark_classifiers.py`): selectors lda + svm, all four classifiers,
  on the runs above (6 subjects, 3 outer folds of 2 held-out subjects).
- Outlier comparison (`compare_outliers.py`): MATB only, subjects 1-3, 2 seeds,
  pop 12, gen 3, classifier svm.

Full runs will overwrite these folders.
