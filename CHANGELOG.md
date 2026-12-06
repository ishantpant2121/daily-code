## Unreleased\n\n- Added configurable, exact-match missing-value markers to streaming row validation, consistently applying nullability and skipping uniqueness and value comparisons for missing tokens.

- Add declarative cross-column numeric comparisons to streaming CSV quality contracts, with finite Decimal arithmetic, explicit missing-value handling, validation, tests, documentation, and an example.

- Add composite-key uniqueness checks to streaming row-level CSV quality contracts, with explicit incomplete-key handling and bounded findings.

- Add streaming row-level CSV quality validation for allowed values, full-match patterns, uniqueness, decimal numeric bounds, nullability, missing/extra columns, and bounded diagnostics; include tests, documentation, and an example.

- Reject invalid CSV quality-contract null fractions consistently, including arbitrarily large integers and non-finite floats, without leaking numeric-conversion overflow errors.

- Add declarative CSV quality contracts for required/extra columns, ordering, row counts, inferred types, null rates, numeric bounds, and existing structural diagnostics; include tests, documentation, and an example.

- Add versioned SHA-256 fingerprints for ordered CSV column names and inferred types, excluding row-level data and profiling metadata.

- Add prediction-interval diagnostics for empirical coverage, interval width, Winkler score, and descriptive cohort summaries.
- Stabilize mean and median interval-width aggregation when large finite widths would overflow intermediate sums.

# Changelog

## Unreleased
- Extend permutation importance to built-in regression scorers and bounded evaluation subsets; report the number of rows used and keep the same sampled rows for baseline and shuffled scores.

- Upgrade GitHub Actions checkout and Python setup steps to Node 24-compatible v7 releases after the runner's Node 20 deprecation warning.

- Preserve validated explicit fold assignments when grid or randomized search receives a one-shot iterator, allowing safe repeated fits without exhausting the CV generator.

- Added reusable explicit cross-validation folds and PredefinedSplit support across scoring, cross-validation, learning/validation curves, and grid/randomized search, with validation of fold indices and prediction coverage.

- Added split conformal regression intervals with finite-sample rank correction, coverage/width helpers, validation and numeric-edge tests, documentation, and a runnable example.

- Publish hyperparameter-search results only after the selected estimator's full-data refit succeeds; keep failed attempts unfitted and free of partial or stale result attributes.


- Added paired bootstrap confidence intervals and paired prediction-swap permutation tests for fixed model predictions, with built-in and custom scorers, tests, docs, and a runnable example.

- Added top-k accuracy, F-beta, per-class classification reports, weighted Cohen kappa, multilabel confusion matrices and Hamming loss, plus macro/weighted/micro multiclass ROC AUC and average precision with regression tests and an executable example.


- Added tie-preserving quantile calibration bins, multiclass top-label and classwise reliability curves, ECE/MCE/RMSCE summaries, and multiclass Brier/log losses with regression tests and a runnable GaussianNB example.


- Hardened regression metrics against intermediate overflow and underflow for large or tiny finite values; added focused numerical regression coverage and documentation.

- Added built-in R-squared and negative regression-error scorers to cross-validation and hyperparameter search.
- Added random-forest regression prediction quantiles and tree-to-tree standard-deviation diagnostics, with explicit documentation that these are disagreement measures rather than calibrated intervals.

- Added a dependency-free squared-error GradientBoostingRegressor with staged predictions, reproducible stochastic subsampling, feature importances, tests, documentation, and an executable example.

- Added dependency-free DecisionTreeRegressor and RandomForestRegressor implementations with squared-error splits, reproducible bootstrap sampling, feature importances, out-of-bag R-squared diagnostics, tests, documentation, and a runnable example.

- Raise OverflowError when minimum-spanning-tree totals exceed the finite floating-point range.

- Raise OverflowError when shortest-path algorithms encounter accumulated costs outside the finite floating-point range.

- Added optional RandomForestClassifier out-of-bag probabilities, vote counts, accuracy and coverage estimates, plus bootstrap-sample diagnostics, per-tree leaf assignments, log probabilities, hard-vote counts, and per-tree feature-importance variability with regression tests and runnable examples.

- Added a dependency-free RandomForestClassifier with bootstrap sampling, per-node random feature selection, class-aligned probabilities, and averaged feature importances.
- Added configurable per-node feature sampling and reproducible random states to DecisionTreeClassifier.

- Prevented k-means++ from selecting zero-weight samples when the random threshold is zero, with a safe positive-weight fallback.

- Standardized KMeans distance-overflow errors and handled initialization-weight summation overflow explicitly.

- Added configurable per-column example limits to the CSV profiling API and CLI, including a zero-example mode.
- Avoided full Cartesian-product materialization during randomized parameter sampling and added direct indexed grid access.
- Added chronological, group-aware, repeated, stratified-shuffle, and leave-one-out validation splitters.
- Added silhouette, adjusted Rand, and Davies-Bouldin clustering metrics.
- Added permutation feature importance, learning/validation curves, and bootstrap score intervals.
- Added binary reliability curves, expected calibration error, and maximum calibration error.

- Added focused examples, usage guides, and regression/integration coverage for advanced evaluation tools.

- Synchronized the CLI and built distribution version through the package version source.

- Added timed cross-validation diagnostics and out-of-fold prediction helpers.
- Added deterministic finite parameter grids, sampling, exhaustive and randomized search.
- Added weighted hard/soft voting ensembles with estimator cloning and class alignment.
- Added regression coverage and package installation for the new model-selection utilities.

- Added mean, median, most-frequent, and constant feature imputation with empty-column policies.
- Added leakage-safe transformer and estimator pipelines.
- Added deterministic CART decision-tree classification with Gini/entropy criteria and feature importances.
- Added reproducible cross-validation scoring with optional stratification and fresh estimator copies.
- Added finite-weight validation for Dijkstra and minimum-spanning-tree inputs.
- Added Bellman-Ford, Floyd-Warshall, and iterative strongly connected components.
- Added stratified train/test and K-fold splitting utilities.
- Added multiclass confusion matrices and tie-aware ROC AUC scoring.
- Added a dependency-free K-nearest-neighbors classifier.
- Added RobustScaler and polynomial feature expansion.
- Added interpolated quantile statistics and overflow-safe even-sized medians.
- Added collision-verified Rabin-Karp matching and LCS sequence reconstruction.
- Added generator support to counting sort and strict quickselect index validation.
- Added finite-real validation and overflow checks to matrix multiplication.
- Tightened CSV profiler validation for option types, delimiters, encodings, and missing markers.
- Added balanced accuracy, multiclass Matthews correlation, ROC and precision-recall curves, average precision, Brier score, and binary log loss.
- Added median absolute error, maximum error, explained variance, and squared logarithmic regression errors.
- Added variance-threshold selection, one-hot encoding, and reversible label encoding.
- Added binary logistic regression, Gaussian Naive Bayes, and K-nearest-neighbors regression.
- Added dependency-free PCA with a Jacobi symmetric eigensolver and k-means clustering with k-means++ initialization.
- Normalized oversized numeric conversion errors across preprocessing, regression, and nearest-neighbor inputs.
- Expanded installed-package smoke tests for the new machine-learning modules.
- Expanded regression tests for edge cases, invalid inputs, and iterable behavior.

## 0.1.0 — 2026-11-04

- Added a standard-library CSV profiler with delimiter detection, type inference,
  missing/distinct counts, numeric ranges, and bounded structural diagnostics.
- Added text and JSON command-line reports plus strict-mode exit status.
- Added DSA regression coverage and cycle-safe linked-list conversion.
- Added package metadata, usage documentation, contribution guidance, and CI.
