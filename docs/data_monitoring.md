# Data monitoring and analytics toolkit

The modules are dependency-free, built for finite in-memory Python records and
iterables. They are descriptive utilities, not statistical significance tests.
Run the integration example with `python -m examples.monitoring_workflow`.

## Distribution drift

- `ks_distance`: maximum empirical CDF difference, not a p-value.
- `wasserstein_distance`: numeric distance in original units.
- `categorical_total_variation`: half the L1 frequency distance.
- `categorical_js_divergence`: symmetric base-2 divergence.
- `fixed_histogram`: bins with shared cut points and unbounded tails.
- `population_stability_index`: binned PSI with positive additive pseudocount.
- `quantile_shifts`: signed observed minus reference quantile differences.
- `missing_rate` and `missing_rate_shift`: None and real NaN only.

Compare like-for-like cohorts, keep histogram boundaries fixed across windows,
and establish alert thresholds using relevant operational baselines. Do not
interpret drift metrics as evidence of causation or model degradation by themselves.

## Time series

`lagged_samples` returns chronological feature windows and future targets;
split by time before fitting transformations to avoid leakage.
`seasonal_naive_forecast` repeats the last full cycle.
`rolling_mean`, `rolling_variance` and `exponential_moving_average` smooth
historical data. Rolling variance supports sample and population normalization.
`autocorrelation` uses the full-series mean; constant series are undefined.
`mean_absolute_scaled_error` uses a seasonal-naive baseline fitted to history.

## Tabular operations

`group_numeric_summary` returns count, sum, mean and bounds by composite keys.
`join_rows` performs inner, left and full joins, yielding pairs instead of silently
overwriting fields. Duplicate keys expand; None is a regular Python key value.
`contingency_counts` returns a dense cross-tab with tuple labels in encounter order.
`deduplicate_rows` keeps the first or last row for each key.
`grouped_lag` and `grouped_rolling_mean` keep independent chronological histories.
`grouped_top_k` retains bounded heap state per group; ties prefer earlier rows.

## Algorithms and evaluation

- `graphs.undirected_cuts`, `eulerian_trail`, `dag_longest_path`: iterative
  multigraph low-link analysis, Eulerian walks, and DAG path reconstruction.
- `range_queries.fenwick.FrequencyFenwick`: rank selection over mutable counts.
- `union_find.RollbackDisjointSet`: reversible connectivity using stack snapshots.
- `heaps.smallest_covering_range`: narrowest covering range over sorted streams.
- `string_algorithms.longest_common_substring`: longest contiguous overlap.
- `ranking_metrics.precision_recall_at_k`, `average_precision_at_k`,
  `mean_average_precision_at_k`: binary ranked retrieval metrics.
- `classification_metrics.minimum_cost_threshold`: cost-based threshold on
  validation data; evaluate selected thresholds on separate test data.
- `brier_skill_score`: comparison to constant probability baseline.
- `clustering_metrics.calinski_harabasz_score`: dispersion ratio with at least
  two clusters and nonzero within-cluster variance.
- `regression_metrics.weighted_mean_absolute_error`: nonnegative sample weights.

Exact rational intermediates improve finite-float reproducibility but cost more
than ordinary floating-point arithmetic. APIs reject undefined or unrepresentable
results rather than silently substituting arbitrary scores.

## Example

The monitoring workflow compares finite numeric reference and observed cohorts
per sensor, reports missing rates even for missing-only cohorts, and reports
Wasserstein and KS distances only when both cohorts have numeric observations.
The final reference seasonal cycle also produces a baseline forecast whose MASE
is computed against observations when the in-sample baseline error is nonzero.
