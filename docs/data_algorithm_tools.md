# Data preparation and algorithm tools

These dependency-free modules are educational utilities for small and medium inputs.
Run their tests alongside the existing suite with `python -m unittest discover -s tests -v`.

## Data preparation

| Module | API | Behavior |
| --- | --- | --- |
| online_moments | OnlineMoments.update / merge / variance | Merge independent streaming aggregates; sample variance requires two observations. |
| rolling_median | rolling_median | Full-window exact medians; O(width) updates. |
| asof_join | backward_asof | Preserve left order; choose the latest reference at or before each numeric timestamp, optionally within groups/tolerance. Last input wins equal reference timestamps. |
| reshape | melt_rows | Stream wide records into long form; validate output field names. |
| pivot | pivot_sum | Sparse group-by sum; missing cells are absent, not zero. |
| coalesce | coalesce_rows | Copy records with the first non-None source; preserve zero and empty strings. |
| resample | resample_sum | Sparse fixed-width integer timestamp bins with count and sum. |
| sessions | session_ranges | Return first/last timestamps and count for nondecreasing integer event times. |
| dense_rank | grouped_dense_rank | Return ranks aligned with input order; equal scores share rank. |
| missing_runs | missing_runs | Half-open missing intervals; configurable predicate. |
| interpolate | interpolate_internal | Fill internal None gaps, leaving edge gaps. |
| rolling_extrema | rolling_extrema | Full-window (minimum, maximum) pairs. |
| weighted_quantile | weighted_quantile | Inverse empirical weighted CDF, not interpolation. |
| differencing | difference | Lag differences, returning no padding. |
| ecdf | EmpiricalCDF | Callable empirical CDF including tied values. |
| transitions | transition_counts / transition_probabilities | First-order transition tables; optional None breaks. |
| pairwise_missing | pairwise_correlation | Symmetric matrices of (count, correlation), with None for undefined correlations. |
| group_weights | grouped_weighted_mean | Group-weighted mean, None for zero weight. |

Example:

```python
from data_tools.asof_join import backward_asof
from data_tools.resample import resample_sum
from data_tools.rolling_median import rolling_median

aligned = backward_asof([{"t": 7}, {"t": 15}], [{"t": 5, "value": 10}, {"t": 10, "value": 20}], time="t")
bins = resample_sum([(row["t"], match["value"]) for row, match in aligned if match is not None], 10)
assert bins == {0: (1, 10.0), 10: (1, 20.0)}
assert rolling_median([total for _, total in bins.values()], 2) == [15.0]
```

Only fit data-dependent reference distributions or statistics on training data when using these tools in model validation. Finite arithmetic is subject to ordinary floating-point rounding; these are not high-precision or out-of-core replacements.

## Algorithms

| Module | API | Result |
| --- | --- | --- |
| trie | Trie | Insert, exact lookup and bounded lexicographic completions. |
| bipartite_matching | maximum_matching | Left-to-right maximum cardinality matching. |
| dag_reachability | dag_reachability | Descendant sets in directed acyclic graphs. |
| vertex_cover | minimum_vertex_cover | Separate left/right sets covering every bipartite edge. |
| tree_centroids | tree_centroids | Tree nodes balancing remaining component sizes. |
| functional_cycles | successor_cycles | Cycles of a partial successor map; None means termination. |
| increasing_grid_path | longest_increasing_grid_path | Longest four-neighbor increasing path length. |
| maximal_square | largest_square_side | Side length, not area, of largest all-true square. |
| jump_path | minimum_jump_path | Minimum-jump index path, or None if unreachable. |
| next_greater | circular_next_greater | Next strictly larger index for each item. |
| sorted_median | median_sorted_sequences | Median of two already sorted sequences without merging. |
| subsequence_count | count_subsequence_occurrences | Number of matching index selections. |
| word_segmentation | minimum_word_segmentation | Fewest dictionary words, or None. |
| palindrome_partition | minimum_palindrome_partition | Fewest palindromic pieces. |
| edit_script | edit_script | Minimum-cost Levenshtein alignment triples. |
| interval_coverage | coverage_histogram | Positive coverage lengths grouped by number of active intervals. |

```python
from algorithm_tools.interval_coverage import coverage_histogram
from algorithm_tools.vertex_cover import minimum_vertex_cover

assert coverage_histogram([(0, 4), (2, 6)]) == {1: 4, 2: 2}
left, right = minimum_vertex_cover({"a": [1, 2], "b": [1]})
assert len(left) + len(right) == 2
```

The edit-script and palindrome-partition dynamic programs use quadratic memory; DAG reachability may retain a quadratic number of node pairs. The sorted-sequence median assumes nondecreasing input.
