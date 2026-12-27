# Algorithm workflows

These dependency-free APIs accept ordinary Python iterables. Except where
explicitly stated, indices are zero-based. Run the demo from the checkout:
`python -m examples.algorithm_workflow`.

## Graph traversal and shortest paths

| API (graphs.py) | Purpose |
| --- | --- |
| bfs_shortest_path | Recover a minimum-hop path; unreachable returns (None, []). |
| bipartite_coloring | Two-color all components, treating listed edges as undirected; None for odd cycles. |
| dag_shortest_paths | Weighted DAG distances, including negative edges; rejects cyclic graphs. |
| zero_one_bfs | Linear-time traversal for binary integer weights. |
| multi_source_distances | Minimum directed hop count from any supplied source. |
| shortest_path_counts | Count shortest vertex paths; repeated edges are deduplicated. |

Neighbors need not be explicitly listed as keys. Weighted graph methods
validate even disconnected edges. Path-returning methods choose one
deterministic path for a fixed input order.

## Dynamic programming

- `reconstruct_lis`: one strictly increasing subsequence in O(n log n).
- `coin_change_combinations`: unordered combinations of unlimited distinct
  denominations; pseudo-polynomial in the target.
- `minimum_partition_difference`: exact nonnegative integer partitioning
  with an integer bitset sized by half the total; use moderate totals.
- `weighted_interval_schedule`: maximize reward over nonoverlapping half-open
  integer-reward jobs; O(n log n), with selected jobs returned.
- `longest_palindromic_subsequence_length`: O(n²) time, O(n) space.
- `matrix_chain_order`: minimal scalar multiplication count and expression;
  O(n³) time and O(n²) space.

## Strings, trees and streams

- `string_algorithms.minimal_rotation_index`: earliest minimal cyclic rotation.
- `longest_palindromic_substring`: contiguous palindrome, leftmost ties.
- `AhoCorasick`: reusable multi-pattern trie with overlapping matches and
  unique nonempty patterns.
- `heaps.merge_sorted_iterables`: lazily merge pre-sorted streams; one
  active value per source.
- `trees.tree_diameter`: number of edges, iterative postorder.
- `trees.lowest_common_ancestor`: node identity rather than value equality;
  returns None for missing nodes.

## Range and scheduling tools

- `range_queries.segment_tree.RangeAddSumTree`: half-open integer range adds
  and sums in logarithmic time per operation.
- `range_queries.fenwick.FenwickTree.from_values`: linear construction;
  `range_sum` uses two prefix queries.
- `range_queries.sliding_window.window_distinct_counts`: distinct counts in
  complete windows of a hashable input stream.
- `shortest_subarray_at_least`: shortest nonempty signed-integer subarray
  reaching the target, or None.
- `greedy.minimum_meeting_rooms`: peak concurrency of half-open intervals.
- `greedy.interval_intersections`: intersections of unions of closed
  intervals, including intersections consisting of one point.

## Data-science evaluation

`statistics_utils.weighted_mean` accepts nonnegative weights with positive
total. `median_absolute_deviation` gives the unscaled dispersion around the
median. Both use rational intermediates after finite float validation to avoid
overflow; rational arithmetic costs more than ordinary float arithmetic.

`regression_metrics.mean_pinball_loss` evaluates quantile forecasts with
asymmetric penalties. `mean_absolute_percentage_error` returns a fraction
(0.2 means 20%) and rejects zero actual targets. Both reject nonfinite input.

`ranking_metrics.ndcg_at_k` takes graded nonnegative relevance in predicted
rank order using linear gains, with zero returned for all-zero relevance.
`mean_reciprocal_rank` averages reciprocal first-hit ranks over binary queries.
Empty queries contribute zero; an entirely empty query collection is rejected.

## Integration demo

The workload example combines the weighted scheduler, meeting-room counter
and lazy range tree. It selects a maximum-value single-worker schedule,
reports the room demand of all proposed jobs, and calculates per-slot workload
and total occupied slots. The example assumes integer time slots and a finite
horizon, and does not model travel or other constraints.
