"""Regression coverage for one-shot graph adjacency iterables."""
import unittest

from graphs import (
    connected_components, dfs, floyd_warshall,
    strongly_connected_components, topological_sort,
)


def streams(graph):
    return {node: iter(edges) for node, edges in graph.items()}


class GraphIteratorTests(unittest.TestCase):
    def test_topological_order_with_duplicate_edges(self):
        order = topological_sort(streams({"a": ["b", "b"], "b": ["c"]}))
        self.assertEqual(order, ["a", "b", "c"])

    def test_topological_cycle(self):
        with self.assertRaises(ValueError):
            topological_sort(streams({1: [2], 2: [1]}))

    def test_components(self):
        result = connected_components(streams({1: [2], 2: [1], 3: []}))
        self.assertEqual({frozenset(c) for c in result},
                         {frozenset({1, 2}), frozenset({3})})

    def test_scc(self):
        result = strongly_connected_components(streams({1: [2], 2: [1, 3]}))
        self.assertEqual({frozenset(c) for c in result},
                         {frozenset({1, 2}), frozenset({3})})

    def test_floyd_warshall(self):
        result = floyd_warshall(streams({1: [(2, 3), (3, 9)], 2: [(3, -1)]}))
        self.assertEqual(result[1][3], 2)
        self.assertEqual(result[3][1], float("inf"))

    def test_dfs_order(self):
        self.assertEqual(dfs(streams({1: [2, 3], 2: [4]}), 1), [1, 2, 4, 3])
