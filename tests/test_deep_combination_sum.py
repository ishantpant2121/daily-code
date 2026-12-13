"""Regression tests for deep combination-sum searches."""
import unittest
from backtracking import combination_sum


class DeepCombinationTests(unittest.TestCase):
    def test_deep_single_candidate(self):
        self.assertEqual(combination_sum([1], 2000), [[1] * 2000])

    def test_order_and_duplicates(self):
        self.assertEqual(combination_sum(iter([3, 2, 2, 7]), 7),
                         [[2, 2, 3], [7]])

    def test_empty_and_impossible(self):
        self.assertEqual(combination_sum([], 0), [[]])
        self.assertEqual(combination_sum([4, 6], 5), [])
