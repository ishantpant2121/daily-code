"""Exhaustive small-array checks for rotated binary search."""
import unittest
from itertools import combinations_with_replacement
from searching import rotated_search


class RotatedSearchExhaustiveTests(unittest.TestCase):
    def test_all_small_rotations(self):
        self.assertEqual(rotated_search([], 0), -1)
        for size in range(1, 8):
            for ordered in combinations_with_replacement(range(4), size):
                for pivot in range(size):
                    values = ordered[pivot:] + ordered[:pivot]
                    for target in range(-1, 5):
                        index = rotated_search(values, target)
                        if target in values:
                            self.assertTrue(0 <= index < len(values))
                            self.assertEqual(values[index], target)
                        else:
                            self.assertEqual(index, -1)
