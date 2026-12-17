"""Exhaustive small-domain checks for sorting and order statistics."""
import itertools
import unittest

from sorting import (merge_sort, quick_sort, heap_sort, counting_sort,
                     quickselect, count_inversions)


class SortingProperties(unittest.TestCase):
    def test_small_sequences(self):
        for size in range(6):
            for sequence in itertools.product((-2, 0, 3), repeat=size):
                values = list(sequence)
                expected = sorted(values)
                for algorithm in (merge_sort, quick_sort, heap_sort, counting_sort):
                    self.assertEqual(algorithm(values), expected)
                    self.assertEqual(values, list(sequence))
                for k, value in enumerate(expected):
                    self.assertEqual(quickselect(values, k), value)
                self.assertEqual(values, list(sequence))
                self.assertEqual(count_inversions(iter(values)),
                                 sum(a > b for i, a in enumerate(values)
                                     for b in values[i+1:]))

    def test_counting_sort_rejects_nonintegers(self):
        for value in (True, 1.5, "1"):
            with self.assertRaises(TypeError):
                counting_sort(iter([0, value]))
