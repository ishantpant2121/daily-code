import unittest
from backtracking import subsets


class SubsetIterableTests(unittest.TestCase):
    def test_generator_order(self):
        self.assertEqual(subsets(iter([1, 2])), [[], [2], [1], [1, 2]])

    def test_empty_and_duplicates(self):
        self.assertEqual(subsets(iter([])), [[]])
        self.assertEqual(subsets(iter([1, 1])), [[], [1], [1], [1, 1]])
