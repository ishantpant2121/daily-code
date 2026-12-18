import unittest
from backtracking import permutations


class PermutationIterableTests(unittest.TestCase):
    def test_tuple_and_generator(self):
        expected = [[1, 2], [2, 1]]
        self.assertEqual(permutations((1, 2)), expected)
        self.assertEqual(permutations(iter([1, 2])), expected)

    def test_empty_iterator(self):
        self.assertEqual(permutations(iter([])), [[]])
