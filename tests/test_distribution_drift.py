import unittest

from distribution_drift import ks_distance


class DriftTests(unittest.TestCase):
    def test_identical_and_disjoint(self):
        self.assertEqual(ks_distance([1, 1, 2], [2, 1, 1]), 0)
        self.assertEqual(ks_distance([1, 2], [3, 4]), 1)

    def test_unequal_sizes_and_ties(self):
        self.assertAlmostEqual(ks_distance(iter([1, 2]), [1, 1, 2]), 1 / 6)

    def test_invalid(self):
        for values in ([], [float("nan")], [True], [float("inf")]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ks_distance(values, [1])
