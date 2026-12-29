import unittest
from distribution_drift import wasserstein_distance

class WassersteinTests(unittest.TestCase):
    def test_shift_and_unequal_sizes(self):
        self.assertEqual(wasserstein_distance([1,2,3],[3,4,5]),2)
        self.assertEqual(wasserstein_distance([0,2],[1]),1)
        self.assertEqual(wasserstein_distance([2,1,1],[1,2,1]),0)
    def test_finite_results_and_invalid(self):
        self.assertEqual(wasserstein_distance([-1e308,1e308],[0]),1e308)
        for a,b in (([],[1]),([float("nan")],[1]),([-1e308],[1e308])):
            with self.assertRaises(ValueError):
                wasserstein_distance(a,b)
