import unittest
from distribution_drift import categorical_total_variation

class CategoricalTVTests(unittest.TestCase):
    def test_frequency_not_sample_size(self):
        self.assertEqual(categorical_total_variation(["a","b"],["b","a","a","b"]),0)
        self.assertEqual(categorical_total_variation(["a"],["b"]),1)
        self.assertAlmostEqual(categorical_total_variation([1,1,2],[1,2,2]),1/3)
    def test_invalid(self):
        for items in ([],[float("nan")],[[]]):
            with self.assertRaises(ValueError):
                categorical_total_variation(items,[1])
