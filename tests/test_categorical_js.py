import unittest
from distribution_drift import categorical_js_divergence

class JSTests(unittest.TestCase):
    def test_bounds_symmetry(self):
        self.assertEqual(categorical_js_divergence(["a"],["b"]),1)
        self.assertEqual(categorical_js_divergence([1,2],[1,1,2,2]),0)
        a,b=[1,1,2],[1,2,3]
        self.assertAlmostEqual(categorical_js_divergence(a,b),categorical_js_divergence(b,a))
        self.assertGreater(categorical_js_divergence(a,b),0)
    def test_empty(self):
        with self.assertRaises(ValueError):
            categorical_js_divergence([],["a"])
