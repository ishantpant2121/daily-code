import unittest
import feature_engineering as f

class FeatureTests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(f.normalize_rows([[3,4],[0,0]]), [[.6,.8],[0,0]])
        self.assertEqual(f.normalize_rows([[-2,2]],norm="l1"), [[-.5,.5]])
        self.assertAlmostEqual(sum(x*x for x in f.normalize_rows([[1e308,1e308]])[0]),1)
        with self.assertRaises(ValueError): f.normalize_rows([[1],[2,3]])
        with self.assertRaises(ValueError): f.normalize_rows([[1]],norm="max")
