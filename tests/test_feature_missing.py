import unittest
import feature_engineering as f

class FeatureTests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(f.missing_indicators([[None,0,float("nan")],["",False,1]]), [[1,0,1],[0,0,0]])
        self.assertEqual(f.missing_indicators([]), [])
        with self.assertRaises(ValueError): f.missing_indicators([[1],[2,3]])
