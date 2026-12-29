import unittest
import feature_engineering as f

class FeatureTests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(f.bin_numeric([-1,0,4,5,100],[0,5]), [0,1,1,2,2])
        self.assertEqual(f.bin_numeric(iter([2,3]),[]), [0,0])
        for cuts in ([2,1],[1,1],[float("nan")]):
            with self.assertRaises(ValueError): f.bin_numeric([1],cuts)
