import unittest
import feature_engineering as f

class FeatureTests(unittest.TestCase):
    def test_behavior(self):
        enc = f.QuantileClipper(.25,.75).fit([0,4,8,12,16])
        self.assertEqual(enc.bounds_, (4,12))
        self.assertEqual(enc.transform([-100,6,100]), [4,6,12])
        self.assertEqual(f.QuantileClipper(0,1).fit_transform(iter([1,2])), [1,2])
        with self.assertRaises(ValueError): f.QuantileClipper(.8,.2)
        with self.assertRaises(ValueError): f.QuantileClipper().transform([1])
