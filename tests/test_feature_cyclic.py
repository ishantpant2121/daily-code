import unittest
import feature_engineering as f

class FeatureTests(unittest.TestCase):
    def test_behavior(self):
        points = f.cyclic_encode([0,6,24,-6],24)
        self.assertEqual(points[0], points[2])
        self.assertAlmostEqual(points[1][0], 1)
        self.assertAlmostEqual(points[3][0], -1)
        self.assertEqual(f.cyclic_encode([12],24,origin=12), [(0,1)])
        for period in (0,-1,float("inf"),True):
            with self.assertRaises(ValueError): f.cyclic_encode([1],period)
