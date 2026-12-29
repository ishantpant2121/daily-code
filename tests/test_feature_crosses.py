import unittest
import feature_engineering as f

class FeatureTests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(f.categorical_crosses([["a-b","c"],["a","b-c"]],[0,1]), [("a-b","c"),("a","b-c")])
        self.assertEqual(f.categorical_crosses([[1,2,3]],[2,0]), [(3,1)])
        for columns in ([],[0,0],[-1],[2],[True]):
            with self.assertRaises(ValueError): f.categorical_crosses([[1]],columns)
