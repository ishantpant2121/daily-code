import unittest
import feature_engineering as f

class FeatureTests(unittest.TestCase):
    def test_behavior(self):
        enc = f.OrderedCategoryEncoder(["low","medium","high"])
        self.assertEqual(enc.transform(["high","unknown","low"]), [2,-1,0])
        for categories in ([], ["a","a"]):
            with self.assertRaises(ValueError): f.OrderedCategoryEncoder(categories)
        with self.assertRaises(ValueError): f.OrderedCategoryEncoder(["a"], unknown_value=0)
