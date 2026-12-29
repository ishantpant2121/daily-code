import unittest
import feature_engineering as f

class FeatureTests(unittest.TestCase):
    def test_behavior(self):
        enc = f.FrequencyEncoder()
        self.assertEqual(enc.fit_transform(iter("abaa")), [.75,.25,.75,.75])
        self.assertEqual(enc.transform("ca"), [0,.75])
        with self.assertRaises(ValueError): f.FrequencyEncoder().fit([])
        with self.assertRaises(ValueError): f.FrequencyEncoder().transform([])
