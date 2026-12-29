import math
import unittest
from classification_metrics import minimum_cost_threshold

class ThresholdTests(unittest.TestCase):
    def test_cost_sensitive_and_tie_policy(self):
        labels=[1,0,1,0]
        scores=[.9,.8,.8,.1]
        result=minimum_cost_threshold(labels,scores,false_negative_cost=10)
        self.assertEqual(result,{"threshold":.8,"cost":1,"false_positives":1,"false_negatives":0})
        self.assertEqual(minimum_cost_threshold(labels,scores)["threshold"],.9)
        self.assertEqual(minimum_cost_threshold([0],[.2])["threshold"],math.inf)
    def test_invalid_cost(self):
        with self.assertRaises(ValueError):
            minimum_cost_threshold([1],[.5],false_negative_cost=float("inf"))
