import unittest
import sampling as f

class SamplingTests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(set(f.weighted_sample_indices([0,3,2,0],2,random_state=4)),{1,2})
        self.assertEqual(f.weighted_sample_indices([1e-300,1e300],1,random_state=4),[1])
        self.assertEqual(f.weighted_sample_indices([1,2,3],2,random_state=4),f.weighted_sample_indices([1,2,3],2,random_state=4))
        for weights in ([1,-1],[float("inf")],[True]):
            with self.assertRaises(ValueError): f.weighted_sample_indices(weights,1)
        with self.assertRaises(ValueError): f.weighted_sample_indices([0,1],2)
