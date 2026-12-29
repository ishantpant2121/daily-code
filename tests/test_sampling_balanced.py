import unittest
import sampling as f

class SamplingTests(unittest.TestCase):
    def test_behavior(self):
        labels = list("aaaabbc")
        result = f.balanced_sample_indices(labels,3,replacement=True,random_state=1)
        self.assertEqual([sum(labels[i]==c for i in result) for c in "abc"],[3,3,3])
        result = f.balanced_sample_indices(labels,1,random_state=1)
        self.assertEqual(len(set(result)),3)
        with self.assertRaises(ValueError): f.balanced_sample_indices(labels,2)
