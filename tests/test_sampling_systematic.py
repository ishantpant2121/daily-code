import unittest
import sampling as f

class SamplingTests(unittest.TestCase):
    def test_behavior(self):
        indices = f.systematic_sample_indices(23,7,random_state=1)
        self.assertEqual(len(set(indices)),7)
        self.assertTrue(all(0<=i<23 for i in indices))
        self.assertTrue(all(b-a in (3,4) for a,b in zip(indices,indices[1:])))
        self.assertEqual(f.systematic_sample_indices(4,4),[0,1,2,3])
        with self.assertRaises(ValueError): f.systematic_sample_indices(2,3)
