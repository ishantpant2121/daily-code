import unittest
import sampling as f

class SamplingTests(unittest.TestCase):
    def test_behavior(self):
        result = f.bootstrap_indices(3,20,random_state=5)
        self.assertEqual(result,f.bootstrap_indices(3,20,random_state=5))
        self.assertEqual(len(result),20)
        self.assertEqual(set(result),{0,1,2})
        self.assertEqual(f.bootstrap_indices(0),[])
        with self.assertRaises(ValueError): f.bootstrap_indices(0,1)
