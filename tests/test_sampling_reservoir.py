import unittest
import sampling as f

class SamplingTests(unittest.TestCase):
    def test_behavior(self):
        result = f.reservoir_sample(iter(range(100)),10,random_state=7)
        self.assertEqual(result,f.reservoir_sample(range(100),10,random_state=7))
        self.assertEqual(len(set(result)),10)
        self.assertTrue(all(0<=x<100 for x in result))
        self.assertEqual(f.reservoir_sample([1,2],4),[1,2])
        with self.assertRaises(ValueError): f.reservoir_sample([], -1)
