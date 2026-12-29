import unittest
import sampling as f

class SamplingTests(unittest.TestCase):
    def test_behavior(self):
        result = f.moving_block_bootstrap_indices(10,3,sample_size=8,random_state=9)
        self.assertEqual(len(result),8)
        self.assertTrue(all(0<=i<10 for i in result))
        for offset in (0,3,6):
            block = result[offset:offset+3]
            self.assertEqual(block,list(range(block[0],block[0]+len(block))))
        with self.assertRaises(ValueError): f.moving_block_bootstrap_indices(3,4)
