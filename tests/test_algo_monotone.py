import unittest
import searching as f

class AlgorithmTests(unittest.TestCase):
    def test_reference(self):
        for start in range(-5,5):
            for stop in range(start,10):
                for threshold in range(-6,12):
                    self.assertEqual(f.first_true_index(start,stop,lambda x:x>=threshold),min(stop,max(start,threshold)))
        calls=[]
        self.assertEqual(f.first_true_index(0,10**12,lambda x: calls.append(x) or x>=123456),123456)
        self.assertLessEqual(len(calls),40)
        with self.assertRaises(ValueError): f.first_true_index(3,2,bool)
