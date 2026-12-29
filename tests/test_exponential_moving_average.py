import unittest
from time_series import exponential_moving_average

class EWMATests(unittest.TestCase):
    def test_causal_updates(self):
        self.assertEqual(exponential_moving_average([2,4,8],.5),[2,3,5.5])
        self.assertEqual(exponential_moving_average([1,4,7],1),[1,4,7])
        self.assertEqual(exponential_moving_average([1e308,-1e308],.5),[1e308,0])
    def test_invalid_and_empty(self):
        self.assertEqual(exponential_moving_average([],.4),[])
        with self.assertRaises(ValueError):
            exponential_moving_average([1],0)
