import unittest
from distribution_drift import missing_rate, missing_rate_shift

class MissingRateTests(unittest.TestCase):
    def test_nan_none_and_valid_zero(self):
        self.assertEqual(missing_rate(iter([None,float("nan"),0,"",False])),.4)
        self.assertEqual(missing_rate_shift([None,1],[None,None]),.5)
        self.assertEqual(missing_rate_shift([1,None],[1,2]),-.5)
    def test_empty(self):
        with self.assertRaises(ValueError):
            missing_rate([])
