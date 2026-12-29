import unittest
from time_series import lagged_samples

class LagTests(unittest.TestCase):
    def test_horizon_and_no_leakage(self):
        self.assertEqual(lagged_samples(iter(range(6)),lags=2,horizon=2),
                         ([[0,1],[1,2],[2,3]],[3,4,5]))
        self.assertEqual(lagged_samples([1,2],lags=2),([],[]))
    def test_invalid(self):
        for lags,horizon in ((0,1),(True,1),(1,0)):
            with self.assertRaises(ValueError):
                lagged_samples([1,2],lags=lags,horizon=horizon)
