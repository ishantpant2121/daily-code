import unittest
from time_series import seasonal_naive_forecast

class SeasonalNaiveTests(unittest.TestCase):
    def test_repeats_last_cycle(self):
        self.assertEqual(seasonal_naive_forecast([1,2,3,4],5,period=3),[2,3,4,2,3])
        self.assertEqual(seasonal_naive_forecast([1,9],3),[9,9,9])
        self.assertEqual(seasonal_naive_forecast([1],0),[])
    def test_invalid(self):
        for history,steps,period in (([1],2,2),([1],-1,1),([float("inf")],1,1)):
            with self.assertRaises(ValueError):
                seasonal_naive_forecast(history,steps,period=period)
