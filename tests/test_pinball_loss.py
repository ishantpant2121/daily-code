import unittest
from regression_metrics import mean_pinball_loss, mean_absolute_error

class PinballTests(unittest.TestCase):
    def test_asymmetric_errors_and_median_equivalence(self):
        self.assertAlmostEqual(mean_pinball_loss([10],[8],alpha=.9),1.8)
        self.assertAlmostEqual(mean_pinball_loss([10],[12],alpha=.9),.2)
        self.assertEqual(mean_pinball_loss([1,3],[3,5]),mean_absolute_error([1,3],[3,5])/2)
        self.assertEqual(mean_pinball_loss([1e308],[-1e308]),1e308)
    def test_invalid_alpha(self):
        for alpha in (0,1,True,float("nan")):
            with self.assertRaises(ValueError):
                mean_pinball_loss([1],[2],alpha=alpha)
