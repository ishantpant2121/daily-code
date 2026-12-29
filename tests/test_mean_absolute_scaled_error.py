import unittest
from time_series import mean_absolute_scaled_error

class MASETests(unittest.TestCase):
    def test_calculation_and_scale_invariance(self):
        self.assertEqual(mean_absolute_scaled_error([5,7],[4,10],[0,2,4]),1)
        self.assertEqual(mean_absolute_scaled_error([50,70],[40,100],[0,20,40]),1)
        self.assertEqual(mean_absolute_scaled_error([5],[5],[0,1]),0)
        self.assertEqual(mean_absolute_scaled_error([6],[4],[0,1,2,3],period=2),1)
    def test_invalid(self):
        for a,p,h in (([1],[1],[2,2]),([1],[1,2],[0,1]),([],[],[0,1])):
            with self.assertRaises(ValueError):
                mean_absolute_scaled_error(a,p,h)
