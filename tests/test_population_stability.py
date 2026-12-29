import unittest
from distribution_drift import population_stability_index

class PSITests(unittest.TestCase):
    def test_identical_and_disjoint(self):
        self.assertEqual(population_stability_index([1,2],[2,1],[1.5]),0)
        a,b=[0,0,0,1],[2,2,3]
        score=population_stability_index(a,b,[1,2])
        self.assertGreater(score,0)
        self.assertAlmostEqual(score,population_stability_index(b,a,[1,2]))
    def test_small_smoothing_and_invalid(self):
        self.assertGreater(population_stability_index([0],[1],[.5],pseudocount=5e-324),0)
        with self.assertRaises(ValueError):
            population_stability_index([0],[1],[.5],pseudocount=0)
