import math
import unittest
from ranking_metrics import ndcg_at_k, mean_reciprocal_rank

class RankingTests(unittest.TestCase):
    def test_ndcg_rank_sensitivity_and_scale(self):
        self.assertEqual(ndcg_at_k([3,2,1],3),1)
        self.assertAlmostEqual(ndcg_at_k([1,3,2],2),
            (1+3/math.log2(3))/(3+2/math.log2(3)))
        self.assertEqual(ndcg_at_k([0,0],10),0)
        self.assertEqual(ndcg_at_k([1e308,1e308],2),1)
    def test_mrr_and_invalid_labels(self):
        self.assertEqual(mean_reciprocal_rank([[1,0],[0,1],[]]),.5)
        with self.assertRaises(ValueError):
            mean_reciprocal_rank([[1,2]])
        with self.assertRaises(ValueError):
            mean_reciprocal_rank([])
        for values,k in (([],1),([1,-1],1),([1],True),([float("inf")],1)):
            with self.assertRaises(ValueError):
                ndcg_at_k(values,k)
