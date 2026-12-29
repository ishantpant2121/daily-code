import unittest
from ranking_metrics import average_precision_at_k,mean_average_precision_at_k

class APTests(unittest.TestCase):
    def test_rank_penalty_and_truncated_relevance(self):
        self.assertAlmostEqual(average_precision_at_k([1,0,1],3),(1+2/3)/2)
        self.assertEqual(average_precision_at_k([0,1],2,total_relevant=4),.25)
        self.assertEqual(mean_average_precision_at_k([[1,0],[]],2),.5)
    def test_invalid(self):
        with self.assertRaises(ValueError):
            average_precision_at_k([True,2],2)
        with self.assertRaises(ValueError):
            mean_average_precision_at_k([],2)
