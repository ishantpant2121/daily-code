import unittest
from ranking_metrics import precision_recall_at_k

class RetrievalTests(unittest.TestCase):
    def test_complete_and_partial_retrieval(self):
        self.assertEqual(precision_recall_at_k([1,0,1,1],2),(.5,1/3))
        self.assertEqual(precision_recall_at_k([1,0],10,total_relevant=4),(.5,.25))
        self.assertEqual(precision_recall_at_k([],2),(0,0))
    def test_invalid(self):
        for labels,k,total in (([2],1,None),([1],1,0),([1],0,None)):
            with self.assertRaises(ValueError):
                precision_recall_at_k(labels,k,total_relevant=total)
