import unittest
from algorithm_tools.next_greater import *

class GreaterTests(unittest.TestCase):
    def test_wrap_ties_and_empty(self):
        self.assertEqual(circular_next_greater([4,1,3,2]),[None,2,0,0])
        self.assertEqual(circular_next_greater([2,2]),[None,None])
        self.assertEqual(circular_next_greater([]),[])

    def test_exhaustive_small(self):
        from itertools import product
        for seq in product(range(3),repeat=5):
            expected=[next(((i+d)%5 for d in range(1,5) if seq[(i+d)%5]>x),None)
                      for i,x in enumerate(seq)]
            self.assertEqual(circular_next_greater(seq),expected)
