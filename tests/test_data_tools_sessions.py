import unittest
from data_tools.sessions import *

class SessionsTests(unittest.TestCase):
    def test_boundary_and_duplicates(self):
        self.assertEqual(session_ranges(iter([1,1,4,8,9]),3),[(1,4,3),(8,9,2)])
        self.assertEqual(session_ranges([],3),[])

    def test_order(self):
        with self.assertRaises(ValueError): session_ranges([2,1],5)
        with self.assertRaises(ValueError): session_ranges([],-1)
