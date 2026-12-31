import unittest
from algorithm_tools.jump_path import *

class JumpTests(unittest.TestCase):
    def test_path_and_stuck(self):
        self.assertEqual(minimum_jump_path([2,3,1,1,4]),[0,1,4])
        self.assertIsNone(minimum_jump_path([1,0,2]))
        self.assertEqual(minimum_jump_path([0]),[0])
        self.assertEqual(minimum_jump_path([]),[])

    def test_invalid(self):
        with self.assertRaises(ValueError): minimum_jump_path([1,-1])
