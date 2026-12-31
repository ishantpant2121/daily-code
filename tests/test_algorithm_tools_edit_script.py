import unittest
from algorithm_tools.edit_script import *

class EditTests(unittest.TestCase):
    def test_replay_and_optimal_cost(self):
        script=edit_script("kitten","sitting")
        self.assertEqual("".join(a for op,a,b in script if op!="insert"),"kitten")
        self.assertEqual("".join(b for op,a,b in script if op!="delete"),"sitting")
        self.assertEqual(sum(op!="equal" for op,a,b in script),3)

    def test_empty(self):
        self.assertEqual(edit_script("","a"),[("insert",None,"a")])
        self.assertEqual(edit_script("a",""),[("delete","a",None)])
