import unittest
from graphs import dag_longest_path

class LongestDAGTests(unittest.TestCase):
    def test_negative_edges_and_reconstruction(self):
        graph={"s":[("a",-2),("b",-1)],"a":[("t",7)],"b":[("t",2)]}
        self.assertEqual(dag_longest_path(graph,"s","t"),(5,["s","a","t"]))
        self.assertIsNone(dag_longest_path(graph,"s","other"))
    def test_cycle(self):
        with self.assertRaises(ValueError):
            dag_longest_path({"s":[],"x":[("x",1)]},"s","s")
