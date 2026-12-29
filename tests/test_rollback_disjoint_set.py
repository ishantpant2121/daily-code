import unittest
from union_find import RollbackDisjointSet

class RollbackTests(unittest.TestCase):
    def test_nested_snapshots_and_branching(self):
        ds=RollbackDisjointSet(5)
        base=ds.snapshot()
        ds.union(0,1)
        snap=ds.snapshot()
        ds.union(1,2)
        self.assertFalse(ds.union(0,2))
        self.assertEqual(ds.components,3)
        ds.rollback(snap)
        self.assertFalse(ds.connected(0,2))
        ds.union(3,4)
        ds.rollback(base)
        self.assertEqual(ds.components,5)
        self.assertFalse(ds.connected(3,4))
    def test_invalid(self):
        ds=RollbackDisjointSet(2)
        with self.assertRaises(ValueError):
            ds.rollback(1)
        with self.assertRaises(IndexError):
            ds.find(True)
