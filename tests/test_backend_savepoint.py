import sqlite3
import unittest
from backend_utils.transaction import savepoint, transaction


class SavepointTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")

    def test_inner_failure_does_not_undo_outer_work(self):
        with transaction(self.db):
            self.db.execute("INSERT INTO t VALUES (1)")
            with self.assertRaises(sqlite3.IntegrityError):
                with savepoint(self.db):
                    self.db.execute("INSERT INTO t VALUES (2)")
                    self.db.execute("INSERT INTO t VALUES (1)")
            self.db.execute("INSERT INTO t VALUES (3)")
        self.assertEqual(self.db.execute("SELECT id FROM t ORDER BY id").fetchall(), [(1,), (3,)])

    def test_release_inner_does_not_commit_outer(self):
        with self.assertRaises(RuntimeError):
            with transaction(self.db):
                with savepoint(self.db):
                    self.db.execute("INSERT INTO t VALUES (1)")
                raise RuntimeError("outer rollback")
        self.assertEqual(self.db.execute("SELECT * FROM t").fetchall(), [])

    def test_standalone_and_nested_savepoints(self):
        with savepoint(self.db):
            with savepoint(self.db):
                self.db.execute("INSERT INTO t VALUES (7)")
        self.assertFalse(self.db.in_transaction)
        self.assertEqual(self.db.execute("SELECT * FROM t").fetchall(), [(7,)])
