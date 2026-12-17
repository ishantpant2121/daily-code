import sqlite3
import unittest
from backend_utils.transaction import transaction
class TransactionTests(unittest.TestCase):
    def test_commit_and_rollback(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE t (id INTEGER UNIQUE)")
            with transaction(db,immediate=True): db.execute("INSERT INTO t VALUES (1)")
            with self.assertRaises(sqlite3.IntegrityError):
                with transaction(db):
                    db.execute("INSERT INTO t VALUES (2)")
                    db.execute("INSERT INTO t VALUES (1)")
            self.assertEqual(db.execute("SELECT * FROM t").fetchall(),[(1,)])
            self.assertFalse(db.in_transaction)
    def test_no_nested(self):
        with sqlite3.connect(":memory:") as db:
            with transaction(db):
                with self.assertRaises(RuntimeError):
                    with transaction(db): pass
