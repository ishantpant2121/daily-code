import sqlite3
import unittest
from contextlib import contextmanager

@contextmanager
def transaction(connection):
    if connection.in_transaction:
        raise RuntimeError("nested transaction unsupported")
    connection.execute("BEGIN")
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise

class TransactionTests(unittest.TestCase):
    def test_rollback(self):
        db=sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE items (id INTEGER)")
        with self.assertRaises(RuntimeError):
            with transaction(db):
                db.execute("INSERT INTO items VALUES (1)")
                raise RuntimeError()
        self.assertEqual(db.execute("SELECT * FROM items").fetchall(),[])
        with transaction(db):
            db.execute("INSERT INTO items VALUES (2)")
        self.assertEqual(db.execute("SELECT * FROM items").fetchall(),[(2,)])
