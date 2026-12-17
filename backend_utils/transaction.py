"""Explicit SQLite transaction scope for connections without active transactions."""
from contextlib import contextmanager
import sqlite3

@contextmanager
def transaction(connection: sqlite3.Connection, *, immediate: bool = False):
    if connection.in_transaction:
        raise RuntimeError("nested transactions require an explicit savepoint")
    connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
    try:
        yield connection
        connection.execute("COMMIT")
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
