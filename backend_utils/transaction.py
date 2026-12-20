"""Explicit SQLite transaction scope for connections without active transactions."""
from contextlib import contextmanager
import sqlite3
import uuid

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

@contextmanager
def savepoint(connection: sqlite3.Connection):
    """Contain a nested operation without committing its outer transaction.

    Outside a transaction, releasing the outermost savepoint commits it.
    Do not call commit or rollback directly from the managed block.
    """
    name = "sp_" + uuid.uuid4().hex
    connection.execute(f"SAVEPOINT {name}")
    try:
        yield connection
        connection.execute(f"RELEASE SAVEPOINT {name}")
    except BaseException:
        if connection.in_transaction:
            connection.execute(f"ROLLBACK TO SAVEPOINT {name}")
            connection.execute(f"RELEASE SAVEPOINT {name}")
        raise
