import sqlite3
import tempfile
import unittest
from pathlib import Path
from backend_utils.job_queue import JobQueue


class QueueIdTests(unittest.TestCase):
    def test_ids_survive_deletion_and_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "jobs.db"
            with sqlite3.connect(path) as db:
                queue = JobQueue(db)
                first = queue.enqueue("first")
                self.assertTrue(queue.complete(queue.claim()))
            db.close()
            with sqlite3.connect(path) as db:
                queue = JobQueue(db)
                second = queue.enqueue("second")
                self.assertGreater(second, first)
                self.assertFalse(queue.cancel(first))
                self.assertTrue(queue.cancel(second))
                self.assertGreater(queue.enqueue("third"), second)
            db.close()

    def test_existing_schema_is_upgraded(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("""CREATE TABLE backend_jobs (
            id INTEGER PRIMARY KEY, payload TEXT NOT NULL, available REAL NOT NULL,
            lease TEXT, lease_until REAL, attempts INTEGER NOT NULL DEFAULT 0)""")
        db.execute("INSERT INTO backend_jobs(id,payload,available) VALUES (42,'old',0)")
        db.commit()
        queue = JobQueue(db)
        self.assertTrue(queue.cancel(42))
        self.assertEqual(queue.enqueue("new"), 43)
