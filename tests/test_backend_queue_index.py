import sqlite3
import unittest
from backend_utils.job_queue import JobQueue


class QueueIndexTests(unittest.TestCase):
    def test_index_and_stable_fifo_order(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        now = [0]
        queue = JobQueue(db, clock=lambda: now[0])
        late = queue.enqueue("late", delay=10)
        first = queue.enqueue("first", delay=2)
        second = queue.enqueue("second", delay=2)
        columns = db.execute("PRAGMA index_info(backend_jobs_available_id)").fetchall()
        self.assertEqual([column[2] for column in columns], ["available", "id"])
        now[0] = 10
        self.assertEqual([queue.claim().id for _ in range(3)], [first, second, late])
        self.assertIsNone(queue.claim())
