import sqlite3
import unittest
from backend_utils.job_queue import JobQueue


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.now = 0
        self.queue = JobQueue(self.db, clock=lambda: self.now)

    def test_cancel_respects_live_lease(self):
        waiting = self.queue.enqueue("waiting", delay=5)
        running = self.queue.enqueue("running")
        job = self.queue.claim(lease_seconds=3)
        self.assertEqual(job.id, running)
        self.assertFalse(self.queue.cancel(running))
        self.assertTrue(self.queue.cancel(waiting))
        self.assertFalse(self.queue.cancel(waiting))
        self.now = 3
        self.assertTrue(self.queue.cancel(running))
        self.assertIsNone(self.queue.claim())

