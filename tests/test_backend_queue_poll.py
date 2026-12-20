import sqlite3
import unittest
from backend_utils.job_queue import JobQueue


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.now = 0
        self.queue = JobQueue(self.db, clock=lambda: self.now)

    def test_next_ready_time_combines_available_and_lease_deadlines(self):
        self.assertIsNone(self.queue.next_ready_at())
        self.queue.enqueue("delayed", delay=8)
        self.assertEqual(self.queue.next_ready_at(), 8)
        self.queue.enqueue("ready")
        self.assertEqual(self.queue.next_ready_at(), 0)
        job = self.queue.claim(lease_seconds=5)
        self.assertEqual(self.queue.next_ready_at(), 5)
        self.now = 3
        self.assertTrue(self.queue.renew(job, lease_seconds=7))
        self.assertEqual(self.queue.next_ready_at(), 8)
        self.now = 9
        self.assertEqual(self.queue.next_ready_at(), 9)

