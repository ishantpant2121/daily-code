import sqlite3
import unittest
from backend_utils.job_queue import JobQueue


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.now = 0
        self.queue = JobQueue(self.db, clock=lambda: self.now)

    def test_counts_follow_claim_expiry_and_completion(self):
        self.assertEqual(self.queue.counts().total, 0)
        self.queue.enqueue("first")
        self.queue.enqueue("second")
        self.queue.enqueue("later", delay=8)
        job = self.queue.claim(lease_seconds=3)
        self.assertEqual((self.queue.counts().ready, self.queue.counts().delayed,
                          self.queue.counts().leased), (1, 1, 1))
        self.now = 3
        self.assertEqual(self.queue.counts().ready, 2)
        self.assertFalse(self.queue.complete(job))
        self.now = 8
        self.assertEqual(self.queue.counts().ready, 3)
        self.assertTrue(self.queue.complete(self.queue.claim()))
        self.assertEqual(self.queue.counts().total, 2)

