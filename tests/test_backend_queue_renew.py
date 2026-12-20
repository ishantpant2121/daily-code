import sqlite3
import unittest
from backend_utils.job_queue import JobQueue


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.now = 0
        self.queue = JobQueue(self.db, clock=lambda: self.now)

    def test_renew_extends_live_lease_without_shortening(self):
        self.queue.enqueue("work")
        job = self.queue.claim(lease_seconds=10)
        self.now = 2
        self.assertTrue(self.queue.renew(job, lease_seconds=1))
        self.now = 8
        self.assertTrue(self.queue.renew(job, lease_seconds=5))
        self.now = 10
        self.assertIsNone(self.queue.claim())
        self.now = 12
        self.assertTrue(self.queue.complete(job))

    def test_expired_tokens_cannot_be_renewed(self):
        self.queue.enqueue("work")
        job = self.queue.claim(lease_seconds=2)
        self.now = 2
        self.assertFalse(self.queue.renew(job))
        replacement = self.queue.claim()
        self.assertFalse(self.queue.renew(job))
        self.assertTrue(self.queue.renew(replacement))

    def test_bad_duration(self):
        self.queue.enqueue("work")
        job = self.queue.claim()
        for seconds in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.queue.renew(job, lease_seconds=seconds)

