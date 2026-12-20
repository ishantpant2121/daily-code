import sqlite3
import unittest
from backend_utils.job_queue import JobQueue


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.now = 0
        self.queue = JobQueue(self.db, clock=lambda: self.now)

    def test_retry_delays_and_preserves_attempt_count(self):
        self.queue.enqueue("work")
        first = self.queue.claim()
        self.assertTrue(self.queue.retry(first, delay=5))
        self.assertFalse(self.queue.complete(first))
        self.assertIsNone(self.queue.claim())
        self.now = 5
        second = self.queue.claim()
        self.assertEqual(second.id, first.id)
        self.assertEqual(second.attempts, 2)
        self.assertFalse(self.queue.retry(first))
        self.assertTrue(self.queue.complete(second))

    def test_expired_retry_and_invalid_delay(self):
        self.queue.enqueue("work")
        first = self.queue.claim(lease_seconds=1)
        for delay in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.queue.retry(first, delay=delay)
        self.now = 1
        self.assertFalse(self.queue.retry(first))
        self.assertEqual(self.queue.claim().attempts, 2)

