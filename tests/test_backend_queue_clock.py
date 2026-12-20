import sqlite3
import unittest
from backend_utils.job_queue import JobQueue


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.now = 0
        self.queue = JobQueue(self.db, clock=lambda: self.now)

    def test_claim_uses_time_after_begin(self):
        self.queue.enqueue("work", delay=5)
        self.db.set_trace_callback(
            lambda sql: setattr(self, "now", 5) if sql == "BEGIN IMMEDIATE" else None
        )
        job = self.queue.claim(lease_seconds=2)
        self.assertEqual(job.payload, "work")
        self.db.set_trace_callback(None)
        self.now = 6
        self.assertTrue(self.queue.complete(job))

    def test_enqueue_delay_starts_after_begin(self):
        self.db.set_trace_callback(
            lambda sql: setattr(self, "now", 10) if sql == "BEGIN IMMEDIATE" else None
        )
        self.queue.enqueue("later", delay=2)
        self.db.set_trace_callback(None)
        self.assertIsNone(self.queue.claim())
        self.now = 12
        self.assertEqual(self.queue.claim().payload, "later")

