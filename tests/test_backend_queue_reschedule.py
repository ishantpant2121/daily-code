import sqlite3
import unittest
from backend_utils.job_queue import JobQueue

class RescheduleTests(unittest.TestCase):
    def test_pending_and_expired_jobs_only(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        now = [0]
        queue = JobQueue(db, clock=lambda: now[0])
        job_id = queue.enqueue("a", delay=10)
        self.assertTrue(queue.reschedule(job_id, delay=0))
        original = queue.claim(lease_seconds=5)
        self.assertFalse(queue.reschedule(job_id, delay=2))
        now[0] = 5
        self.assertTrue(queue.reschedule(job_id, delay=2))
        self.assertIsNone(queue.claim())
        now[0] = 7
        replacement = queue.claim()
        self.assertEqual(replacement.id, job_id)
        self.assertEqual(replacement.attempts, 2)
        self.assertFalse(queue.complete(original))
        self.assertTrue(queue.complete(replacement))
