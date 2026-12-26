import sqlite3
import unittest
from backend_utils.job_queue import JobQueue

class QueueBatchTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.now = 0
        self.queue = JobQueue(self.db, clock=lambda: self.now)

    def test_order_delay_and_id_sequence(self):
        first = self.queue.enqueue("first")
        self.assertEqual(self.queue.enqueue_many(iter(["a", "b"]), delay=2), [first+1, first+2])
        self.assertTrue(self.queue.complete(self.queue.claim()))
        self.assertIsNone(self.queue.claim())
        self.now = 2
        self.assertEqual(self.queue.claim().payload, "a")
        self.assertEqual(self.queue.claim().payload, "b")
        self.assertEqual(self.queue.enqueue("next"), first+3)

    def test_invalid_batch_no_partial_write(self):
        with self.assertRaises(ValueError):
            self.queue.enqueue_many(["a", None])
        self.assertEqual(self.queue.counts().total, 0)
        self.assertEqual(self.queue.enqueue_many([]), [])
        self.assertEqual(self.queue.enqueue("a"), 1)
