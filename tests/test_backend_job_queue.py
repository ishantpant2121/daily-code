import sqlite3
import tempfile
from pathlib import Path
import unittest
from backend_utils.job_queue import JobQueue
class QueueTests(unittest.TestCase):
    def test_two_connections_and_stale_lease(self):
        now=[0]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"jobs.sqlite"
            a,b=sqlite3.connect(p),sqlite3.connect(p)
            try:
                qa,qb=JobQueue(a,clock=lambda:now[0]),JobQueue(b,clock=lambda:now[0])
                item=qa.enqueue("work")
                first=qa.claim(lease_seconds=2)
                self.assertEqual(first.id,item)
                self.assertIsNone(qb.claim())
                now[0]=2
                second=qb.claim()
                self.assertEqual(second.attempts,2)
                self.assertFalse(qa.complete(first))
                self.assertTrue(qb.complete(second))
                self.assertIsNone(qa.claim())
            finally: a.close(); b.close()
    def test_delayed_job(self):
        now=[0]; db=sqlite3.connect(":memory:")
        try:
            q=JobQueue(db,clock=lambda:now[0]); q.enqueue("later",delay=3)
            self.assertIsNone(q.claim()); now[0]=3
            self.assertEqual(q.claim().payload,"later")
        finally: db.close()
