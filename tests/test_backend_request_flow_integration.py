import json
import sqlite3
import unittest
from backend_utils.idempotency import IdempotencyStore
from backend_utils.job_queue import JobQueue
from examples.backend_request_flow import submit_job

class RequestFlowIntegrationTests(unittest.TestCase):
    def setUp(self):
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        self.queue = JobQueue(connection, clock=lambda: 0)
        self.replay = IdempotencyStore(4, 60, clock=lambda: 0)

    def request(self, body, *, key="user:submit:1", length=None):
        headers = [("Content-Type", "application/json"),
                   ("Content-Length", str(len(body) if length is None else length))]
        return submit_job(self.queue, self.replay, key, headers, body)

    def test_success_replay_conflict_and_queue_payload(self):
        original = self.request(b'{"task":"refresh"}')
        self.assertEqual(original[0], 202)
        self.assertEqual(self.request(b'{"task":"refresh"}'), original)
        self.assertEqual(self.request(b'{"task":"other"}')[0], 409)
        self.assertEqual(self.queue.counts().total, 1)
        job = self.queue.claim()
        self.assertEqual(job.id, json.loads(original[1])["job_id"])
        self.assertEqual(json.loads(job.payload), {"task": "refresh"})
        self.assertTrue(self.queue.complete(job))

    def test_rejected_requests_never_enqueue(self):
        malformed = self.request(b'{"task":', length=15)
        self.assertEqual(malformed[0], 400)
        self.assertEqual(malformed[2]["Content-Type"], "application/problem+json")
        self.assertEqual(self.request(b'{"task":""}')[0], 422)
        self.assertEqual(self.queue.counts().total, 0)
