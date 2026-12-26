from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest
from backend_utils.idempotency import (IdempotencyStore, IdempotencyConflict,
    IdempotencyInProgress, IdempotencyCapacity)

class IdempotencyTests(unittest.TestCase):
    def test_replay_conflict_capacity_and_expiry(self):
        now = [0]
        store = IdempotencyStore(1, 5, clock=lambda: now[0])
        self.assertEqual(store.execute("user:post", b"x", lambda: 3), 3)
        self.assertEqual(store.execute("user:post", b"x", self.fail), 3)
        with self.assertRaises(IdempotencyConflict):
            store.execute("user:post", b"y", self.fail)
        with self.assertRaises(IdempotencyCapacity):
            store.execute("other", b"x", self.fail)
        now[0] = 5
        self.assertEqual(store.execute("other", b"x", lambda: 4), 4)

    def test_concurrent_duplicate_does_not_execute(self):
        started, release = Event(), Event()
        store = IdempotencyStore(1, 30, clock=lambda: 0)
        def operation():
            started.set()
            if not release.wait(2):
                raise RuntimeError("timed out")
            return "done"
        with ThreadPoolExecutor(max_workers=2) as pool:
            future = pool.submit(store.execute, "key", b"x", operation)
            try:
                self.assertTrue(started.wait(2))
                with self.assertRaises(IdempotencyInProgress):
                    store.execute("key", b"x", self.fail)
            finally:
                release.set()
            self.assertEqual(future.result(2), "done")
        self.assertEqual(store.execute("key", b"x", self.fail), "done")

    def test_failure_releases_key(self):
        store = IdempotencyStore(1, 10)
        def fail():
            raise OSError("rolled back")
        with self.assertRaises(OSError):
            store.execute("key", b"x", fail)
        self.assertEqual(store.execute("key", b"x", lambda: 1), 1)
