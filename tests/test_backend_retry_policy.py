"""Bounded retry reference implementation and executable tests."""
import unittest
from time import sleep


def retry(operation, *, attempts=3, delay=0.1, retry_on=(TimeoutError,), wait=sleep):
    """Retry only explicitly transient exceptions; never sleep after final failure."""
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    if not 0 <= delay < float("inf"):
        raise ValueError("delay must be finite and nonnegative")
    for index in range(attempts):
        try:
            return operation()
        except retry_on:
            if index == attempts - 1:
                raise
            wait(delay)


class RetryTests(unittest.TestCase):
    def test_recovers(self):
        calls = []
        waits = []
        def operation():
            calls.append(1)
            if len(calls) < 3:
                raise TimeoutError()
            return 42
        self.assertEqual(retry(operation, wait=waits.append), 42)
        self.assertEqual(waits, [0.1, 0.1])

    def test_permanent_error(self):
        with self.assertRaises(ValueError):
            retry(lambda: int("bad"), wait=self.fail)

    def test_exhaustion(self):
        waits = []
        def operation():
            raise TimeoutError()
        with self.assertRaises(TimeoutError):
            retry(operation, attempts=2, wait=waits.append)
        self.assertEqual(waits, [0.1])
