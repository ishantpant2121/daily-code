import unittest
from backend_utils.retry import retry

class RetryBudgetTests(unittest.TestCase):
    def test_budget_prevents_excessive_backoff(self):
        seconds = [0.0]
        sleeps = []
        def sleep(delay):
            sleeps.append(delay)
            seconds[0] += delay
        def fail():
            raise OSError("temporary")
        with self.assertRaises(OSError):
            retry(fail, exceptions=(OSError,), attempts=10, initial_delay=2,
                  budget=5, clock=lambda: seconds[0], sleep=sleep)
        self.assertEqual(sleeps, [2])

    def test_oversleep_prevents_retry(self):
        now = [0]
        attempts = []
        def fail():
            attempts.append(1)
            raise OSError()
        def sleep(_):
            now[0] = 10
        with self.assertRaises(OSError):
            retry(fail, exceptions=(OSError,), budget=3, clock=lambda: now[0], sleep=sleep)
        self.assertEqual(attempts, [1])
