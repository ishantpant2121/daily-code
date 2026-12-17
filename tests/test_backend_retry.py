import unittest
from backend_utils.retry import retry
class RetryTests(unittest.TestCase):
    def test_backoff_and_success(self):
        calls, delays = [], []
        def work():
            calls.append(1)
            if len(calls) < 4: raise TimeoutError
            return 42
        self.assertEqual(retry(work, exceptions=(TimeoutError,), attempts=4,
                               initial_delay=1, max_delay=2, sleep=delays.append), 42)
        self.assertEqual(delays, [1, 2, 2])
    def test_permanent_and_exhaustion(self):
        def fail(): raise ValueError("permanent")
        with self.assertRaisesRegex(ValueError, "permanent"):
            retry(fail, exceptions=(TimeoutError,), sleep=self.fail)
        delays=[]
        with self.assertRaises(ValueError):
            retry(fail, exceptions=(ValueError,), attempts=2, sleep=delays.append)
        self.assertEqual(len(delays), 1)
    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            retry(lambda: None, exceptions=(Exception,), attempts=0)
