import unittest
from concurrent.futures import ThreadPoolExecutor
from backend_utils.token_bucket import TokenBucket
class BucketTests(unittest.TestCase):
    def test_refill_and_wait(self):
        now=[0]
        bucket=TokenBucket(2,2,clock=lambda:now[0])
        self.assertEqual(bucket.acquire(2),(True,0))
        self.assertEqual(bucket.acquire(),(False,.5))
        now[0]=.5
        self.assertTrue(bucket.acquire()[0])
        now[0]=100
        self.assertTrue(bucket.acquire(2)[0])
    def test_concurrent_limit(self):
        bucket=TokenBucket(8,1,clock=lambda:0)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results=list(pool.map(lambda _:bucket.acquire()[0],range(100)))
        self.assertEqual(sum(results),8)
    def test_invalid(self):
        with self.assertRaises(ValueError): TokenBucket(0,1)
        with self.assertRaises(ValueError): TokenBucket(1,1).acquire(2)

    def test_invalid_initial_clock(self):
        for start in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(start=start), self.assertRaises(ValueError):
                TokenBucket(2, 1, clock=lambda: start)

    def test_invalid_later_clock_does_not_consume_tokens(self):
        now = [0.0]
        bucket = TokenBucket(2, 1, clock=lambda: now[0])
        now[0] = -1
        with self.assertRaises(ValueError):
            bucket.acquire()
        now[0] = 0
        self.assertEqual(bucket.acquire(2), (True, 0.0))
