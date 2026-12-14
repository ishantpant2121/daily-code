import unittest

class TokenBucket:
    """Single-client sequential reference with injectable monotonic clock."""
    def __init__(self,capacity,rate,clock):
        if not 0<capacity<float("inf") or not 0<rate<float("inf"):
            raise ValueError("invalid capacity or rate")
        self.capacity=capacity
        self.rate=rate
        self.clock=clock
        self.tokens=capacity
        self.last=clock()
    def allow(self):
        now=self.clock()
        if now<self.last:
            raise ValueError("clock moved backwards")
        self.tokens=min(self.capacity,self.tokens+(now-self.last)*self.rate)
        self.last=now
        if self.tokens<1:
            return False
        self.tokens-=1
        return True

class BucketTests(unittest.TestCase):
    def test_refill(self):
        now=[0]
        bucket=TokenBucket(2,1,lambda:now[0])
        self.assertTrue(bucket.allow())
        self.assertTrue(bucket.allow())
        self.assertFalse(bucket.allow())
        now[0]=1
        self.assertTrue(bucket.allow())
        self.assertFalse(bucket.allow())
