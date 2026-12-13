import unittest

def delays(attempts, base=1, cap=30):
    if type(attempts) is not int or attempts<1 or not 0<base<=cap<float("inf"):
        raise ValueError("invalid backoff configuration")
    current=base
    for _ in range(attempts-1):
        yield current
        current=min(cap,current*2)

class BackoffTests(unittest.TestCase):
    def test_cap(self):
        self.assertEqual(list(delays(6,2,5)),[2,4,5,5,5])
    def test_single(self):
        self.assertEqual(list(delays(1)),[])
