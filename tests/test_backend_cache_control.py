import unittest
from backend_utils.cache_control import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(cache_control(60),"private, max-age=60")
