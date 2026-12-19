import unittest
from backend_utils.content_disposition import *
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(attachment("a b.csv"),"attachment; filename*=UTF-8''a%20b.csv")
