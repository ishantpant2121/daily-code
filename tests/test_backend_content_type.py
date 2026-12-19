import unittest
from backend_utils.content_type import media_type
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(media_type("Application/JSON; charset=utf-8"),"application/json")
        with self.assertRaises(ValueError): media_type("invalid")
