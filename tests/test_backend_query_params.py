import unittest
from backend_utils.query_params import parse_query, single_value
class QueryTests(unittest.TestCase):
    def test_repeated_and_blank(self):
        parsed = parse_query("tag=a&tag=b&q=hello+world&empty=")
        self.assertEqual(parsed, {"tag":["a","b"],"q":["hello world"],"empty":[""]})
        self.assertEqual(single_value(parsed,"missing","x"),"x")
        with self.assertRaises(ValueError): single_value(parsed,"tag")
    def test_bad_encoding(self):
        for text in ["x=%","x=%FF","=a","x"]:
            with self.assertRaises(ValueError): parse_query(text)
    def test_limits(self):
        with self.assertRaises(ValueError): parse_query("x=é",max_bytes=3)
        with self.assertRaises(ValueError): parse_query("x=1&y=2",max_fields=1)
