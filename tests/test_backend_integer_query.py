import unittest
from backend_utils.query_params import integer_value, parse_query

class IntegerQueryTests(unittest.TestCase):
    def test_bounds_and_default(self):
        self.assertEqual(integer_value(parse_query("page=3"), "page", minimum=1, maximum=20), 3)
        self.assertEqual(integer_value({}, "page", minimum=1, maximum=20, default=1), 1)
        self.assertEqual(integer_value(parse_query("n=-1"), "n", minimum=-2, maximum=4), -1)

    def test_ambiguous_and_noncanonical_input_rejected(self):
        for text in ("n=1&n=2", "n=2.0", "n=+1", "n=%2B1", "n=%EF%BC%91", "n=99", "n="):
            with self.subTest(text=text), self.assertRaises(ValueError):
                integer_value(parse_query(text), "n", minimum=0, maximum=10)
