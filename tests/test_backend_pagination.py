import unittest
from backend_utils.pagination import paginate, page_for
class PaginationTests(unittest.TestCase):
    def test_middle_and_last(self):
        items, page = paginate(range(9), 3, 3)
        self.assertEqual(items, [3,4,5])
        self.assertEqual((page.previous_offset, page.next_offset), (0,6))
        self.assertIsNone(page_for(9,6,3).next_offset)
    def test_empty_and_out_of_range(self):
        self.assertEqual(paginate([], 0, 1)[0], [])
        self.assertEqual(paginate([1], 9, 2)[0], [])
    def test_invalid(self):
        for args in [(1,-1,2),(1,0,0),(1,0,101),(True,0,2)]:
            with self.assertRaises(ValueError): page_for(*args)
