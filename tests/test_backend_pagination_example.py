import unittest

def page_bounds(page, size, maximum=100):
    if any(type(x) is not int or x<1 for x in (page,size,maximum)):
        raise ValueError("positive integers required")
    if size>maximum:
        raise ValueError("page too large")
    return (page-1)*size,size

class PaginationTests(unittest.TestCase):
    def test_offset(self):
        self.assertEqual(page_bounds(3,20),(40,20))
    def test_invalid(self):
        for page,size in ((0,10),(1,101),(True,10)):
            with self.assertRaises(ValueError):
                page_bounds(page,size)
