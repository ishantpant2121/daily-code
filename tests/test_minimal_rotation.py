import itertools
import unittest
from string_algorithms import minimal_rotation_index

class RotationTests(unittest.TestCase):
    def test_exhaustive_reference_and_ties(self):
        for n in range(1,8):
            for letters in itertools.product("abc", repeat=n):
                text = "".join(letters)
                expected = min(range(n), key=lambda i: text[i:]+text[:i])
                self.assertEqual(minimal_rotation_index(text), expected)
    def test_unicode_and_empty(self):
        self.assertEqual(minimal_rotation_index(""),0)
        self.assertEqual(minimal_rotation_index("éaéa"),1)
