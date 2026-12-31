import unittest
from algorithm_tools.word_segmentation import *

class SegmentationTests(unittest.TestCase):
    def test_minimum_words(self):
        self.assertEqual(minimum_word_segmentation("applepie",["a","apple","pie","p","i","e"]),
                         ["apple","pie"])
        self.assertIsNone(minimum_word_segmentation("abc",["ab"]))
        self.assertEqual(minimum_word_segmentation("",[]),[])

    def test_invalid(self):
        with self.assertRaises(ValueError): minimum_word_segmentation("x",[""])
