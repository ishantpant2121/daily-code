import unittest
from backend_utils.safe_filename import safe_filename
class Tests(unittest.TestCase):
    def test_behavior(self):
        self.assertEqual(safe_filename("report.csv"),"report.csv")
        with self.assertRaises(ValueError): safe_filename("../x")

    def test_portability_and_control_characters(self):
        for name in ("CON", "nul.txt", "LPT1.csv", "a:b", "a?b", "a. ", "x.",
                     "C:\\file", "bad\ud800", "COM¹.txt"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_filename(name)
        self.assertEqual(safe_filename("résumé 2026.pdf"), "résumé 2026.pdf")
