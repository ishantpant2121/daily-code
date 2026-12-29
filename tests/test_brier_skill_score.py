import unittest
from classification_metrics import brier_skill_score

class BrierSkillTests(unittest.TestCase):
    def test_perfect_baseline_and_worse(self):
        self.assertEqual(brier_skill_score([0,1],[0,1]),1)
        self.assertEqual(brier_skill_score([0,1],[.5,.5]),0)
        self.assertEqual(brier_skill_score([0,1],[1,0]),-3)
        self.assertEqual(brier_skill_score([1,1],[.5,.5],reference_probability=.5),0)
    def test_undefined_and_invalid(self):
        with self.assertRaises(ValueError):
            brier_skill_score([1],[1])
        with self.assertRaises(ValueError):
            brier_skill_score([1],[.5],reference_probability=2)
