import random
import unittest
from dynamic_programming import weighted_interval_schedule

class WeightedScheduleTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(15)
        for _ in range(40):
            jobs = [(s, s+rng.randrange(1,5),rng.randrange(-2,10))
                    for s in (rng.randrange(8) for _ in range(6))]
            expected = 0
            for mask in range(1<<len(jobs)):
                subset = sorted(job for i,job in enumerate(jobs) if mask>>i&1)
                if all(a[1] <= b[0] for a,b in zip(subset,subset[1:])):
                    expected = max(expected,sum(job[2] for job in subset))
            score, chosen = weighted_interval_schedule(iter(jobs))
            self.assertEqual(score, expected)
            self.assertEqual(score, sum(job[2] for job in chosen))
            self.assertTrue(all(a[1] <= b[0] for a,b in zip(chosen,chosen[1:])))
    def test_invalid_and_empty(self):
        self.assertEqual(weighted_interval_schedule([]), (0, []))
        with self.assertRaises(ValueError):
            weighted_interval_schedule([(1,1,5)])
