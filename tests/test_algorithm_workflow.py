import random
import unittest
from examples.algorithm_workflow import summarize_workload

class WorkloadWorkflowTests(unittest.TestCase):
    def test_known_schedule_and_demand(self):
        result = summarize_workload([(0,3,6),(1,4,9),(3,5,7),(5,6,4)],6)
        self.assertEqual(result["reward"],17)
        self.assertEqual(result["selected"],[(0,3,6),(3,5,7),(5,6,4)])
        self.assertEqual(result["slot_load"],[1,2,2,2,1,1])
        self.assertEqual(result["peak_rooms"],2)
        self.assertEqual(result["total_busy_slots"],9)
    def test_random_demand_matches_direct_count(self):
        rng = random.Random(12)
        for _ in range(15):
            jobs = [(start,start+rng.randrange(1,11-start),rng.randrange(1,10))
                    for start in (rng.randrange(10) for _ in range(10))]
            result = summarize_workload(iter(jobs),10)
            expected = [sum(start <= t < end for start,end,_ in jobs) for t in range(10)]
            self.assertEqual(result["slot_load"],expected)
            self.assertEqual(result["peak_rooms"],max(expected))
            self.assertEqual(result["total_busy_slots"],sum(expected))
    def test_empty_and_invalid(self):
        self.assertEqual(summarize_workload([],0)["reward"],0)
        with self.assertRaises(ValueError):
            summarize_workload([(1,4,2)],3)
