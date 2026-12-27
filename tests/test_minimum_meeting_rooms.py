import random
import unittest
from greedy import minimum_meeting_rooms

class MeetingRoomTests(unittest.TestCase):
    def test_reference_and_touching_intervals(self):
        rng = random.Random(10)
        for _ in range(40):
            intervals = [(s,s+rng.randrange(1,7)) for s in (rng.randrange(-5,10) for _ in range(12))]
            expected = max(sum(a <= t < b for a,b in intervals) for t,_ in intervals)
            self.assertEqual(minimum_meeting_rooms(iter(intervals)),expected)
        self.assertEqual(minimum_meeting_rooms([(0,1),(1,2)]),1)
        self.assertEqual(minimum_meeting_rooms([]),0)
    def test_invalid(self):
        with self.assertRaises(ValueError):
            minimum_meeting_rooms([(1,1)])
