import itertools
import unittest
from heaps import merge_sorted_iterables

class MergeStreamTests(unittest.TestCase):
    def test_generator_sources_and_duplicates(self):
        sources = (iter(x) for x in ([1,4,4], [], [0,4,8]))
        self.assertEqual(list(merge_sorted_iterables(sources)),[0,1,4,4,4,8])
    def test_infinite_input_is_lazy(self):
        output = merge_sorted_iterables([itertools.count(0,2),itertools.count(1,2)])
        self.assertEqual(list(itertools.islice(output,10)),list(range(10)))
