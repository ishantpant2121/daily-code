import unittest
from algorithm_tools.palindrome_partition import *

class PartitionTests(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(minimum_palindrome_partition("aab"),["aa","b"])
        self.assertEqual(minimum_palindrome_partition("racecar"),["racecar"])
        self.assertEqual(minimum_palindrome_partition(""),[])

    def test_all_binary_strings(self):
        from itertools import product
        for letters in product("ab",repeat=6):
            text="".join(letters)
            result=minimum_palindrome_partition(text)
            best=min(len(parts) for mask in range(32)
                     for boundaries in [[0]+[i for i in range(1,6) if mask & (1<<(i-1))]+[6]]
                     for parts in [[text[a:b] for a,b in zip(boundaries,boundaries[1:])]]
                     if all(p==p[::-1] for p in parts))
            self.assertEqual(len(result),best)
            self.assertEqual("".join(result),text)
