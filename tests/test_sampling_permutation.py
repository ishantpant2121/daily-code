import unittest
import sampling as f

class SamplingTests(unittest.TestCase):
    def test_behavior(self):
        groups = list("abacabbca")
        perm = f.grouped_permutation_indices(groups,random_state=6)
        self.assertEqual(sorted(perm),list(range(len(groups))))
        self.assertTrue(all(groups[i]==groups[j] for i,j in enumerate(perm)))
        self.assertEqual(perm,f.grouped_permutation_indices(groups,random_state=6))
        self.assertEqual(f.grouped_permutation_indices([]),[])
