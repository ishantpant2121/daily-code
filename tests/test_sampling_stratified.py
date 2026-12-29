import unittest
import sampling as f

class SamplingTests(unittest.TestCase):
    def test_behavior(self):
        labels = ["a"]*7+["b"]*3
        indices = f.stratified_sample_indices(labels,5,random_state=7)
        self.assertEqual(len(set(indices)),5)
        self.assertEqual(sum(labels[i]=="a" for i in indices),4)
        self.assertEqual(indices,f.stratified_sample_indices(labels,5,random_state=7))
        self.assertEqual(f.stratified_sample_indices([],0),[])
        with self.assertRaises(ValueError): f.stratified_sample_indices(labels,11)
