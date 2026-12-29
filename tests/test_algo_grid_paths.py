import unittest
import dynamic_programming as f

class AlgorithmTests(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(f.grid_path_count([[False]*3 for _ in range(3)]),6)
        self.assertEqual(f.grid_path_count([[False]*3,[False,True,False],[False]*3]),2)
        self.assertEqual(f.grid_path_count([[True,False],[False,False]]),0)
        self.assertEqual(f.grid_path_count([]),0)
        with self.assertRaises(ValueError): f.grid_path_count([[False],[False,False]])
