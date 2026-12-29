import unittest
from clustering_metrics import calinski_harabasz_score

class ClusterVarianceTests(unittest.TestCase):
    def test_known_case_and_scale(self):
        data=[[0],[2],[8],[10]]
        self.assertEqual(calinski_harabasz_score(data,[0,0,1,1]),32)
        self.assertAlmostEqual(calinski_harabasz_score([[x[0]*1e200] for x in data],[0,0,1,1]),32)
    def test_undefined_and_bad_count(self):
        for data,labels in (([[1],[1],[2],[2]],[0,0,1,1]),([[1],[2]],[0,1])):
            with self.assertRaises(ValueError):
                calinski_harabasz_score(data,labels)
