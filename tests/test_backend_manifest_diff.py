import unittest
from backend_utils.manifest_diff import compare_manifests, ManifestChanges
class DiffTests(unittest.TestCase):
    def test_all_change_types(self):
        a,b="a"*64,"b"*64
        result=compare_manifests({"missing":a,"same":a,"changed":a},
                                 {"new":b,"same":a,"changed":b})
        self.assertEqual(result,ManifestChanges(("new",),("missing",),("changed",)))
        self.assertEqual(compare_manifests({},{}),ManifestChanges((),(),()))
    def test_invalid_manifest(self):
        with self.assertRaises(ValueError): compare_manifests({"x":"not-a-digest"},{})
