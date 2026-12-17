import hashlib
import tempfile
import unittest
from pathlib import Path
from backend_utils.file_manifest import build_manifest
class ManifestTests(unittest.TestCase):
    def test_stable_and_exclusions(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/"z").write_bytes(b"z")
            (p/"sub").mkdir(); (p/"sub"/"a").write_bytes(b"a")
            (p/".git").mkdir(); (p/".git"/"secret").write_bytes(b"x")
            result=build_manifest(p)
            self.assertEqual(list(result),["sub/a","z"])
            self.assertEqual(result["sub/a"],hashlib.sha256(b"a").hexdigest())
    def test_links_are_not_read(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/"file").write_bytes(b"x")
            try: (p/"alias").symlink_to(p/"file")
            except OSError: self.skipTest("symlink unavailable")
            self.assertEqual(list(build_manifest(p)),["file"])
            with self.assertRaises(ValueError): build_manifest(p/"alias")
