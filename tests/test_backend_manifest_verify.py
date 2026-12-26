import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from backend_utils.manifest_cli import main

class VerifyManifestTests(unittest.TestCase):
    def test_detects_modified_removed_and_added_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "root"
            root.mkdir()
            baseline = Path(folder) / "baseline.json"
            (root / "keep").write_text("old")
            (root / "gone").write_text("gone")
            self.assertEqual(main(["snapshot", str(root), "--output", str(baseline)]), 0)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["verify", str(root), str(baseline)]), 0)
            (root / "keep").write_text("new")
            (root / "gone").unlink()
            (root / "added").write_text("new")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main(["verify", str(root), str(baseline)]), 1)
            self.assertEqual(json.loads(output.getvalue()),
                             {"added": ["added"], "modified": ["keep"], "removed": ["gone"]})
