import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from backend_utils.manifest_cli import main
class ManifestCliTests(unittest.TestCase):
    def test_snapshot_and_diff(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); root=p/"root"; root.mkdir()
            a,b=p/"a.json",p/"b.json"
            self.assertEqual(main(["snapshot",str(root),"--output",str(a)]),0)
            (root/"f").write_bytes(b"data")
            self.assertEqual(main(["snapshot",str(root),"--output",str(b)]),0)
            out=io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["diff",str(a),str(b)]),1)
            self.assertEqual(json.loads(out.getvalue())["added"],["f"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["diff",str(b),str(b)]),0)
    def test_output_inside_root_rejected(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            p=Path(d)/"snapshot"
            self.assertEqual(main(["snapshot",d,"--output",str(p)]),2)
            self.assertFalse(p.exists())
