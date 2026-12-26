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

    def test_duplicate_json_entries_raise_cli_error(self):
        with tempfile.TemporaryDirectory() as d:
            before = Path(d) / "before.json"
            after = Path(d) / "after.json"
            before.write_text('{"a":"' + '0' * 64 + '","a":"' + '1' * 64 + '"}', encoding="utf-8")
            after.write_text("{}", encoding="utf-8")
            error = io.StringIO()
            with contextlib.redirect_stderr(error):
                self.assertEqual(main(["diff", str(before), str(after)]), 2)
            self.assertIn("duplicate manifest entry", error.getvalue())
