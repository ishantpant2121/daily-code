from pathlib import Path
import tempfile
import unittest
from backend_utils.atomic_file import atomic_write_chunks

class AtomicChunksTests(unittest.TestCase):
    def test_incremental_success(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data"
            self.assertEqual(atomic_write_chunks(path, iter([b"a", b"", b"bc"]), limit=3), 3)
            self.assertEqual(path.read_bytes(), b"abc")

    def test_overflow_preserves_existing_and_stops_iteration(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data"
            path.write_bytes(b"old")
            def chunks():
                yield b"new"
                yield b"!"
                self.fail("read past output limit")
            with self.assertRaises(ValueError):
                atomic_write_chunks(path, chunks(), limit=3)
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(list(Path(folder).iterdir()), [path])
