import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend_utils.atomic_file import atomic_write
class AtomicTests(unittest.TestCase):
    def test_new_and_existing(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data"
            atomic_write(p,b"one"); atomic_write(p,b"two")
            self.assertEqual(p.read_bytes(),b"two")
            self.assertEqual(list(Path(d).iterdir()),[p])
    def test_failure_preserves_old_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data"; p.write_bytes(b"old")
            with patch("backend_utils.atomic_file.os.replace",side_effect=OSError("fail")):
                with self.assertRaises(OSError): atomic_write(p,b"new")
            self.assertEqual(p.read_bytes(),b"old")
            self.assertEqual(list(Path(d).iterdir()),[p])
