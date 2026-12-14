import os
import tempfile
import unittest
from pathlib import Path

def atomic_write(path, data):
    path=Path(path)
    fd,name=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

class AtomicTests(unittest.TestCase):
    def test_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"report"
            atomic_write(path,b"old")
            atomic_write(path,b"new")
            self.assertEqual(path.read_bytes(),b"new")
            self.assertEqual(list(Path(directory).iterdir()),[path])
