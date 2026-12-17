"""Replace a file atomically; new files use restrictive temp-file permissions."""
import os
from pathlib import Path
import tempfile

def atomic_write(path: str | Path, content: bytes) -> None:
    """Write and fsync bytes before replacement. Does not fsync the directory."""
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".atomic-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
