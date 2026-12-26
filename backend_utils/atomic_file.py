"""Replace files atomically with restrictive temporary-file permissions."""
from collections.abc import Iterable
import os
from pathlib import Path
import tempfile


def atomic_write_chunks(path: str | Path, chunks: Iterable[bytes], *,
                        limit: int | None = None) -> int:
    """Write a finite stream before replacement and return bytes written.

    This fsyncs the temporary file but not the directory. On failure before
    replacement, the original file is unchanged.
    """
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("invalid byte limit")
    target = Path(path)
    temporary = None
    total = 0
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".atomic-", delete=False) as stream:
            temporary = Path(stream.name)
            for chunk in chunks:
                if not isinstance(chunk, bytes):
                    raise TypeError("chunks must be bytes")
                if limit is not None and len(chunk) > limit - total:
                    raise ValueError("output too large")
                if stream.write(chunk) != len(chunk):
                    raise OSError("short file write")
                total += len(chunk)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        return total
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_write(path: str | Path, content: bytes) -> None:
    """Write and fsync bytes before replacement. Does not fsync the directory."""
    atomic_write_chunks(path, (content,))
