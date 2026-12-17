"""Inspect a trusted local directory without following symbolic links."""
import hashlib
import os
from pathlib import Path

def build_manifest(root: str | Path, *, exclude_dirs: tuple[str,...] = (".git","__pycache__")) -> dict[str,str]:
    base = Path(root)
    if base.is_symlink() or not base.is_dir():
        raise ValueError("root must be a real directory")
    entries = {}
    for directory, folders, files in os.walk(base, followlinks=False, onerror=_raise):
        here = Path(directory)
        folders[:] = sorted(name for name in folders
                            if name not in exclude_dirs and not (here/name).is_symlink())
        for name in sorted(files):
            path = here/name
            if path.is_symlink() or not path.is_file(): continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(65536), b""):
                    digest.update(block)
            entries[path.relative_to(base).as_posix()] = digest.hexdigest()
    return dict(sorted(entries.items()))

def _raise(error: OSError) -> None:
    raise error
