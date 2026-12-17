"""Compare file-digest mappings without relying on filesystem timestamps."""
from dataclasses import dataclass
from collections.abc import Mapping
import re
_SHA = re.compile(r"[0-9a-f]{64}")

@dataclass(frozen=True)
class ManifestChanges:
    added: tuple[str,...]
    removed: tuple[str,...]
    modified: tuple[str,...]

def compare_manifests(before: Mapping[str,str], after: Mapping[str,str]) -> ManifestChanges:
    for manifest in (before,after):
        for path,digest in manifest.items():
            if not isinstance(path,str) or not path or not isinstance(digest,str) or not _SHA.fullmatch(digest):
                raise ValueError("manifest must map paths to lowercase SHA-256 digests")
    return ManifestChanges(tuple(sorted(after.keys()-before.keys())),
                           tuple(sorted(before.keys()-after.keys())),
                           tuple(sorted(key for key in before.keys() & after.keys()
                                        if before[key]!=after[key])))
