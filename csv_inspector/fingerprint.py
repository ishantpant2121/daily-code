"""Stable fingerprints for inferred CSV schemas.

Fingerprints intentionally describe column structure, not file contents or
profiling metadata such as row counts, examples, and source paths.
"""
import hashlib
import json

from .models import CSVProfile


FINGERPRINT_VERSION = 1


def schema_fingerprint(profile: CSVProfile) -> str:
    """Return a deterministic SHA-256 fingerprint for a CSV profile's schema.

    Column order, names (including duplicate names), and inferred types are
    included. Row counts, values, paths, delimiters, and diagnostics are
    excluded so equivalent schemas from different extracts compare equally.

    The versioned canonical JSON payload makes future format changes explicit.
    The digest is a change-detection identifier, not an authenticity signature.
    """
    if not isinstance(profile, CSVProfile):
        raise TypeError("profile must be a CSVProfile instance")

    payload = {
        "version": FINGERPRINT_VERSION,
        "columns": [
            {
                "name": column.name,
                "position": column.position,
                "inferred_type": column.inferred_type,
            }
            for column in profile.columns
        ],
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
