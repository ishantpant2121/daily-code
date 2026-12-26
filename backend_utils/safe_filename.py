"""Validate a single portable filename, not a path."""
import re

_RESERVED = re.compile(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]", re.IGNORECASE)


def safe_filename(name):
    if (not isinstance(name, str) or not name or name in (".", "..")
            or name.endswith((".", " ")) or any(c in name for c in '/\\<>:"|?*')
            or any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) <= 0xDFFF for c in name)
            or _RESERVED.fullmatch(name.split(".", 1)[0].rstrip(" "))):
        raise ValueError("invalid filename")
    return name
