"""Normalize HTTP/1 field names and ISO-8859-1 decoded field values."""
import re

_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")


def normalize_headers(headers):
    result = {}
    for name, value in headers:
        if not isinstance(name, str) or not _TOKEN.fullmatch(name):
            raise ValueError("invalid header name")
        if not isinstance(value, str) or any(
            (ord(c) < 32 and c != "\t") or ord(c) == 127 or ord(c) > 255
            for c in value
        ):
            raise ValueError("invalid header value")
        result.setdefault(name.lower(), []).append(value.strip(" \t"))
    return result
