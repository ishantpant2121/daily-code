"""Strict parsing of HTTP Cookie fields; values remain opaque and undecoded."""
import re
from .http_headers import normalize_headers

_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", re.ASCII)
# RFC-style cookie octets: excludes spaces, quotes, commas, semicolons and backslashes.
_VALUE = re.compile(r"[\x21\x23-\x2b\x2d-\x3a\x3c-\x5b\x5d-\x7e]*", re.ASCII)


def parse_cookies(headers) -> dict[str, str]:
    """Accept repeated Cookie fields but reject repeated cookie names."""
    fields = normalize_headers(headers)
    result = {}
    for field in fields.get("cookie", []):
        for part in field.split(";"):
            name, separator, value = part.strip(" \t").partition("=")
            if not separator or not _NAME.fullmatch(name):
                raise ValueError("invalid cookie name")
            if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            if not _VALUE.fullmatch(value):
                raise ValueError("invalid cookie value")
            if name in result:
                raise ValueError("duplicate cookie name")
            result[name] = value
    return result
