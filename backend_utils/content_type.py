"""Parse HTTP media types and optional semicolon-separated parameters."""
import re
from .http_headers import normalize_headers

_TOKEN = r"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_TYPE = re.compile(_TOKEN + "/" + _TOKEN)
_PARAM = re.compile(r"[ \t]*;[ \t]*(" + _TOKEN + r")[ \t]*=[ \t]*(" + _TOKEN + r'|"(?:[^"\\]|\\.)*")')


def parse_content_type(value: str) -> tuple[str, dict[str, str]]:
    """Return lowercase media type and parameter names; preserve parameter values."""
    normalize_headers([("Content-Type", value)])
    value = value.strip(" \t")
    base = _TYPE.match(value)
    if base is None:
        raise ValueError("invalid media type")
    parameters = {}
    pos = base.end()
    while pos < len(value):
        match = _PARAM.match(value, pos)
        if match is None:
            raise ValueError("invalid media type parameter")
        key, raw = match.groups()
        key = key.lower()
        if key in parameters:
            raise ValueError("duplicate media type parameter")
        if raw.startswith('"'):
            raw = re.sub(r"\\(.)", r"\1", raw[1:-1])
        parameters[key] = raw
        pos = match.end()
    return base.group().lower(), parameters


def media_type(value):
    return parse_content_type(value)[0]
