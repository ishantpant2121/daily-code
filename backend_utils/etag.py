"""Generate strong SHA-256 entity tags and match If-None-Match validators."""
import hashlib
import re
_TAG = re.compile(r'(?:W/)?"[\x21\x23-\x7e\x80-\xff]*"')

def entity_tag(content: bytes) -> str:
    return '"' + hashlib.sha256(content).hexdigest() + '"'

def not_modified(header: str, current: str | None) -> bool:
    """Use weak comparison for GET/HEAD; malformed validators do not match."""
    header = header.strip()
    if current is None:
        return False
    if not _TAG.fullmatch(current):
        raise ValueError("invalid current entity tag")
    if header == "*":
        return True
    tags = []
    while header:
        match = _TAG.match(header)
        if match is None:
            return False
        tags.append(match.group())
        header = header[match.end():].lstrip()
        if not header:
            break
        if not header.startswith(","):
            return False
        header = header[1:].lstrip()
        if not header:
            return False
    return any(tag.removeprefix("W/") == current.removeprefix("W/") for tag in tags)
