"""Generate entity tags and evaluate strong and weak validator lists."""
import hashlib
import re
_TAG = re.compile(r'(?:W/)?"[\x21\x23-\x7e\x80-\xff]*"')


def entity_tag(content: bytes) -> str:
    return '"' + hashlib.sha256(content).hexdigest() + '"'


def _parse_list(header):
    remaining = header.strip(" \t")
    if remaining == "*":
        return ["*"]
    tags = []
    while remaining:
        match = _TAG.match(remaining)
        if match is None:
            return []
        tags.append(match.group())
        remaining = remaining[match.end():].lstrip(" \t")
        if not remaining:
            break
        if not remaining.startswith(","):
            return []
        remaining = remaining[1:].lstrip(" \t")
        if not remaining:
            return []
    return tags


def _current_valid(current):
    if current is not None and not _TAG.fullmatch(current):
        raise ValueError("invalid current entity tag")


def not_modified(header: str, current: str | None) -> bool:
    """Use weak comparison for GET/HEAD; malformed validators do not match."""
    _current_valid(current)
    if current is None:
        return False
    tags = _parse_list(header)
    return tags == ["*"] or any(
        tag.removeprefix("W/") == current.removeprefix("W/") for tag in tags)


def if_match(header: str, current: str | None) -> bool:
    """Strong comparison for If-Match, including wildcard existence checks.

    Call this only when the header is present; update the resource atomically
    with its validator check to avoid lost updates.
    """
    _current_valid(current)
    if current is None:
        return False
    tags = _parse_list(header)
    return tags == ["*"] or (not current.startswith("W/") and current in tags)
