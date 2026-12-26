"""Split an origin-form request target without silently repairing the URL."""
import re
from urllib.parse import urlsplit


def split_target(target):
    if (not isinstance(target, str) or not target.startswith("/")
            or target.startswith("//") or "#" in target or "\\" in target
            or any(ord(c) <= 32 or ord(c) == 127 for c in target)
            or re.search(r"%(?![0-9a-fA-F]{2})", target)):
        raise ValueError("invalid target")
    parsed = urlsplit(target)
    return parsed.path, parsed.query
