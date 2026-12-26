"""Normalize serialized HTTP origins, rejecting ambiguous URL authorities."""
import ipaddress
import re
from urllib.parse import urlsplit

_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.ASCII)


def origin(value):
    if (not isinstance(value, str) or not value.isascii()
            or any(ord(c) <= 32 or ord(c) == 127 for c in value)
            or any(c in value for c in "\\%?#")):
        raise ValueError("invalid origin")
    parsed = urlsplit(value)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.path not in ("", "/")
            or parsed.netloc.endswith(":")):
        raise ValueError("invalid origin")
    host = parsed.hostname.lower()
    if ":" in host:
        host = "[" + ipaddress.IPv6Address(host).compressed + "]"
        if not re.fullmatch(r"\[[^\]]+\](?::[0-9]+)?", parsed.netloc):
            raise ValueError("invalid origin")
    else:
        if "[" in parsed.netloc or "]" in parsed.netloc:
            raise ValueError("invalid origin")
        if len(host) > 253 or not all(_LABEL.fullmatch(p) for p in host.rstrip(".").split(".")):
            raise ValueError("invalid origin")
        if host.endswith(".."):
            raise ValueError("invalid origin")
    port = parsed.port
    default = 443 if parsed.scheme == "https" else 80
    return parsed.scheme + "://" + host + (":" + str(port) if port is not None and port != default else "")
