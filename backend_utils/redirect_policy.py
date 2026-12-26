"""Accept only local redirect targets safe for direct use in Location."""
import re
from urllib.parse import unquote
from .request_target import split_target


def local_redirect(target):
    split_target(target)
    if re.search(r"%(?![0-9a-fA-F]{2})", target):
        raise ValueError("invalid percent escape")
    try:
        decoded = unquote(target, errors="strict")
    except UnicodeError as exc:
        raise ValueError("invalid redirect encoding") from exc
    if (decoded.startswith("//") or "\\" in decoded
            or any(ord(c) <= 31 or ord(c) == 127 for c in decoded)):
        raise ValueError("unsafe redirect")
    return target
