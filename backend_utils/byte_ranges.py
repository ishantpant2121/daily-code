"""Parse one HTTP byte range with bounded header work and integer arithmetic."""
import re

_RANGE = re.compile(r"bytes=([0-9]*)-([0-9]*)", re.ASCII)


def _capped_number(digits, cap):
    value = 0
    for digit in digits:
        value = value * 10 + ord(digit) - 48
        if value >= cap:
            return cap
    return value


def byte_range(header, size):
    if type(size) is not int or size <= 0:
        raise ValueError("empty or invalid representation size")
    if not isinstance(header, str) or len(header) > 8192:
        raise ValueError("invalid range")
    match = _RANGE.fullmatch(header)
    if not match:
        raise ValueError("invalid range")
    a, b = match.groups()
    if not a:
        suffix = _capped_number(b, size)
        if suffix == 0:
            raise ValueError("invalid suffix")
        return size - suffix, size - 1
    start = _capped_number(a, size)
    end = min(size - 1, _capped_number(b, size)) if b else size - 1
    if start > end:
        raise ValueError("unsatisfiable range")
    return start, end
