"""Strict JSON object parsing for HTTP request bodies."""
import json
import math
from typing import Any

def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result

def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number

def _reject_constant(value: str) -> Any:
    raise ValueError("nonfinite JSON constant")

def parse_request(raw: bytes, limit: int = 65536) -> dict[str, Any]:
    """Reject oversized, ambiguous or non-object UTF-8 JSON bodies."""
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    if len(raw) > limit:
        raise ValueError("body too large")
    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs,
                            parse_float=_finite_float, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    if not isinstance(result, dict):
        raise ValueError("expected JSON object")
    # Escaped unpaired surrogates cannot be encoded as valid UTF-8 later.
    # Iterate rather than recursively traversing arbitrary nested input.
    pending = [result]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if any(0xD800 <= ord(char) <= 0xDFFF for char in item):
                raise ValueError("invalid Unicode scalar in JSON")
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return result
