"""Strict UTF-8 form-style HTTP query parsing with size and field limits."""
import re
from urllib.parse import parse_qsl

def parse_query(query: str, *, max_bytes: int = 8192, max_fields: int = 100) -> dict[str, list[str]]:
    if any(type(n) is not int or n < 1 for n in (max_bytes, max_fields)):
        raise ValueError("limits must be positive integers")
    if len(query.encode("utf-8")) > max_bytes:
        raise ValueError("query too large")
    if re.search(r"%(?![0-9a-fA-F]{2})", query):
        raise ValueError("invalid percent escape")
    result: dict[str, list[str]] = {}
    for key, value in parse_qsl(query, keep_blank_values=True, strict_parsing=True,
                                encoding="utf-8", errors="strict", max_num_fields=max_fields):
        if not key:
            raise ValueError("empty query key")
        result.setdefault(key, []).append(value)
    return result

def single_value(params: dict[str, list[str]], key: str, default: str | None = None) -> str | None:
    values = params.get(key)
    if values is None:
        return default
    if len(values) != 1:
        raise ValueError(f"expected one value for {key}")
    return values[0]
