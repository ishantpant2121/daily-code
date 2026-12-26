"""Read a finite iterable of byte chunks with bounded and exact size checks."""
from collections.abc import Iterable
from .json_body import parse_request


def collect_body(chunks: Iterable[bytes], *, limit: int = 65536,
                 expected_length: int | None = None) -> bytes:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be positive")
    if expected_length is not None and (
        type(expected_length) is not int or not 0 <= expected_length <= limit
    ):
        raise ValueError("invalid expected body length")
    buffer = bytearray()
    bound = limit if expected_length is None else expected_length
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise TypeError("body chunks must be bytes")
        if len(chunk) > bound - len(buffer):
            raise ValueError("body too large for allowed length")
        buffer.extend(chunk)
    if expected_length is not None and len(buffer) != expected_length:
        raise ValueError("incomplete body")
    return bytes(buffer)


def parse_stream(chunks: Iterable[bytes], *, limit: int = 65536,
                 expected_length: int | None = None) -> dict:
    return parse_request(collect_body(chunks, limit=limit, expected_length=expected_length), limit=limit)
