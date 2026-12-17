"""Read a finite iterable of byte chunks without buffering oversized input."""
from collections.abc import Iterable
from .json_body import parse_request

def collect_body(chunks: Iterable[bytes], *, limit: int = 65536) -> bytes:
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be positive")
    buffer = bytearray()
    for chunk in chunks:
        if not isinstance(chunk, bytes):
            raise TypeError("body chunks must be bytes")
        if len(chunk) > limit - len(buffer):
            raise ValueError("body too large")
        buffer.extend(chunk)
    return bytes(buffer)

def parse_stream(chunks: Iterable[bytes], *, limit: int = 65536) -> dict:
    return parse_request(collect_body(chunks, limit=limit), limit=limit)
