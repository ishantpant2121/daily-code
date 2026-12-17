"""Iterate JSON object records from a binary file with line-numbered errors."""
from typing import BinaryIO, Iterator
from .json_body import parse_request

class RecordError(ValueError):
    def __init__(self, line: int, reason: str):
        super().__init__(f"line {line}: {reason}")
        self.line = line

def iter_records(stream: BinaryIO, *, max_bytes: int = 65536) -> Iterator[dict]:
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    line = 0
    while True:
        raw = stream.readline(max_bytes + 2)
        if not raw: break
        line += 1
        body = raw[:-1] if raw.endswith(b"\n") else raw
        if raw.endswith(b"\r\n"): body = body[:-1]
        if len(body) > max_bytes:
            raise RecordError(line, "record too large")
        if not body.strip(): continue
        try:
            yield parse_request(body, limit=max_bytes)
        except ValueError as exc:
            raise RecordError(line, "invalid JSON object") from exc
