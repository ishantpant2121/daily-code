"""Compose HTTP request metadata checks with strict JSON object parsing."""
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from .body_stream import parse_stream
from .content_type import parse_content_type
from .header_lookup import singleton_header
from .request_validation import validate_request


@dataclass(frozen=True)
class JsonRequest:
    method: str
    path: str
    query: str
    body: dict[str, Any]


def parse_json_http_request(method: str, target: str, headers: Iterable[tuple[str, str]],
                            chunks: Iterable[bytes], *, limit: int = 65536) -> JsonRequest:
    """Validate metadata before reading any body, then check exact declared length."""
    fields = list(headers)
    metadata = validate_request(method, target, fields, maximum=limit)
    content_type = singleton_header(fields, "Content-Type")
    if content_type is None:
        raise ValueError("missing Content-Type")
    media, parameters = parse_content_type(content_type)
    if media != "application/json" and not (media.startswith("application/") and media.endswith("+json")):
        raise ValueError("expected JSON media type")
    if "charset" in parameters and parameters["charset"].lower() != "utf-8":
        raise ValueError("JSON body must use UTF-8")
    body = parse_stream(chunks, limit=limit, expected_length=metadata["length"])
    return JsonRequest(metadata["method"], metadata["path"], metadata["query"], body)
