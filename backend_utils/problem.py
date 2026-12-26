"""Build JSON-compatible error documents following RFC 9457 field conventions."""
from http import HTTPStatus
from typing import Any

def problem(status: int, *, title: str | None = None, detail: str | None = None,
            type_uri: str = "about:blank", instance: str | None = None,
            extensions: dict[str, Any] | None = None) -> dict[str, Any]:
    if type(status) is not int or not 400 <= status <= 599:
        raise ValueError("problem status must be a client or server error")
    if title is None:
        try:
            title = HTTPStatus(status).phrase
        except ValueError:
            title = "HTTP error"
    result = {"type": type_uri, "title": title, "status": status}
    if detail is not None: result["detail"] = detail
    if instance is not None: result["instance"] = instance
    if extensions:
        if {"type","title","status","detail","instance"} & extensions.keys():
            raise ValueError("extension conflicts with standard field")
        result.update(extensions)
    return result


def problem_response(status: int, **fields) -> tuple[int, bytes, dict[str, str]]:
    """Build status, UTF-8 body and headers for an HTTP Problem Details response."""
    from .json_response import json_response
    body, headers = json_response(problem(status, **fields))
    headers["Content-Type"] = "application/problem+json"
    headers["Cache-Control"] = "no-store"
    return status, body, headers
