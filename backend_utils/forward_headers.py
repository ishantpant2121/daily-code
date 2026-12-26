"""Strip connection-specific fields before forwarding HTTP request or response metadata."""
from .http_headers import normalize_headers

_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "proxy-connection",
})


def end_to_end_headers(headers) -> list[tuple[str, str]]:
    """Return normalized fields, retaining repeated end-to-end values.

    Connection options can name additional hop-specific fields. This helper
    does not perform message framing or replace trusted proxy authentication.
    """
    fields = normalize_headers(headers)
    excluded = set(_HOP)
    for value in fields.get("connection", []):
        for token in value.split(","):
            token = token.strip(" \t")
            if not token:
                raise ValueError("invalid Connection option")
            normalize_headers([(token, "")])
            excluded.add(token.lower())
    return [(name, value) for name, values in fields.items() if name not in excluded
            for value in values]
