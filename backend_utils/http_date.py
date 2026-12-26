from datetime import timezone
from email.utils import format_datetime, parsedate_to_datetime
def http_date(value):
    if value.utcoffset() is None: raise ValueError("timezone required")
    return format_datetime(value.astimezone(timezone.utc),usegmt=True)
def parse_http_date(value):
    result=parsedate_to_datetime(value)
    if result is None or result.utcoffset() is None: raise ValueError("timezone required")
    return result.astimezone(timezone.utc)


def not_modified_since(header: str, last_modified) -> bool:
    """Evaluate a date validator for GET/HEAD when If-None-Match is absent.

    Malformed date headers are ignored. Last-modified timestamps are rounded
    down to whole UTC seconds, matching their HTTP representation.
    """
    if last_modified.utcoffset() is None:
        raise ValueError("timezone required")
    try:
        requested = parse_http_date(header)
    except (ValueError, TypeError, OverflowError):
        return False
    modified = last_modified.astimezone(timezone.utc).replace(microsecond=0)
    return modified <= requested
