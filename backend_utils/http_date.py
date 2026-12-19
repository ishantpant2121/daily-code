from datetime import timezone
from email.utils import format_datetime, parsedate_to_datetime
def http_date(value):
    if value.utcoffset() is None: raise ValueError("timezone required")
    return format_datetime(value.astimezone(timezone.utc),usegmt=True)
def parse_http_date(value):
    result=parsedate_to_datetime(value)
    if result is None or result.utcoffset() is None: raise ValueError("timezone required")
    return result.astimezone(timezone.utc)
