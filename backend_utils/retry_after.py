"""Parse HTTP Retry-After for clients, capping delays to a caller's wait budget."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import re

def retry_after(value: str, *, now: datetime, maximum: float = 300) -> float:
    if now.utcoffset() is None or not math.isfinite(maximum) or maximum < 0:
        raise ValueError("now must be timezone-aware and maximum finite")
    value=value.strip()
    if len(value)>128: raise ValueError("retry header too long")
    if re.fullmatch(r"[0-9]+",value):
        return min(float(maximum),int(value))
    try:
        target=parsedate_to_datetime(value)
        if target is None or target.utcoffset() is None: raise ValueError
        seconds=(target.astimezone(timezone.utc)-now.astimezone(timezone.utc)).total_seconds()
    except (TypeError,ValueError,OverflowError) as exc:
        raise ValueError("invalid Retry-After") from exc
    return min(maximum,max(0,seconds))
