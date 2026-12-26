"""Construct host-only Set-Cookie fields with explicit security attributes."""
from .cookies import _NAME, _VALUE


def set_cookie(name: str, value: str, *, path: str = "/", secure: bool = True,
               http_only: bool = True, same_site: str = "Lax",
               max_age: int | None = None) -> str:
    """Return one cookie field; never add Domain (the cookie is host-only)."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("invalid cookie name")
    if not isinstance(value, str) or not _VALUE.fullmatch(value):
        raise ValueError("invalid cookie value")
    if (not isinstance(path, str) or not path.startswith("/")
            or any(ord(c) < 32 or ord(c) >= 127 or c == ";" for c in path)):
        raise ValueError("invalid cookie path")
    if type(secure) is not bool or type(http_only) is not bool:
        raise ValueError("cookie flags must be boolean")
    if same_site not in ("Lax", "Strict", "None"):
        raise ValueError("invalid SameSite")
    if (same_site == "None" or name.startswith(("__Secure-", "__Host-"))) and not secure:
        raise ValueError("cookie requires Secure")
    if name.startswith("__Host-") and path != "/":
        raise ValueError("host prefix requires root path")
    if max_age is not None and (type(max_age) is not int or not 0 <= max_age <= 2**31 - 1):
        raise ValueError("invalid maximum age")
    fields = [f"{name}={value}", f"Path={path}", f"SameSite={same_site}"]
    if max_age is not None:
        fields.append(f"Max-Age={max_age}")
    if secure:
        fields.append("Secure")
    if http_only:
        fields.append("HttpOnly")
    return "; ".join(fields)
