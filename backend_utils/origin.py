from urllib.parse import urlsplit
def origin(value):
    u=urlsplit(value)
    if u.scheme not in ("http","https") or not u.hostname or u.username is not None or u.path not in ("","/") or u.query or u.fragment: raise ValueError("invalid origin")
    host=u.hostname.lower()
    if ":" in host: host="["+host+"]"
    port=u.port
    return u.scheme+"://"+host+(":"+str(port) if port is not None and port!=(443 if u.scheme=="https" else 80) else "")
