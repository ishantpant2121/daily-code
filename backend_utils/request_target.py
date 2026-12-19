from urllib.parse import urlsplit
def split_target(target):
    if not target.startswith("/") or target.startswith("//") or "#" in target or any(ord(c)<=32 or ord(c)==127 for c in target): raise ValueError("invalid target")
    u=urlsplit(target)
    return u.path,u.query
