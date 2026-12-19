def safe_filename(name):
    if not name or name in (".","..") or any(c in name for c in "/\\") or any(ord(c)<32 or ord(c)==127 for c in name):
        raise ValueError("invalid filename")
    return name
