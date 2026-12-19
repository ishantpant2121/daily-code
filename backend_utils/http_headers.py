import re
_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
def normalize_headers(headers):
    result = {}
    for name, value in headers:
        if not _TOKEN.fullmatch(name) or any(ord(c)<32 and c!="\t" or ord(c)==127 for c in value):
            raise ValueError("invalid header")
        result.setdefault(name.lower(), []).append(value.strip(" \t"))
    return result
