import re
def request_method(value):
    if not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+",value): raise ValueError("invalid method")
    return value
