import re
_TOKEN=r"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
def media_type(value):
    base=value.split(";",1)[0].strip().lower()
    if not re.fullmatch(_TOKEN+"/"+_TOKEN,base): raise ValueError("invalid media type")
    return base
