from .http_headers import normalize_headers
def singleton_header(headers,name,default=None):
    values=normalize_headers(headers).get(name.lower(),[])
    if len(values)>1: raise ValueError("duplicate header")
    return values[0] if values else default
