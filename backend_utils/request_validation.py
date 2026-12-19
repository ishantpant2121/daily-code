from .http_headers import normalize_headers
from .request_method import request_method
from .request_target import split_target
from .request_size import content_length
def validate_request(method,target,headers,maximum=65536):
    fields=normalize_headers(headers)
    path,query=split_target(target)
    if "transfer-encoding" in fields: raise ValueError("transfer encoding must be handled upstream")
    return {"method":request_method(method),"path":path,"query":query,"length":content_length(fields.get("content-length",[]),maximum)}
