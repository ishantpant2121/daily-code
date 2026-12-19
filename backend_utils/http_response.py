from .response_body import permits_body
from .status_class import status_class
def prepare_response(method,status,body):
    status_class(status)
    if not permits_body(method,status):
        return b"",({"Content-Length":str(len(body))} if method=="HEAD" and status not in (204,205,304) and status>=200 else {})
    return body,{"Content-Length":str(len(body))}
