import json
def json_response(value):
    body=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf-8")
    return body,{"Content-Type":"application/json","Content-Length":str(len(body))}
