from .byte_ranges import byte_range
def range_response(header,size):
    start,end=byte_range(header,size)
    return start,end,{"Content-Range":f"bytes {start}-{end}/{size}","Content-Length":str(end-start+1),"Accept-Ranges":"bytes"}
