import re
def byte_range(header, size):
    if size <= 0: raise ValueError("empty representation")
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)",header)
    if not match: raise ValueError("invalid range")
    a,b=match.groups()
    if not a:
        if not b or int(b)==0: raise ValueError("invalid suffix")
        return max(0,size-int(b)),size-1
    start=int(a)
    end=min(size-1,int(b)) if b else size-1
    if start>end: raise ValueError("unsatisfiable range")
    return start,end
