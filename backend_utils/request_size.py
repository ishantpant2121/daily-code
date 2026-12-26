import re
def content_length(values, maximum):
    if type(maximum) is not int or maximum < 0: raise ValueError("invalid maximum")
    values=list(values)
    if not values: return None
    if len(values)!=1 or not isinstance(values[0],str) or not re.fullmatch(r"[0-9]{1,20}",values[0]):
        raise ValueError("invalid content length")
    size=int(values[0])
    if size>maximum: raise ValueError("body too large")
    return size
