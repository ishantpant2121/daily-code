from .origin import origin
def cors_headers(value, allowed):
    normalized=origin(value)
    if normalized not in {origin(x) for x in allowed}: return {}
    return {"Access-Control-Allow-Origin":normalized,"Vary":"Origin"}
