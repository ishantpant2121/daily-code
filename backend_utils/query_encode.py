from urllib.parse import urlencode
def encode_query(params):
    pairs=[]
    for key,values in params.items():
        if not isinstance(key,str) or not key or isinstance(values,str): raise ValueError("invalid fields")
        for value in values:
            if not isinstance(value,str): raise ValueError("invalid value")
            pairs.append((key,value))
    return urlencode(pairs)
