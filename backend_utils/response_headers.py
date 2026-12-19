from .content_disposition import attachment
from .content_type import media_type
def download_headers(name,kind,size):
    if type(size) is not int or size<0: raise ValueError("invalid size")
    return {"Content-Disposition":attachment(name),"Content-Type":media_type(kind),"Content-Length":str(size),"X-Content-Type-Options":"nosniff"}
