import base64
import binascii
def basic_credentials(value):
    scheme,sep,token=value.partition(" ")
    if scheme.lower()!="basic" or not sep or len(token)>4096: raise ValueError("invalid credentials")
    try: raw=base64.b64decode(token,validate=True).decode("utf-8")
    except (ValueError,binascii.Error) as exc: raise ValueError("invalid credentials") from exc
    user,sep,password=raw.partition(":")
    if not sep or any(ord(c)<32 or ord(c)==127 for c in raw): raise ValueError("invalid credentials")
    return user,password
