"""Opaque signed offset cursors; not encryption or authorization tokens."""
import base64
import binascii
import hashlib
import hmac
import json
import re
from .json_body import parse_request
_SAFE = re.compile(r"[A-Za-z0-9_-]+")

def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")

def _decode(text: str) -> bytes:
    if not _SAFE.fullmatch(text): raise ValueError("invalid cursor encoding")
    try:
        data = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except binascii.Error as exc:
        raise ValueError("invalid cursor encoding") from exc
    if _encode(data) != text: raise ValueError("noncanonical cursor encoding")
    return data

class CursorCodec:
    def __init__(self, secret: bytes):
        if not isinstance(secret, bytes) or len(secret) < 32:
            raise ValueError("use at least 32 random secret bytes")
        self._secret = secret

    def encode(self, offset: int, scope: str) -> str:
        if type(offset) is not int or not 0 <= offset < 2**63 or not isinstance(scope,str) or not scope:
            raise ValueError("invalid cursor data")
        payload = json.dumps({"v":1,"offset":offset,"scope":scope},
                             separators=(",",":"),ensure_ascii=True).encode("ascii")
        if len(payload) > 1024: raise ValueError("cursor payload too large")
        return _encode(payload) + "." + _encode(hmac.digest(self._secret,payload,"sha256"))

    def decode(self, token: str, scope: str) -> int:
        if len(token) > 1500 or token.count(".") != 1: raise ValueError("invalid cursor")
        body, signature = map(_decode,token.split("."))
        if len(body)>1024 or not hmac.compare_digest(signature,hmac.digest(self._secret,body,"sha256")):
            raise ValueError("invalid cursor signature")
        item = parse_request(body,limit=1024)
        offset = item.get("offset")
        if set(item)!={"v","offset","scope"} or type(item["v"]) is not int or item["v"]!=1 or item["scope"]!=scope:
            raise ValueError("cursor scope or version mismatch")
        if type(offset) is not int or not 0 <= offset < 2**63:
            raise ValueError("invalid cursor offset")
        return offset
