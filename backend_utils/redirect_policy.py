from .request_target import split_target
from urllib.parse import unquote
def local_redirect(target):
    split_target(target)
    decoded=unquote(target)
    if decoded.startswith("//") or "\\" in decoded or any(ord(c)<32 for c in decoded): raise ValueError("unsafe redirect")
    return target
