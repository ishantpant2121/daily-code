import re
def bearer_token(value):
    match=re.fullmatch(r"Bearer +([A-Za-z0-9._~+/-]+=*)",value,re.IGNORECASE)
    if not match: raise ValueError("invalid bearer credentials")
    return match.group(1)
