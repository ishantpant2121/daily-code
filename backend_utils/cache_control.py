def cache_control(max_age=0, private=True, no_store=False):
    if type(max_age) is not int or max_age<0: raise ValueError("invalid max age")
    return "no-store" if no_store else ("private" if private else "public")+f", max-age={max_age}"
