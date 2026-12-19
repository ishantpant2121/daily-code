def permits_body(method,status):
    return method!="HEAD" and not (100<=status<200 or status in (204,205,304) or method=="CONNECT" and 200<=status<300)
