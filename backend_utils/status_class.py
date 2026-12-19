def status_class(status):
    if type(status) is not int or not 100<=status<=599: raise ValueError("invalid status")
    return ("informational","success","redirect","client_error","server_error")[status//100-1]
