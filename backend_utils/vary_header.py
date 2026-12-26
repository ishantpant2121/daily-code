"""Merge HTTP Vary field names case-insensitively without accepting invalid fields."""
from .http_headers import normalize_headers


def merge_vary(*values):
    names = {}
    wildcard = False
    for value in values:
        for name in value.split(","):
            name = name.strip(" \t")
            if not name:
                continue
            if name == "*":
                wildcard = True
            else:
                normalize_headers([(name, "")])
                names.setdefault(name.lower(), name)
    return "*" if wildcard else ", ".join(names.values())
