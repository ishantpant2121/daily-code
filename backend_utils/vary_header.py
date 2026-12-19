def merge_vary(*values):
    names={}
    for value in values:
        for name in value.split(","):
            name=name.strip()
            if name=="*": return "*"
            if name: names.setdefault(name.lower(),name)
    return ", ".join(names.values())
