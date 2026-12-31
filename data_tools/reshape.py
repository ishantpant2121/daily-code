"""Unpivot measurement columns into tidy records without mutating input."""
def melt_rows(rows, *, identifiers, measures, name="variable", value="value"):
    ids, fields = tuple(identifiers), tuple(measures)
    if len(set(ids + fields)) != len(ids + fields):
        raise ValueError("identifier and measure fields must be distinct")
    if name == value or name in ids or value in ids:
        raise ValueError("output labels collide with identifiers")
    for row in rows:
        fixed = {field: row[field] for field in ids}
        for field in fields:
            yield {**fixed, name: field, value: row[field]}
