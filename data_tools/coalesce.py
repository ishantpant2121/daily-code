"""Populate a derived field from the first present non-None source."""
def coalesce_rows(rows, *, sources, target, default=None):
    names = tuple(sources)
    if not names:
        raise ValueError("at least one source is required")
    for row in rows:
        selected = next((row[field] for field in names
                         if field in row and row[field] is not None), default)
        yield {**row, target: selected}
