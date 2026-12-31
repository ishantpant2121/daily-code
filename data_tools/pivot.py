"""Build a sparse pivot mapping using finite numeric sums."""
import math

def pivot_sum(records, *, index, column, value):
    cells = {}
    for record in records:
        key, field = record[index], record[column]
        number = float(record[value])
        if not math.isfinite(number):
            raise ValueError("measure must be finite")
        row = cells.setdefault(key, {})
        total = row.get(field, 0.0) + number
        if not math.isfinite(total):
            raise OverflowError("pivot sum exceeds float range")
        row[field] = total
    return cells
