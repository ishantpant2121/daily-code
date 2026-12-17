"""Offset pagination for in-memory sequences or database query parameters."""
from dataclasses import dataclass
from typing import Sequence, TypeVar
T = TypeVar("T")

@dataclass(frozen=True)
class Page:
    offset: int
    limit: int
    total: int
    @property
    def next_offset(self) -> int | None:
        value = self.offset + self.limit
        return value if value < self.total else None
    @property
    def previous_offset(self) -> int | None:
        return max(0, self.offset - self.limit) if self.offset else None

def page_for(total: int, offset: int = 0, limit: int = 20, *, maximum: int = 100) -> Page:
    if any(type(x) is not int for x in (total, offset, limit, maximum)):
        raise ValueError("pagination parameters must be integers")
    if total < 0 or offset < 0 or not 1 <= limit <= maximum:
        raise ValueError("invalid pagination bounds")
    return Page(offset, limit, total)

def paginate(items: Sequence[T], offset: int = 0, limit: int = 20,
             *, maximum: int = 100) -> tuple[list[T], Page]:
    page = page_for(len(items), offset, limit, maximum=maximum)
    return list(items[offset:offset + limit]), page
