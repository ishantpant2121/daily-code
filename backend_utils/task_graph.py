"""Stable topological ordering for task names and explicit prerequisites."""
from collections.abc import Iterable, Mapping
import heapq
def plan_tasks(tasks: Mapping[str, Iterable[str]]) -> list[str]:
    deps = {name: set(required) for name, required in tasks.items()}
    unknown = set().union(*deps.values()) - deps.keys() if deps else set()
    if unknown: raise ValueError(f"unknown tasks: {sorted(unknown)}")
    reverse: dict[str,set[str]] = {name:set() for name in deps}
    for name, required in deps.items():
        for predecessor in required: reverse[predecessor].add(name)
    ready=[name for name, required in deps.items() if not required]
    heapq.heapify(ready)
    order=[]
    while ready:
        name=heapq.heappop(ready)
        order.append(name)
        for successor in reverse[name]:
            deps[successor].remove(name)
            if not deps[successor]: heapq.heappush(ready,successor)
    if len(order)!=len(deps):
        raise ValueError("cyclic prerequisites prevent a complete plan")
    return order
