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


def task_layers(tasks: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Group independent tasks into deterministic prerequisite-complete waves."""
    deps = {name: tuple(required) for name, required in tasks.items()}
    order = plan_tasks(deps)
    depths = {}
    layers: list[list[str]] = []
    for name in order:
        depth = max((depths[d] + 1 for d in deps[name]), default=0)
        depths[name] = depth
        if depth == len(layers):
            layers.append([])
        layers[depth].append(name)
    return [sorted(layer) for layer in layers]


def affected_tasks(tasks: Mapping[str, Iterable[str]], changed: Iterable[str]) -> list[str]:
    """Return changed tasks and downstream dependents in prerequisite order.

    Dependencies outside the impacted set are assumed to have valid cached outputs.
    """
    deps = {name: tuple(required) for name, required in tasks.items()}
    order = plan_tasks(deps)
    impacted = set(changed)
    unknown = impacted - deps.keys()
    if unknown:
        raise ValueError(f"unknown changed tasks: {sorted(unknown)}")
    for name in order:
        if any(required in impacted for required in deps[name]):
            impacted.add(name)
    return [name for name in order if name in impacted]
