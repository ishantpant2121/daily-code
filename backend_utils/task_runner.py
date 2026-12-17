"""Sequential task runner that skips dependents of failed work."""
from dataclasses import dataclass
from collections.abc import Callable, Iterable, Mapping
from typing import Any
from .task_graph import plan_tasks

@dataclass(frozen=True)
class Outcome:
    status: str
    value: Any = None
    error: Exception | None = None

def run_tasks(actions: Mapping[str, Callable[[],Any]],
              prerequisites: Mapping[str, Iterable[str]]) -> dict[str,Outcome]:
    if actions.keys() != prerequisites.keys():
        raise ValueError("actions and prerequisite names must match")
    deps = {name: tuple(required) for name,required in prerequisites.items()}
    order = plan_tasks(deps)
    outcomes: dict[str,Outcome] = {}
    for name in order:
        if any(outcomes[d].status != "success" for d in deps[name]):
            outcomes[name] = Outcome("skipped")
            continue
        try:
            outcomes[name] = Outcome("success",value=actions[name]())
        except Exception as exc:
            outcomes[name] = Outcome("failed",error=exc)
    return outcomes
