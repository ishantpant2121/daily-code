"""Run synchronous readiness checks; callers must bound external I/O."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import time

@dataclass(frozen=True)
class Check:
    ready: bool
    elapsed_ms: float

@dataclass(frozen=True)
class Readiness:
    checks: dict[str,Check]
    @property
    def ready(self) -> bool:
        return all(check.ready for check in self.checks.values())
    def document(self) -> dict:
        return {"ready":self.ready,"checks":{
            name:{"ready":check.ready,"elapsed_ms":check.elapsed_ms}
            for name,check in self.checks.items()}}

def check_readiness(probes: Mapping[str,Callable[[],bool]], *, clock=time.monotonic) -> Readiness:
    results={}
    for name,probe in probes.items():
        start=clock()
        try:
            ready=probe() is True
        except Exception:
            ready=False
        results[name]=Check(ready,round(max(0,clock()-start)*1000,3))
    return Readiness(results)
