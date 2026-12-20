"""Demonstrate a retry, heartbeat, and successful acknowledgment."""
import sqlite3
from backend_utils.job_queue import JobQueue


def run_demo():
    now = [0.0]
    db = sqlite3.connect(":memory:")
    try:
        queue = JobQueue(db, clock=lambda: now[0])
        item_id = queue.enqueue("generate-report")
        first = queue.claim(lease_seconds=10)
        if not queue.retry(first, delay=3):
            raise RuntimeError("lost lease before retry")
        now[0] = queue.next_ready_at()
        second = queue.claim(lease_seconds=10)
        if not queue.renew(second, lease_seconds=20):
            raise RuntimeError("lost lease before renewal")
        if not queue.complete(second):
            raise RuntimeError("lost lease before completion")
        return item_id, second.attempts, queue.counts().total
    finally:
        db.close()


if __name__ == "__main__":
    print("job_id, attempts, remaining:", run_demo())
