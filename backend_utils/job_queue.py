"""Small durable at-least-once job queue; handlers must be idempotent."""
import math
import sqlite3
import time
import uuid
from dataclasses import dataclass
from .transaction import transaction

@dataclass(frozen=True)
class Job:
    id: int
    payload: str
    lease: str
    attempts: int

@dataclass(frozen=True)
class QueueCounts:
    ready: int
    delayed: int
    leased: int

    @property
    def total(self) -> int:
        return self.ready + self.delayed + self.leased


class JobQueue:
    def __init__(self, connection: sqlite3.Connection, *, clock=time.time):
        self.db,self.clock=connection,clock
        with transaction(connection,immediate=True):
            connection.execute("""CREATE TABLE IF NOT EXISTS backend_jobs (
                id INTEGER PRIMARY KEY, payload TEXT NOT NULL, available REAL NOT NULL,
                lease TEXT, lease_until REAL, attempts INTEGER NOT NULL DEFAULT 0)""")
            connection.execute("CREATE INDEX IF NOT EXISTS backend_jobs_available_id ON backend_jobs(available,id)")
            connection.execute("""CREATE TABLE IF NOT EXISTS backend_job_sequence (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), last_id INTEGER NOT NULL)""")
            connection.execute("""INSERT OR IGNORE INTO backend_job_sequence(singleton,last_id)
                SELECT 1, COALESCE(MAX(id),0) FROM backend_jobs""")

    def _now(self):
        now=self.clock()
        if not math.isfinite(now): raise ValueError("invalid current time")
        return now

    @staticmethod
    def _deadline(now, duration, *, allow_zero=False):
        if not math.isfinite(duration) or duration < 0 or (duration == 0 and not allow_zero):
            raise ValueError("invalid duration")
        deadline = now + duration
        if not math.isfinite(deadline) or (duration > 0 and deadline <= now):
            raise ValueError("duration cannot be represented by the clock")
        return deadline

    def enqueue(self, payload: str, *, delay: float = 0) -> int:
        with transaction(self.db,immediate=True):
            now=self._now()
            available = self._deadline(now, delay, allow_zero=True)
            last_id = self.db.execute("SELECT last_id FROM backend_job_sequence WHERE singleton=1").fetchone()[0]
            existing = self.db.execute("SELECT COALESCE(MAX(id),0) FROM backend_jobs").fetchone()[0]
            job_id = max(last_id, existing) + 1
            if job_id > 2**63 - 1:
                raise OverflowError("job identifier space exhausted")
            self.db.execute("INSERT INTO backend_jobs(id,payload,available) VALUES (?,?,?)", (job_id,payload,available))
            self.db.execute("UPDATE backend_job_sequence SET last_id=? WHERE singleton=1", (job_id,))
            return job_id

    def enqueue_many(self, payloads, *, delay: float = 0) -> list[int]:
        """Insert a finite batch atomically, returning IDs in input order."""
        records = list(payloads)
        if not all(isinstance(payload, str) for payload in records):
            raise ValueError("payloads must be strings")
        if not records:
            return []
        with transaction(self.db, immediate=True):
            available = self._deadline(self._now(), delay, allow_zero=True)
            last_id = self.db.execute(
                "SELECT last_id FROM backend_job_sequence WHERE singleton=1").fetchone()[0]
            existing = self.db.execute("SELECT COALESCE(MAX(id),0) FROM backend_jobs").fetchone()[0]
            first = max(last_id, existing) + 1
            last = first + len(records) - 1
            if last > 2**63 - 1:
                raise OverflowError("job identifier space exhausted")
            ids = list(range(first, last + 1))
            self.db.executemany("INSERT INTO backend_jobs(id,payload,available) VALUES (?,?,?)",
                                ((job_id, payload, available) for job_id, payload in zip(ids, records)))
            self.db.execute("UPDATE backend_job_sequence SET last_id=? WHERE singleton=1", (last,))
            return ids

    def claim(self, *, lease_seconds: float = 60) -> Job | None:
        with transaction(self.db,immediate=True):
            now=self._now()
            deadline = self._deadline(now, lease_seconds)
            row=self.db.execute("""SELECT id,payload,attempts FROM backend_jobs
                WHERE available<=? AND (lease IS NULL OR lease_until<=?)
                ORDER BY available,id LIMIT 1""",(now,now)).fetchone()
            if row is None: return None
            job_id,payload,attempts=row
            token=uuid.uuid4().hex
            self.db.execute("UPDATE backend_jobs SET lease=?,lease_until=?,attempts=attempts+1 WHERE id=?",
                            (token,deadline,job_id))
            return Job(job_id,payload,token,attempts+1)

    def complete(self, job: Job) -> bool:
        with transaction(self.db,immediate=True):
            result=self.db.execute("DELETE FROM backend_jobs WHERE id=? AND lease=? AND lease_until>?",
                                   (job.id,job.lease,self._now()))
            return result.rowcount==1

    def renew(self, job: Job, *, lease_seconds: float = 60) -> bool:
        """Extend a live lease to at least now + lease_seconds.

        An expired or replaced token cannot be renewed.
        """
        with transaction(self.db, immediate=True):
            now = self._now()
            deadline = self._deadline(now, lease_seconds)
            result = self.db.execute(
                """UPDATE backend_jobs SET lease_until=MAX(lease_until, ?)
                   WHERE id=? AND lease=? AND lease_until>?""",
                (deadline, job.id, job.lease, now),
            )
            return result.rowcount == 1

    def retry(self, job: Job, *, delay: float = 0) -> bool:
        """Release a live lease and reschedule its job without resetting attempts."""
        with transaction(self.db, immediate=True):
            now = self._now()
            available = self._deadline(now, delay, allow_zero=True)
            result = self.db.execute(
                """UPDATE backend_jobs SET available=?, lease=NULL, lease_until=NULL
                   WHERE id=? AND lease=? AND lease_until>?""",
                (available, job.id, job.lease, now),
            )
            return result.rowcount == 1

    def counts(self) -> QueueCounts:
        """Return a point-in-time breakdown; expired leases count as ready."""
        now = self._now()
        ready, delayed, leased = self.db.execute(
            """SELECT
                COUNT(CASE WHEN available<=? AND (lease IS NULL OR lease_until<=?) THEN 1 END),
                COUNT(CASE WHEN available>? AND (lease IS NULL OR lease_until<=?) THEN 1 END),
                COUNT(CASE WHEN lease IS NOT NULL AND lease_until>? THEN 1 END)
               FROM backend_jobs""",
            (now, now, now, now, now),
        ).fetchone()
        return QueueCounts(ready, delayed, leased)

    def cancel(self, job_id: int) -> bool:
        """Remove a job only when no live worker owns its lease."""
        with transaction(self.db, immediate=True):
            result = self.db.execute(
                """DELETE FROM backend_jobs WHERE id=?
                   AND (lease IS NULL OR lease_until<=?)""",
                (job_id, self._now()),
            )
            return result.rowcount == 1

    def reschedule(self, job_id: int, *, delay: float) -> bool:
        """Change availability only when no live worker owns the job."""
        with transaction(self.db, immediate=True):
            now = self._now()
            available = self._deadline(now, delay, allow_zero=True)
            result = self.db.execute(
                """UPDATE backend_jobs SET available=?, lease=NULL, lease_until=NULL
                   WHERE id=? AND (lease IS NULL OR lease_until<=?)""",
                (available, job_id, now),
            )
            return result.rowcount == 1

    def next_ready_at(self) -> float | None:
        """Return the earliest claimable time, or None for an empty queue.

        A live lease can become claimable after its deadline; this is a hint,
        not a reservation, since other workers may modify the queue.
        """
        now = self._now()
        value = self.db.execute(
            """SELECT MIN(CASE WHEN lease IS NULL THEN available
                         ELSE MAX(available, lease_until) END) FROM backend_jobs"""
        ).fetchone()[0]
        return None if value is None else max(now, value)
