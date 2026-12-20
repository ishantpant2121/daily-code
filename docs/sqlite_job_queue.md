# Durable SQLite work queue

Use one SQLite connection per worker and instantiate `JobQueue` with it.
The queue uses explicit transaction scopes and leases. A job may be delivered
again after a worker crashes, so handlers must tolerate duplicate execution.
A successful handler is not guaranteed to be acknowledged if the process
crashes before completion.

## Lifecycle

1. `enqueue(payload, delay=0)` persists a string payload. New IDs are
   monotonically allocated by the upgraded queue; stop older workers before
   upgrading. IDs deleted before the upgrade cannot be reconstructed.
2. `claim(lease_seconds=60)` returns a job and an ownership token. Only the
   holder of a live token may acknowledge, renew or reschedule it.
3. `renew(job, lease_seconds=60)` can extend a live lease, without shortening
   a longer existing deadline.
4. `retry(job, delay=5)` releases the lease, preserves the attempt counter,
   and lets another worker claim after the delay.
5. `complete(job)` deletes a successfully handled job; a false result means
   ownership has been lost. Do not mistake it for an acknowledgment.
6. `cancel(id)` removes a waiting or expired job, not a live lease.

`counts()` reports ready, delayed, and leased jobs. `next_ready_at()`
returns an absolute clock reading for the next potential claim, or None.
Polling hints can become stale if another worker enqueues or claims work.
Cap any sleep and recheck the database. Use a consistent clock across
workers; wall-clock changes may affect scheduling.

The queue is a learning utility, not a distributed exactly-once guarantee.
Use bounded SQLite busy timeouts and idempotent handlers. Do not use a
connection with an already active transaction for queue methods.
The separate `savepoint` helper supports nested database operations; releasing
an inner savepoint does not commit the outer transaction.

Run the deterministic example from the repository root:

    python -m examples.queue_lifecycle

Reference: [SQLite savepoint semantics](https://www.sqlite.org/lang_savepoint.html).
No third-party implementation is copied.
