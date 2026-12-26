"""Demonstrate a local JSON request handler without running a network service."""
import json
from backend_utils.idempotency import (
    IdempotencyStore, IdempotencyConflict, IdempotencyInProgress, IdempotencyCapacity,
)
from backend_utils.job_queue import JobQueue
from backend_utils.json_http_request import parse_json_http_request
from backend_utils.json_response import json_response
from backend_utils.problem import problem_response


def submit_job(queue: JobQueue, replay: IdempotencyStore, scoped_key: str,
               headers, body: bytes):
    """Return an HTTP-style status, body and headers for a JSON job submission.

    scoped_key must come from authenticated, operation-specific request context.
    This example is deliberately in-process and does not implement authentication.
    """
    try:
        request = parse_json_http_request("POST", "/jobs", headers, [body])
    except ValueError:
        return problem_response(400, detail="Invalid request")
    task = request.body.get("task")
    if not isinstance(task, str) or not task.strip():
        return problem_response(422, detail="Task is required")

    def enqueue():
        return queue.enqueue(json.dumps(request.body, ensure_ascii=True, sort_keys=True))

    try:
        job_id = replay.execute(scoped_key, body, enqueue)
    except IdempotencyConflict:
        return problem_response(409, detail="Conflicting request")
    except IdempotencyInProgress:
        return problem_response(409, detail="Request in progress")
    except IdempotencyCapacity:
        return problem_response(503, detail="Request capacity reached")
    except ValueError:
        return problem_response(400, detail="Invalid request")
    payload, response_headers = json_response({"job_id": job_id})
    return 202, payload, response_headers
