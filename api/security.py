"""Authentication, per-key rate limiting, and a bounded job queue.

All three are in-process. That is correct for one API process (the Docker
setup runs one). Running several processes behind a load balancer would need
the rate-limit buckets and the job table in a shared store such as Redis.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from fastapi import Header, HTTPException, Request

from . import settings, store

# ------------------------------------------------------------------ auth


def current_owner(request: Request, x_api_key: str | None = Header(None)) -> str:
    """FastAPI dependency: the owner of the presented API key."""
    if not settings.auth_enabled():
        return "local"
    owner = store.owner_for_key(x_api_key)
    if owner is None:
        store.audit("auth", "denied", target=request.url.path,
                    detail="missing key" if not x_api_key else f"unknown key {x_api_key[:8]}")
        raise HTTPException(status_code=401, detail="Missing or invalid API key (header X-API-Key).",
                            headers={"WWW-Authenticate": "ApiKey"})
    return owner


# ------------------------------------------------------------ rate limits

# Cost of one call, in units of the per-minute budget. Model fitting costs more.
COSTS = {"risk": 2, "optimize": 3, "stress": 2, "forecast": 6, "regimes": 6, "check": 6, "crud": 1,
         "ask": 8}   # a paid Claude call: pricier than /forecast


@dataclass
class _Bucket:
    tokens: float
    updated: float


class RateLimiter:
    """Token bucket per owner: `rate` units per minute, bursts up to `rate`."""

    def __init__(self):
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()

    def take(self, owner: str, cost: float) -> None:
        rate = settings.rate_per_minute()
        now = time.monotonic()
        with self._lock:
            b = self._buckets.get(owner) or _Bucket(rate, now)
            b.tokens = min(rate, b.tokens + (now - b.updated) * rate / 60)
            b.updated = now
            if b.tokens < cost:
                wait = (cost - b.tokens) * 60 / rate
                self._buckets[owner] = b
                raise HTTPException(status_code=429, detail="Rate limit reached. Try again shortly.",
                                    headers={"Retry-After": str(max(1, round(wait)))})
            b.tokens -= cost
            self._buckets[owner] = b

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


limiter = RateLimiter()


# ---------------------------------------------------------------- job queue

@dataclass
class Job:
    id: str
    owner: str
    kind: str
    created: float
    future: Future
    finished: float | None = None
    meta: dict = field(default_factory=dict)


class JobQueue:
    """A bounded pool of worker threads shared by every heavy computation, so
    at most `workers` run at once and at most `max_queued` wait. Synchronous
    endpoints and background jobs use the same pool, so total load is capped
    either way. Finished jobs are kept for `keep_seconds`."""

    def __init__(self, workers: int | None = None, max_queued: int | None = None,
                 keep_seconds: int = 3600):
        self.workers = workers or int(os.environ.get("RISKKIT_WORKERS", "4"))
        self.max_queued = max_queued or int(os.environ.get("RISKKIT_MAX_QUEUED", "50"))
        self.keep = keep_seconds
        self._pool = ThreadPoolExecutor(self.workers, thread_name_prefix="riskkit")
        self._jobs: dict[str, Job] = {}
        self._pending = 0
        self._lock = threading.Lock()

    def submit(self, owner: str, kind: str, fn, *args) -> Job:
        with self._lock:
            self._prune()
            if self._pending >= self.workers + self.max_queued:
                raise HTTPException(status_code=503, detail="Server busy: too many calculations queued.",
                                    headers={"Retry-After": "10"})
            self._pending += 1
        job = Job(uuid.uuid4().hex, owner, kind, time.time(), Future())

        def run():
            try:
                return fn(*args)
            finally:
                with self._lock:
                    self._pending -= 1
                    job.finished = time.time()

        job.future = self._pool.submit(run)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str, owner: str) -> Job | None:
        with self._lock:
            j = self._jobs.get(job_id)
        return j if j is not None and j.owner == owner else None

    def _prune(self) -> None:
        cutoff = time.time() - self.keep
        for k in [k for k, j in self._jobs.items() if j.finished and j.finished < cutoff]:
            del self._jobs[k]


jobs = JobQueue()
