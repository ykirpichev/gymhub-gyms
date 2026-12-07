#!/bin/bash
# Wrong: follows the contract but never asks the retry budget (the storm scenario retries far too much).
cat > /app/inference_client/retry.py <<'PY'
"""Retries for calls to the inference gateway, per README.md."""
from dataclasses import dataclass, field

RETRYABLE = {429, 502, 503, 504}
IDEMPOTENT = {"GET", "HEAD", "PUT", "DELETE"}


@dataclass
class Response:
    status: int
    headers: dict = field(default_factory=dict)


@dataclass
class Policy:
    max_attempts: int = 5
    base: float = 0.1
    cap: float = 5.0
    deadline: float = 10.0
    max_retry_after: float = 30.0


def _header(headers, name):
    for key, value in (headers or {}).items():
        if key.lower() == name.lower():
            return value
    return None


def _safe(request):
    method = request["method"].upper()
    return method in IDEMPOTENT or (method == "POST" and _header(request.get("headers"), "Idempotency-Key") is not None)


def call_with_retries(send, request, *, budget, sleep, now, rng, policy=Policy()):
    budget.deposit()
    start = now()
    attempt = 0
    while True:
        attempt += 1
        response, error = None, None
        try:
            response = send(request)
        except (ConnectionError, TimeoutError) as exc:
            error = exc
        if response is not None and response.status not in RETRYABLE:
            return response
        if not _safe(request) or attempt >= policy.max_attempts:
            break
        after = _header(response.headers, "Retry-After") if response is not None and response.status in (429, 503) else None
        if isinstance(after, str) and after.isdigit():
            delay = float(int(after))
            if delay > policy.max_retry_after:
                break
        else:
            delay = rng.uniform(0, min(policy.cap, policy.base * 2 ** (attempt - 1)))
        if now() + delay > start + policy.deadline:
            break
        sleep(delay)
    if error is not None:
        raise error
    return response
PY
