"""Retries for calls to the inference gateway."""
from dataclasses import dataclass, field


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


def call_with_retries(send, request, *, budget, sleep, now, rng, policy=Policy()):
    attempt = 0
    while True:
        try:
            response = send(request)
        except Exception:
            if attempt >= policy.max_attempts:
                raise
        else:
            if response.status < 500 or attempt >= policy.max_attempts:
                return response
        attempt += 1
        sleep(0.1 * attempt)
