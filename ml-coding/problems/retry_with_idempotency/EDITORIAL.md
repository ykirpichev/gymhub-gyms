#### The idea
Two independent mechanisms:

- **Retry with capped exponential backoff.** On a transient error, wait `min(cap, base·2^i)` and try again, up to
  `max_attempts` calls. A permanent error stops at once, because retrying a `ValueError` only repeats it.
- **Idempotency.** Store the final result under the key. A repeat of the same key, which is what a client does when it
  never saw the first response, returns the stored result without running the operation again. That is how payment
  APIs make "charge" safe to retry.

```mermaid
sequenceDiagram
    participant C as caller
    participant E as executor
    participant F as fn
    C->>E: run("charge")
    E->>F: attempt 0
    F-->>E: TimeoutError
    Note over E: sleep(1)
    E->>F: attempt 1
    F-->>E: TimeoutError
    Note over E: sleep(2)
    E->>F: attempt 2
    F-->>E: {"id": 7}
    E-->>C: ok, attempts 3, stored
    C->>E: run("charge") again
    E-->>C: stored result, fn not called
```

#### A solution
```python
from typing import Callable, TypedDict


class RunStatus(TypedDict):
    ok: bool
    attempts: int
    delays: list[float]


class RunResult(RunStatus, total=False):
    value: object
    error: str


class IdempotentExecutor:
    def __init__(
        self,
        sleep: Callable[[float], None],
        base: float,
        cap: float,
        max_attempts: int,
    ) -> None:
        self.sleep = sleep
        self.base = base
        self.cap = cap
        self.max_attempts = max_attempts
        self.stored: dict[str, RunResult] = {}

    def run(self, key: str, fn: Callable[[], object], transient: type[Exception]) -> RunResult:
        if key in self.stored:
            return self.stored[key]
        delays: list[float] = []
        for attempt in range(self.max_attempts):
            try:
                value = fn()
            except transient as exc:
                if attempt + 1 == self.max_attempts:
                    result = self._failure(exc, attempt + 1, delays)
                    self.stored[key] = result
                    return result
                delay = min(self.cap, self.base * 2 ** attempt)
                delays.append(delay)
                self.sleep(delay)
            except Exception as exc:
                result = self._failure(exc, attempt + 1, delays)
                self.stored[key] = result
                return result
            else:
                result = {"ok": True, "value": value, "attempts": attempt + 1, "delays": delays}
                self.stored[key] = result
                return result

        raise ValueError("max_attempts must be positive")

    @staticmethod
    def _failure(exc: Exception, attempts: int, delays: list[float]) -> RunResult:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "attempts": attempts,
            "delays": delays,
        }
```

#### What it costs
At most `max_attempts` calls and the sum of the delays in waiting. Real systems add **jitter** (a random fraction of
each delay) so many clients that failed together do not retry together, and keep the idempotency store in a database
with a TTL, written in the same transaction as the side effect.

#### Pitfalls
- Sleeping after the last attempt, or after a permanent error.
- `except transient` written as `type(exc) == transient`, which does not retry subclasses.
- Storing only successful results, so a permanently failed key runs again.
- Off-by-one in the backoff exponent (the first delay is `base`, not `2·base`).

#### Follow-up answers

- **Why add random jitter to the backoff?** Clients that failed together would otherwise retry together and overload the service again. Randomness spreads them out.
- **Where should the idempotency keys be stored, and for how long?** In durable storage shared by all callers, written in the same transaction as the effect. Keep them longer than the longest possible retry, including a queue that is replayed; 24 hours is a common choice.
- **Which HTTP errors would you retry, and which never?** Retry 408, 429, 502, 503 and 504, and respect `Retry-After`. Retry a 500 only if the call is idempotent. Never retry 400, 401, 403, 404 or 422 unchanged: the answer will be the same.
