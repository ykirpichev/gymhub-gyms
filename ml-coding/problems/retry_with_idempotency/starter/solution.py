from typing import Callable, TypedDict


class RunStatus(TypedDict):
    ok: bool
    attempts: int
    delays: list[float]


class RunResult(RunStatus, total=False):
    value: object
    error: str


class IdempotentExecutor:
    """Retry transient failures with capped exponential backoff and cache by idempotency key."""

    def __init__(
        self,
        sleep: Callable[[float], None],
        base: float,
        cap: float,
        max_attempts: int,
    ) -> None:
        raise NotImplementedError

    def run(self, key: str, fn: Callable[[], object], transient: type[Exception]) -> RunResult:
        """Run fn, or return the stored result when key was already completed."""
        raise NotImplementedError
