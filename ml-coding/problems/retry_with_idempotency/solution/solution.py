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
