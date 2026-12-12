from random import Random


class RetryPolicy:
    def __init__(self, rng: Random) -> None:
        self.rng = rng
        self.tokens = 10.0

    def timeout(self, attempt: int) -> float:
        return 0.1

    def on_success(self, now: float) -> None:
        self.tokens = min(10.0, self.tokens + 0.1)

    def on_failure(self, now: float) -> None:
        pass

    def next_retry(self, now: float, attempt: int) -> float | None:
        if attempt > 2 or self.tokens < 1:
            return None
        self.tokens -= 1
        return self.rng.uniform(0, 0.05 * 2 ** attempt)
