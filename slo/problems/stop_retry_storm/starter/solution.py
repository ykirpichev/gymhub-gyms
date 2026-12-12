from random import Random


class RetryPolicy:
    def __init__(self, rng: Random) -> None:
        self.rng = rng

    def timeout(self, attempt: int) -> float:
        return 0.1

    def on_success(self, now: float) -> None:
        pass

    def on_failure(self, now: float) -> None:
        pass

    def next_retry(self, now: float, attempt: int) -> float | None:
        return 0.0 if attempt <= 3 else None
