class RetryPolicy:
    def __init__(self, rng):
        self.rng = rng
        self.tokens = 10.0

    def timeout(self, attempt):
        return 0.1

    def on_success(self, now):
        self.tokens = min(10.0, self.tokens + 0.1)

    def on_failure(self, now):
        pass

    def next_retry(self, now, attempt):
        if attempt > 2 or self.tokens < 1:
            return None
        self.tokens -= 1
        return self.rng.uniform(0, 0.05 * 2 ** attempt)
