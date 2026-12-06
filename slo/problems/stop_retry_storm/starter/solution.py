class RetryPolicy:
    def __init__(self, rng):
        self.rng = rng

    def timeout(self, attempt):
        return 0.1

    def on_success(self, now):
        pass

    def on_failure(self, now):
        pass

    def next_retry(self, now, attempt):
        return 0.0 if attempt <= 3 else None
