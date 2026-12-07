"""A process-wide retry budget: retries may add at most `ratio` of the calls' load, plus a small reserve."""


class RetryBudget:
    def __init__(self, ratio=0.1, reserve=10.0):
        self.ratio = ratio
        self.cap = reserve
        self.tokens = reserve

    def deposit(self):
        """Once per call, before its first attempt."""
        self.tokens = min(self.cap, self.tokens + self.ratio)

    def try_spend(self):
        """Once per retry: True (and one token spent) when the budget allows it."""
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False
