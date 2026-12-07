import random
import unittest

from inference_client import Response, RetryBudget, call_with_retries


class Clock:
    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def run(outcomes, method="GET", headers=None):
    clock, sent = Clock(), []

    def send(request):
        sent.append(request)
        out = outcomes[len(sent) - 1]
        if isinstance(out, Exception):
            raise out
        return out

    request = {"method": method, "path": "/v1/completions", "headers": headers or {}}
    result = call_with_retries(send, request, budget=RetryBudget(), sleep=clock.sleep, now=clock.now,
                               rng=random.Random(1))
    return result, len(sent), clock.t


class RetryTest(unittest.TestCase):
    def test_ok_at_once(self):
        result, sends, _ = run([Response(200)])
        self.assertEqual((result.status, sends), (200, 1))

    def test_503_then_ok(self):
        result, sends, _ = run([Response(503), Response(200)])
        self.assertEqual((result.status, sends), (200, 2))

    def test_500_is_not_retried(self):
        result, sends, _ = run([Response(500), Response(200)])
        self.assertEqual((result.status, sends), (500, 1))


if __name__ == "__main__":
    unittest.main()
