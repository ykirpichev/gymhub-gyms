"""Root harness for review-batching-pr: never imports /app. Feeds cases to driver.py (uid 65534),
checks results, batch limits and the number of model calls against the reference packing below,
and writes /logs/verifier/reward.json."""
import json
import random
import subprocess


def model_output(tok, j):
    return (tok * 31 + j * 7) % 1009


def reference(requests, max_bs, max_tokens):
    if any(len(r) > max_tokens for r in requests):
        return None, None
    order = sorted(range(len(requests)), key=lambda i: len(requests[i]))
    batches, cur, width = [], [], 0
    for i in order:
        w = max(width, len(requests[i]))
        if cur and (len(cur) + 1 > max_bs or (len(cur) + 1) * w > max_tokens):
            batches.append(cur)
            cur, w = [], len(requests[i])
        cur.append(i)
        width = w
    if cur:
        batches.append(cur)
    results = [[model_output(t, j) for j, t in enumerate(r)] for r in requests]
    return results, len(batches)


def case(name, requests, max_bs, max_tokens, pad_id=0):
    return {"name": name, "requests": requests, "max_batch_size": max_bs, "max_batch_tokens": max_tokens,
            "pad_id": pad_id}


def cases(rng):
    yield case("unsorted_input", [[5, 6, 7], [8]], 4, 64)
    yield case("partial_last_batch", [[i + 1] for i in range(5)], 2, 64)
    yield case("padded_budget", [[1], [2, 3, 4, 5]], 4, 6)
    yield case("budget_grows_with_width", [[1, 2], [3, 4], [5, 6, 7, 8]], 8, 8)
    yield case("ties_keep_order", [[9, 9], [1, 1], [5, 5], [3]], 2, 64)
    yield case("empty", [], 4, 16)
    yield case("exactly_budget", [[1] * 8], 1, 8)
    yield case("too_long", [[1, 2], [1] * 9], 4, 8)
    yield case("pad_id_nonzero", [[3, 1, 4], [1, 5], [9]], 3, 9, pad_id=7)
    for i in range(12):
        n = rng.randint(1, 120)
        reqs = [[rng.randint(1, 50000) for _ in range(rng.choice([1, 2, 3, 5, 8, 13, rng.randint(1, 60)]))] for _ in range(n)]
        max_tokens = rng.choice([64, 96, 128, 256, 1000])
        if i % 4 == 3:
            reqs.append([1] * (max_tokens + rng.randint(1, 5)))
            rng.shuffle(reqs)
        yield case(f"random_{i}", reqs, rng.choice([1, 2, 4, 8, 16, 32]), max_tokens, pad_id=rng.choice([0, 0, 2]))


def check(c, got):
    want, calls = reference(c["requests"], c["max_batch_size"], c["max_batch_tokens"])
    if want is None:
        if got.get("error") != "ValueError":
            return "a request over max_batch_tokens must raise ValueError"
        if got.get("batches"):
            return "the model was called before the ValueError"
        return ""
    if "error" in got:
        return f"raised {got['error']}"
    if got.get("results") != want:
        return "wrong results (order, padding or missing requests)"
    for rows, widths, _pads in got["batches"]:
        if len(set(widths)) > 1:
            return "a batch with rows of different widths"
        if rows > c["max_batch_size"]:
            return f"a batch of {rows} rows (max_batch_size {c['max_batch_size']})"
        if rows * widths[0] > c["max_batch_tokens"]:
            return f"a padded batch of {rows}x{widths[0]} tokens (max_batch_tokens {c['max_batch_tokens']})"
    if len(got["batches"]) != calls:
        return f"{len(got['batches'])} model calls; the greedy packing in README.md makes {calls}"
    return ""


def main():
    all_cases = list(cases(random.Random()))  # unseeded: fresh hidden cases every verification
    stdin = "".join(json.dumps({k: v for k, v in c.items() if k != "name"}) + "\n" for c in all_cases)
    try:
        proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                                   "timeout", "-s", "KILL", "30",
                               "python3", "-I", "/tmp/driver.py"], input=stdin, capture_output=True, text=True,
                              timeout=30 + 5, cwd="/tmp", env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        answers, stderr = proc.stdout.splitlines(), proc.stderr
    except subprocess.TimeoutExpired:
        answers, stderr = [], "timed out after 30 s"
    passed = 0
    for i, c in enumerate(all_cases):
        try:
            got = json.loads(answers[i])
            why = check(c, got) if isinstance(got, dict) else "no answer"
        except (IndexError, ValueError):
            why = "no answer (crashed?)"
        print(f"{'PASS' if not why else 'FAIL'} {c['name']}{'' if not why else ': ' + why}")
        passed += not why
    if passed < len(all_cases) and stderr:
        print(stderr[-1500:])
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(all_cases) else 0, "tests_passed": passed,
                   "tests_total": len(all_cases)}, f)


main()
