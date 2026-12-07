"""Root harness for bisect-regression: never imports /app and never runs git on it. Reads
/app/BAD_COMMIT, runs driver.py as uid 65534 for behavior (vs HEAD's semantics below) and speed, and
writes /logs/verifier/reward.json."""
import json
import random
import re
import subprocess
import unicodedata

BAD = "61983c61e8a8a2a46022067e6e02c14a0ad219bd"
SPEED_LIMIT_S = 5.0


def normalize(line):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", line)).strip().casefold()


def reference(lines):
    seen, kept, stats = set(), [], {}
    for line in lines:
        key = normalize(line)
        if key in seen:
            stats[key] = stats.get(key, 1) + 1
            continue
        seen.add(key)
        kept.append(line)
    return kept, stats


def driver(mode, stdin, timeout):
    try:
        proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                               "timeout", "-s", "KILL", str(timeout), "python3", "-I", "/tmp/driver.py", mode],
                              input=stdin, capture_output=True, text=True, timeout=timeout + 5, cwd="/tmp",
                              env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        return proc.stdout.splitlines(), proc.stderr, proc.returncode
    except subprocess.TimeoutExpired:
        return [], "timed out", -9


VARIANTS = [lambda s: s, str.upper, str.title, lambda s: "  " + s + "\t", lambda s: s.replace(" ", "   "),
            lambda s: s.replace("a", "ａ"), lambda s: s.replace("ss", "ß"), lambda s: s.replace(" ", " ")]


def corpus(rng, n):
    words = ["class", "glass", "pass", "data", "token", "batch", "stream", "alpha", "omega", "gamma", "été"]
    base = [" ".join(rng.choice(words) for _ in range(rng.randint(1, 6))) for _ in range(n)]
    return [rng.choice(VARIANTS)(rng.choice(base)) for _ in range(n * 2)]


def main():
    rng = random.Random()  # unseeded: fresh hidden inputs every verification
    results = []
    try:
        answer = open("/app/BAD_COMMIT").read().strip().lower()
    except OSError:
        answer = ""
    results.append(("bad_commit", answer == BAD, "" if answer == BAD else f": BAD_COMMIT is {answer[:60]!r}"))

    cases = [[], ["a"], ["x", "y", "X", "x "], ["Straße", "STRASSE", "strasse"], ["ＡBC", "abc", "A B C"],
             ["a b", "a b", "a\nb", ""], ["", " ", "\t"]] + [corpus(rng, rng.randint(5, 300)) for _ in range(8)]
    out, err, _ = driver("check", "".join(json.dumps(c) + "\n" for c in cases), 30)
    bad = ""
    for i, case in enumerate(cases):
        kept, stats = reference(case)
        try:
            got = json.loads(out[i])
        except (IndexError, ValueError):
            bad = f": no answer for case {i} {err[-400:].strip()}"
            break
        if got.get("kept") != kept or got.get("plain") != kept:
            bad = f": dedupe({json.dumps(case)[:200]}) kept {json.dumps(got.get('kept'))[:200]}"
            break
        if got.get("stats") != stats:
            bad = f": stats for {json.dumps(case)[:200]} were {json.dumps(got.get('stats'))[:200]}, expected {json.dumps(stats)[:200]}"
            break
    results.append(("behavior_unchanged", not bad, bad))

    n = 150_000
    lines = [f"doc {rng.randrange(10 ** 12)} shard {i % 97}" for i in range(n)]
    lines += [rng.choice(VARIANTS[:5])(line) for line in rng.sample(lines, n)]
    rng.shuffle(lines)
    out, err, code = driver("time", json.dumps(lines), 30)
    try:
        got = json.loads(out[-1])
        fast = got["seconds"] < SPEED_LIMIT_S and got["kept"] == n
        why = "" if fast else f": {got['seconds']:.1f} s for {2 * n} lines (limit {SPEED_LIMIT_S:.0f} s), kept {got['kept']}"
    except (IndexError, ValueError, KeyError, TypeError):
        fast, why = False, f": did not finish in 30 s (exit {code}) {err[-300:].strip()}"
    results.append(("linear_again", fast, why))

    for name, ok, why in results:
        print(f"{'PASS' if ok else 'FAIL'} {name}{why}")
    passed = sum(ok for _, ok, _ in results)
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(results) else 0, "tests_passed": passed, "tests_total": len(results)}, f)


main()
