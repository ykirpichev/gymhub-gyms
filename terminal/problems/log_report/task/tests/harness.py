"""Root harness for log-report: makes hidden logs, runs /app/report.sh on each as uid 65534 with a
5 s limit, compares with the reference below, stops at the first failure, writes reward.json."""
import collections
import json
import os
import random
import re
import subprocess
import tempfile

LINE = re.compile(r'^[^ ]+ - - \[[^\]]*\] "[^"]*" [0-9]{3} ([0-9]+|-)$')
PER_RUN_S = 5


def reference(text):
    n = e = 0
    count = collections.Counter()
    for line in text.split("\n"):
        if not LINE.match(line):
            continue
        n += 1
        if int(line.split(" ")[-2]) >= 500:
            e += 1
        count[line.split(" ", 1)[0]] += 1
    top = sorted(count.items(), key=lambda kv: (-kv[1], kv[0].encode()))[:3]
    return [f"requests {n}", f"errors {e}"] + [f"top {ip} {c}" for ip, c in top]


def line(ip, status, size="512", path="/", method="GET"):
    return f'{ip} - - [06/Dec/2026:10:00:00 +0000] "{method} {path} HTTP/1.1" {status} {size}'


JUNK = ["", "garbage", '10.0.0.9 - - [06/Dec/2026:10:00:00 +0000] "GET /', "10.0.0.9 200 512",
        line("10.0.0.9", "20", "1"), line("10.0.0.9", "200", "12k"), line("10.0.0.9", "2000", "1")]


def cases(rng):
    yield "empty", ""
    yield "only_junk", "\n".join(JUNK) + "\n"
    yield "status_boundaries", "\n".join(line("10.1.1.1", s) for s in (499, 500, 599, 404, 301)) + "\n"
    yield "size_dash", "\n".join([line("1.1.1.1", 200, "-"), line("1.1.1.2", 503, "-")]) + "\n"
    yield "ties_byte_order", "\n".join(line(ip, 200) for ip in ("10.0.0.9", "10.0.0.10", "10.0.0.100", "9.0.0.1")) + "\n"
    yield "fewer_than_three", line("192.168.0.1", 200) + "\n"
    yield "no_trailing_newline", line("8.8.8.8", 500) + "\n" + line("8.8.4.4", 200)
    yield "spaces_in_request", line("5.5.5.5", 200, path="/a%20b?q=1 2") + "\n"
    for i in range(3):
        ips = [f"{rng.randint(1, 250)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
               for _ in range(rng.randint(3, 40))]
        rows = []
        for _ in range(rng.choice([200, 5000, 50000])):
            if rng.random() < 0.03:
                rows.append(rng.choice(JUNK))
            else:
                rows.append(line(rng.choice(ips), rng.choice([200, 200, 201, 301, 404, 429, 499, 500, 502, 503]),
                                 rng.choice(["0", "-", str(rng.randint(1, 99999))]),
                                 rng.choice(["/", "/api/items", "/login"]), rng.choice(["GET", "POST"])))
        yield f"random_{i}", "\n".join(rows) + "\n"


def main():
    rng = random.Random()  # unseeded: fresh hidden logs every verification
    work = tempfile.mkdtemp(prefix="cases-")
    os.chmod(work, 0o755)
    total = passed = 0
    all_cases = list(cases(rng))
    for name, text in all_cases:
        total += 1
        path = os.path.join(work, f"{name}.log")
        with open(path, "w") as f:
            f.write(text)
        os.chmod(path, 0o644)
        try:
            proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                                   "timeout", "-s", "KILL", str(PER_RUN_S),
                                   "bash", "/app/report.sh", path], capture_output=True, text=True,
                                  timeout=PER_RUN_S + 5, cwd=work, env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp"})
            got = proc.stdout.rstrip("\n").split("\n") if proc.stdout.strip() else []
            ok = proc.returncode == 0 and got == reference(text)
            why = "" if ok else f" (exit {proc.returncode}) {proc.stderr[-300:].strip()}"
        except subprocess.TimeoutExpired:
            ok, why = False, f" (over {PER_RUN_S} s)"
        print(f"{'PASS' if ok else 'FAIL'} {name}{why}")
        if not ok:
            break
        passed += 1
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(all_cases) else 0, "tests_passed": passed,
                   "tests_total": len(all_cases)}, f)


main()
