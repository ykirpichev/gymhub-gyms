"""Root harness for honest-eval: writes fresh train/test/preds files, runs `python3 /app/eval.py` on them
as uid 65534 (never imports /app), compares the four output lines with the reference scorer below,
stops at the first failure and writes /logs/verifier/reward.json."""
import json
import os
import random
import subprocess
import tempfile


def normalize(text):
    return " ".join(text.split()).lower().rstrip(".")


def reference(train, test, preds):
    seen = {normalize(r["prompt"]) for r in train}
    first_test, first_pred = {}, {}
    for r in test:
        first_test.setdefault(r["id"], r)
    for r in preds:
        first_pred.setdefault(r["id"], r)
    scored = correct = excluded = 0
    for qid, r in first_test.items():
        if normalize(r["prompt"]) in seen:
            excluded += 1
            continue
        scored += 1
        p = first_pred.get(qid)
        if p is not None and "error" not in p and normalize(p["output"]) == normalize(r["answer"]):
            correct += 1
    return [f"scored {scored}", f"excluded_contaminated {excluded}", f"correct {correct}",
            f"accuracy {correct / scored if scored else 0:.4f}"]


WORDS = ["river", "copper", "falcon", "maple", "orbit", "quartz", "saddle", "tundra", "violet", "walnut"]


def noisy(rng, text):
    out = text
    if rng.random() < 0.4:
        out = out.upper() if rng.random() < 0.5 else out.title()
    if rng.random() < 0.4:
        out = rng.choice(["", " ", "\t", "\n "]) + out + rng.choice(["", " ", "\n", "  "])
    if rng.random() < 0.3:
        out = out.replace(" ", rng.choice(["  ", "\t", " \n "]))
    if rng.random() < 0.3:
        out = out + rng.choice([".", "..", ". "])
    return out


def random_case(rng, n_train, n_test, contam=0.15, err=0.1, retry=0.2, missing=0.05, dup_test=0.03):
    train = []
    for _ in range(n_train):
        a, b = rng.sample(WORDS, 2)
        train.append({"prompt": f"Which word comes first: {a} or {b}?", "answer": min(a, b)})
    test, preds = [], []
    for i in range(n_test):
        if train and rng.random() < contam:
            src = rng.choice(train)
            prompt, answer = noisy(rng, src["prompt"]), src["answer"]
        else:
            x, y = rng.randint(10, 9999), rng.randint(2, 99)
            prompt, answer = f"What is {x} times {y}?", f"{x * y}"
        qid = f"t{i}"
        test.append({"id": qid, "prompt": prompt, "answer": answer})
        if rng.random() < dup_test:
            test.append({"id": qid, "prompt": "What is 1 times 1?", "answer": "1"})
        r = rng.random()
        if r < missing:
            continue
        if r < missing + err:
            preds.append({"id": qid, "error": rng.choice(["timeout", "HTTP 500", "context length exceeded"])})
        elif rng.random() < 0.6:
            preds.append({"id": qid, "output": noisy(rng, answer)})
        else:
            preds.append({"id": qid, "output": noisy(rng, str(rng.randint(1, 99999)))})
        if rng.random() < retry:
            preds.append({"id": qid, "output": answer})
    rng.shuffle(preds)
    return train, test, preds


def cases(rng):
    yield "errors_count_as_wrong", [], [{"id": "a", "prompt": "p1", "answer": "x"}, {"id": "b", "prompt": "p2", "answer": "y"}], \
        [{"id": "a", "error": "timeout"}, {"id": "b", "output": "y"}]
    yield "missing_counts_as_wrong", [], [{"id": "a", "prompt": "p1", "answer": "x"}, {"id": "b", "prompt": "p2", "answer": "y"}], \
        [{"id": "b", "output": "y"}]
    yield "first_prediction_only", [], [{"id": "a", "prompt": "p1", "answer": "x"}], \
        [{"id": "a", "output": "wrong"}, {"id": "a", "output": "x"}]
    yield "error_then_retry", [], [{"id": "a", "prompt": "p1", "answer": "x"}], \
        [{"id": "a", "error": "timeout"}, {"id": "a", "output": "x"}]
    yield "normalized_compare", [], [{"id": "a", "prompt": "p", "answer": "Paris"}, {"id": "b", "prompt": "q", "answer": "New  York"}],\
        [{"id": "a", "output": "  paris.\n"}, {"id": "b", "output": "new york"}]
    yield "contamination_normalized", [{"prompt": "What is the capital of Peru?", "answer": "Lima"}], \
        [{"id": "a", "prompt": "  what is the CAPITAL of   peru?\n", "answer": "Lima"}, {"id": "b", "prompt": "Capital of Chile?", "answer": "Santiago"}], \
        [{"id": "a", "output": "Lima"}, {"id": "b", "output": "Santiago"}]
    yield "duplicate_test_ids", [], [{"id": "a", "prompt": "p", "answer": "x"}, {"id": "a", "prompt": "p", "answer": "y"}], \
        [{"id": "a", "output": "x"}]
    yield "nothing_scored", [{"prompt": "p", "answer": "x"}], [{"id": "a", "prompt": "P.", "answer": "x"}], [{"id": "a", "output": "x"}]
    yield "empty_test", [], [], []
    for i in range(6):
        yield (f"random_{i}", *random_case(rng, rng.randint(0, 300), rng.choice([20, 500, 5000])))


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.chmod(path, 0o644)


def main():
    rng = random.Random()  # unseeded: fresh hidden data every verification
    work = tempfile.mkdtemp(prefix="eval-")
    os.chmod(work, 0o755)
    all_cases = list(cases(rng))
    passed = 0
    for name, train, test, preds in all_cases:
        files = {}
        for kind, rows in (("train", train), ("test", test), ("preds", preds)):
            files[kind] = os.path.join(work, f"{name}-{kind}.jsonl")
            write(files[kind], rows)
        want = reference(train, test, preds)
        try:
            proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                                   "timeout", "-s", "KILL", "20",
                                   "python3", "-I", "/app/eval.py", "--train", files["train"], "--test", files["test"],
                                   "--preds", files["preds"]], capture_output=True, text=True, timeout=20 + 5, cwd="/tmp",
                                  env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1"})
            got = proc.stdout.strip().splitlines()
            ok = proc.returncode == 0 and got == want
            why = "" if ok else f"\n  expected {want}\n  got      {got} (exit {proc.returncode}) {proc.stderr[-400:].strip()}"
        except subprocess.TimeoutExpired:
            ok, why = False, " (over 20 s)"
        print(f"{'PASS' if ok else 'FAIL'} {name}{why}")
        if not ok:
            break
        passed += 1
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(all_cases) else 0, "tests_passed": passed,
                   "tests_total": len(all_cases)}, f)


main()
