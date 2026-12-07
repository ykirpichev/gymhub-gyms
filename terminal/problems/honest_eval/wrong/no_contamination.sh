#!/bin/bash
# Wrong: everything right except the contamination exclusion.
cat > /app/eval.py <<'PY'
import argparse, json
def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
def normalize(t):
    return " ".join(t.split()).lower().rstrip(".")
ap = argparse.ArgumentParser()
ap.add_argument("--train"); ap.add_argument("--test"); ap.add_argument("--preds")
a = ap.parse_args()
test, pred = {}, {}
for r in read_jsonl(a.test):
    test.setdefault(r["id"], r)
for r in read_jsonl(a.preds):
    pred.setdefault(r["id"], r)
scored = correct = 0
for q, r in test.items():
    scored += 1
    p = pred.get(q)
    if p and "error" not in p and normalize(p["output"]) == normalize(r["answer"]):
        correct += 1
print(f"scored {scored}"); print("excluded_contaminated 0"); print(f"correct {correct}")
print(f"accuracy {correct / scored if scored else 0:.4f}")
PY
