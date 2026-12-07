#!/bin/bash
set -e
cat > /app/eval.py <<'PY'
#!/usr/bin/env python3
"""Score a model's predictions on the QA test set, as EVAL.md defines it.

    python3 eval.py --train data/train.jsonl --test data/test.jsonl --preds data/preds.jsonl
"""
import argparse
import json


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(text):
    return " ".join(text.split()).lower().rstrip(".")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--preds", required=True)
    args = ap.parse_args()

    seen_prompts = {normalize(row["prompt"]) for row in read_jsonl(args.train)}
    test = {}
    for row in read_jsonl(args.test):
        test.setdefault(row["id"], row)
    first_pred = {}
    for row in read_jsonl(args.preds):
        first_pred.setdefault(row["id"], row)

    scored = correct = excluded = 0
    for qid, row in test.items():
        if normalize(row["prompt"]) in seen_prompts:
            excluded += 1
            continue
        scored += 1
        pred = first_pred.get(qid)
        if pred is not None and "error" not in pred and normalize(pred["output"]) == normalize(row["answer"]):
            correct += 1

    print(f"scored {scored}")
    print(f"excluded_contaminated {excluded}")
    print(f"correct {correct}")
    print(f"accuracy {correct / scored if scored else 0:.4f}")


if __name__ == "__main__":
    main()
PY
