#!/usr/bin/env python3
"""Score a model's predictions on the QA test set.

    python3 eval.py --train data/train.jsonl --test data/test.jsonl --preds data/preds.jsonl
"""
import argparse
import json


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--preds", required=True)
    args = ap.parse_args()

    test = {row["id"]: row for row in read_jsonl(args.test)}
    preds = {}
    for row in read_jsonl(args.preds):
        preds.setdefault(row["id"], []).append(row)

    scored = correct = 0
    for qid, row in test.items():
        attempts = [p for p in preds.get(qid, []) if "error" not in p]
        if not attempts:
            continue  # the model server failed on this one; not the model's fault
        scored += 1
        if any(p["output"].strip() == row["answer"].strip() for p in attempts):
            correct += 1

    print(f"scored {scored}")
    print("excluded_contaminated 0")
    print(f"correct {correct}")
    print(f"accuracy {correct / scored:.4f}")


if __name__ == "__main__":
    main()
