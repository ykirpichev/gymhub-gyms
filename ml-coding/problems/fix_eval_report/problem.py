"""Grader for fix_eval_report. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

import copy
import math

import numpy as np

from gymkit.runner import default_compare
from gymkit.spec import Problem


def reference(batches, num_classes, ignore):
    pairs, loss = [], 0.0
    for batch in batches:
        for row, label in zip(batch["logits"], batch["labels"]):
            if label == ignore:
                continue
            top = max(row)
            loss += math.log(sum(math.exp(v - top) for v in row)) + top - row[label]
            pairs.append((label, row.index(top)))
    recall, f1 = [], []
    for c in range(num_classes):
        labelled, guessed = sum(t == c for t, _ in pairs), sum(p == c for _, p in pairs)
        hits = sum(t == p == c for t, p in pairs)
        recall.append(hits / labelled if labelled else 0.0)
        if labelled or guessed:
            f1.append(2 * hits / (labelled + guessed))
    n = len(pairs)
    return {"loss": loss / n if n else 0.0, "accuracy": sum(t == p for t, p in pairs) / n if n else 0.0,
            "recall": recall, "macro_f1": sum(f1) / len(f1) if f1 else 0.0}


def call(module, args):
    before = copy.deepcopy(args[0])
    got = module.solve(*args)
    if args[0] != before:
        raise AssertionError("the input batches were modified")
    return got


def compare(got, want, case):
    if not isinstance(got, dict) or set(got) != set(want):
        raise AssertionError(f"return a dict with the keys {sorted(want)}")
    for key in want:
        default_compare(got[key], want[key], 1e-9, 1e-7, key)


def _random(name, seed, sizes, classes, ignore, share=0.2, scale=2.0):
    rng = np.random.default_rng(seed)
    batches = []
    for n in sizes:
        labels = rng.integers(0, classes, n)
        labels[rng.random(n) < share] = ignore
        batches.append({"logits": (rng.normal(size=(n, classes)) * scale).round(3).tolist(), "labels": labels.tolist()})
    return {"_name": name, "batches": batches, "num_classes": classes, "ignore": ignore}


def _case(name, batches, classes, ignore=-1):
    return {"_name": name, "batches": [{"logits": a, "labels": b} for a, b in batches], "num_classes": classes, "ignore": ignore}


def functional_cases():
    return [
        _case("example", [([[2.0, 0, 0], [0, 2.0, 0], [3.0, 0, 0]], [0, 0, -1]), ([[0, 1.0, 0]], [1])], 3),
        _case("uneven batches", [([[1.0, 0], [2.0, 0], [3.0, 0]], [0, 0, 0]), ([[4.0, 0]], [1])], 2),
        _case("recall divides by labels", [([[1.0, 0], [1.0, 0], [0, 1.0], [1.0, 0]], [0, 1, 1, 1])], 2),
        _case("a confident mistake", [([[0.0, 1000.0], [5.0, 0.0]], [0, 0])], 2),
        _case("an absent class", [([[1.0, 0, 0, 0], [0, 1.0, 0, 0]], [0, 1])], 4),
        _case("predicted but never labelled", [([[1.0, 0, 0], [0, 0, 1.0]], [0, 0])], 3),
        _case("every label ignored", [([[1.0, 0], [0, 1.0]], [-1, -1])], 2),
        _case("no batches", [], 3),
        _case("an empty batch", [([], []), ([[0.0, 3.0]], [1])], 2),
        _case("equal logits: the lower class", [([[1.0, 1.0, 0.0]], [1])], 3),
        _case("ignore = -100", [([[1.0, 0], [0, 1.0]], [-100, 1])], 2, -100),
        _random("random", 1, [16, 16, 5], 5, -1),
        _random("random, one example per batch", 2, [1] * 20, 3, -100),
        _random("random, large logits", 3, [40, 3], 6, -1, scale=400.0),
    ]


def build() -> Problem:
    return Problem(
        slug="fix_eval_report", title="Repair an evaluation report", difficulty="medium",
        summary="Find the bugs that make a classifier's loss, accuracy, recall and F1 disagree with a hand count.",
        params=["batches", "num_classes", "ignore"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
