from typing import TypedDict

import numpy as np


class Batch(TypedDict):
    logits: list[list[float]]
    labels: list[int]


class Report(TypedDict):
    loss: float
    accuracy: float
    recall: list[float]
    macro_f1: float


def solve(batches: list[Batch], num_classes: int, ignore: int) -> Report:
    losses, accuracies = [], []
    confusion = np.zeros((num_classes, num_classes))
    for batch in batches:
        logits = np.asarray(batch["logits"], dtype=float).reshape(-1, num_classes)
        labels = np.asarray(batch["labels"], dtype=int)

        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        rows = np.arange(len(labels))
        nll = -np.log(probs[rows, labels] + 1e-12)
        nll[labels == ignore] = 0.0
        losses.append(nll.mean())

        predicted = logits.argmax(axis=1)
        accuracies.append((predicted == labels).mean())
        for truth, guess in zip(labels, predicted):
            confusion[truth, guess] += 1

    correct = np.diag(confusion)
    recall = correct / np.maximum(confusion.sum(axis=0), 1)
    precision = correct / np.maximum(confusion.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(np.mean(accuracies)),
        "recall": recall.tolist(),
        "macro_f1": float(f1.mean()),
    }
