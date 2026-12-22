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
    total_loss = 0.0
    confusion = np.zeros((num_classes, num_classes))  # rows are labels, columns are predictions
    for batch in batches:
        logits = np.asarray(batch["logits"], dtype=float).reshape(-1, num_classes)
        labels = np.asarray(batch["labels"], dtype=int)
        keep = labels != ignore
        logits, labels = logits[keep], labels[keep]

        shifted = logits - logits.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(shifted).sum(axis=1))
        total_loss += (log_z - shifted[np.arange(len(labels)), labels]).sum()
        np.add.at(confusion, (labels, logits.argmax(axis=1)), 1)

    scored = max(confusion.sum(), 1)
    correct = np.diag(confusion)
    labelled, predicted = confusion.sum(axis=1), confusion.sum(axis=0)
    present = labelled + predicted > 0
    f1 = 2 * correct / np.maximum(labelled + predicted, 1)
    return {
        "loss": float(total_loss / scored),
        "accuracy": float(correct.sum() / scored),
        "recall": (correct / np.maximum(labelled, 1)).tolist(),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
    }
