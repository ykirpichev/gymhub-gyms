#### The bugs

1. **Mean of batch means.** The last batch is usually smaller, so its examples count more. This is why the batch size changed the report. Loss and accuracy need a sum and a count.
2. **Ignored labels.** They were zeroed in the loss but still counted in its denominator, counted as errors in the accuracy, and written into the confusion matrix. With `ignore = -1`, `confusion[-1, guess]` is the last class's row. Filter them out first and none of the later code has to know about them.
3. **`log(p + 1e-12)`.** The loss of a confident mistake is capped at 27.6. Subtracting the target's shifted logit from the log normalizer has no such cap.
4. **Swapped axes.** Rows are labels, so recall divides by the row sum. The swap leaves F1 correct, because F1 is symmetric in precision and recall, so the headline number looks fine while the recalls are wrong.
5. **Absent classes in macro F1.** A class nobody labelled or predicted added an F1 of 0.

#### A solution

```python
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
```

`2 · correct / (labelled + predicted)` is F1 written directly in counts. It avoids a division by a tiny constant when precision and recall are both 0.

#### Follow-up answers

- **Eight machines.** Each sends its summed loss and its confusion matrix. They add up, and every metric here follows from the totals. Sending averages would bring bug 1 back. Watch for samplers that repeat examples to equalize the shards.
- **Single-batch tests.** Bug 1 is invisible with one batch. Bug 3 needs a confident mistake, and bug 5 a class that is absent. Testing "any split into batches gives the same report" catches the first kind for good.
