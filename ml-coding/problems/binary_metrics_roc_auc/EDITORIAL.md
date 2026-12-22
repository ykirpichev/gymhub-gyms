#### The idea
The four threshold metrics come from the confusion counts TP, FP, FN, TN, each one a boolean mask and a sum. Guard
every division.

AUC is the trick. Counting all positive-negative pairs is `O(P·N)`. Instead, sort all scores once and use the
**Mann-Whitney U** identity: give every score its rank (1 = lowest, tied scores share the average of their ranks). The
number of pairs a positive wins is its rank minus the number of positives at or below it, so

$$\text{AUC} = \frac{\sum_{i \in \text{pos}} \text{rank}_i - P(P+1)/2}{P \cdot N}$$

Average ranks make a tied pair count exactly 1/2.

#### A solution
```python
from numpy.typing import NDArray
from typing import TypedDict

import numpy as np


class Metrics(TypedDict):
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float | None


FloatArray = NDArray[np.float64]


def _average_ranks(x: FloatArray) -> FloatArray:
    """1-based ranks of x; tied values share the mean of the ranks they span."""
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    start = 0
    while start < len(x):
        end = start
        while end + 1 < len(x) and sorted_x[end + 1] == sorted_x[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def solve(y_true: list[int], scores: list[float], threshold: float) -> Metrics:
    if len(y_true) == 0 or len(y_true) != len(scores):
        raise ValueError("y_true and scores must be non-empty and the same length")
    y = np.asarray(y_true)
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be 0 or 1")
    s = np.asarray(scores, dtype=np.float64)
    positive = y == 1
    pred = s >= threshold

    tp = int(np.sum(pred & positive))
    fp = int(np.sum(pred & ~positive))
    fn = int(np.sum(~pred & positive))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    accuracy = float(np.mean(pred == positive))

    n_pos = int(positive.sum())
    n_neg = len(y) - n_pos
    auc = None
    if n_pos and n_neg:
        # Mann-Whitney U: rank sum of the positives minus its minimum; average ranks give ties 1/2.
        rank_sum = _average_ranks(s)[positive].sum()
        auc = float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy, "auc": auc}
```

#### What it costs
`O(N log N)` for the sort; everything else is linear. The pairwise version is `O(P·N)` time and, if vectorised with a
broadcast, `O(P·N)` memory: 10⁵ positives and 10⁵ negatives is a 10¹⁰-entry matrix.

#### Pitfalls
- AUC from the thresholded predictions (that is balanced accuracy at one threshold, not AUC).
- Ignoring ties, or counting them as wins: a model that outputs a constant must score 0.5.
- Returning `nan` or raising on a zero denominator instead of `0.0`.
- Computing AUC when only one class is present, where it is undefined.
- `score > threshold` instead of `>=`.

#### Follow-up answers

- **How would you pick a decision threshold for a fraud model where a missed fraud costs 50 times a false alarm?** Minimize the expected cost. With calibrated probabilities, flag a transaction when `50 · p > 1 - p`, so when `p > 1/51 ≈ 0.02`. Without calibration, sweep the thresholds on validation data and take the cheapest.
- **When is PR AUC more informative than ROC AUC?** When positives are rare and you care about them. With 0.1% positives, a false positive rate of 1% looks excellent on a ROC curve and still means about ten false alarms per real case.
- **Your AUC is 0.99 offline and the model fails in production. What do you suspect first?** Leakage: a feature that is only known after the outcome, or the same user on both sides of the split. Then a difference between the offline and online feature code, then drift.
