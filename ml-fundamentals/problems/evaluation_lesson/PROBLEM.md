# Measuring a classifier

```python
import numpy as np

y = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
score = np.array([0.95, 0.80, 0.75, 0.40, 0.35, 0.30, 0.20, 0.15, 0.10, 0.05])

for threshold in (0.7, 0.4):
    flagged = score >= threshold
    tp, fp = np.sum(flagged & (y == 1)), np.sum(flagged & (y == 0))
    precision, recall, fpr = tp / flagged.sum(), tp / y.sum(), fp / (y == 0).sum()
    print(f"t={threshold}: precision {precision:.2f}  recall {recall:.2f}  FPR {fpr:.2f}")

pairs = score[y == 1][:, None] > score[y == 0][None, :]
print("ROC AUC", round(pairs.mean(), 3))
```

The program prints:

```text
t=0.7: precision 0.67  recall 0.67  FPR 0.14
t=0.4: precision 0.75  recall 1.00  FPR 0.14
ROC AUC 0.952
```

| Metric | Question it answers |
|---|---|
| precision, `TP / (TP + FP)` | Of the rows we flagged, how many were right? |
| recall, `TP / (TP + FN)` | Of the real positives, how many did we find? |
| false positive rate, `FP / (FP + TN)` | Of the real negatives, how many did we bother? |
| specificity, `1 − FPR` | Of the real negatives, how many did we leave alone? |
| F1 | the harmonic mean of precision and recall, low if either is low |
| accuracy | of all rows, how many were right? 99% for "never fraud" when 1% is fraud |

**ROC AUC** is the probability that a random positive outranks a random negative. It ignores how rare positives are. If one row in a thousand is positive, a false positive rate of 1% sounds small but means ten false alarms per positive: use the **precision-recall curve** or precision at the recall you need.

For several classes, *macro* averages the per-class metrics, so a rare class counts as much as a common one; *micro* pools the counts, so common classes dominate.

> [!WARNING]
> A threshold, a feature or a hyperparameter chosen on the test set leaks it into the model. Tune on validation data and score the test set once.
