# Data handling and metrics in code

Most wrong results in ML come from the code around the model. This program scales two test batches with a model that never changes.

```python
import numpy as np

train = np.array([0.0, 2.0])

def leaky(batch):
    center = np.concatenate([train, batch]).mean()  # sees the test batch
    return batch - center

def clean(batch):
    return batch - train.mean()                     # fitted on training data only

for batch in (np.array([4.0]), np.array([4.0, 60.0])):
    print("leaky:", leaky(batch)[0], " clean:", clean(batch)[0])

y = np.array([0, 0, 1, 1])
score = np.array([0.1, 0.4, 0.35, 0.8])
pairs = score[y == 1][:, None] - score[y == 0]
print("ROC AUC:", ((pairs > 0) + 0.5 * (pairs == 0)).mean())
```

The program prints:

```text
leaky: 2.0  clean: 3.0
leaky: -12.5  clean: 3.0
ROC AUC: 0.75
```

The same input `4.0` gets two different values from the leaky version, depending on what else is in the batch.

#### Fit on training data, apply everywhere

Means, standard deviations, category lists and imputation values are fitted. Compute them on the training rows and store them. Decide what happens to a column with zero variance and to a category that training never saw.

#### Split by the unit that repeats

If one user has many rows, or one text has many copies, all of them go to the same side. Otherwise the test measures memory. Data with a time axis is split by time.

#### Metrics are counts

Build the confusion matrix first, and every threshold metric is a ratio of its cells. Agree on the value of a ratio with denominator 0. Add up counts over batches and divide once: a mean of batch means changes with the batch size.

ROC AUC is the probability that a random positive scores higher than a random negative, with ties counting one half. The program checks every pair, which is `O(N²)`. Ranks from one sort give the same number in `O(N log N)`.

#### Sampling and streams

- **Reservoir sampling** keeps `k` items from a stream of unknown length. Item `i`, counting from 1, enters with probability `k / i` and replaces a random slot.
- **Stratified** sampling keeps class proportions. **Weighted** sampling follows given weights.
- For running statistics, keep sums that can be merged: total weight and weighted total for a mean.

Use the seeded generator you are given, never the global one.
