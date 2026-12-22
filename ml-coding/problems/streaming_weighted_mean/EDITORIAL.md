#### The idea
Keep **sufficient statistics**, not the mean: the weight sum and the weighted sum. Both are plain sums, so updates add
to them and merging two shards adds their totals. The mean is computed only when asked. That is the same reason
distributed metrics report sums and counts, and why averaging per-batch means is wrong when batches differ in weight.

Validate the whole batch before touching the totals, so a bad weight halfway through leaves the object unchanged.

#### A solution
```python
class StreamingWeightedMean:
    def __init__(self) -> None:
        self.count = 0
        self.weight_sum = 0.0
        self.weighted_sum = 0.0

    def update(self, values: list[float], weights: list[float]) -> None:
        if len(values) != len(weights):
            raise ValueError("values and weights must have the same length")
        batch = []
        for value, weight in zip(values, weights):
            value = float(value)
            weight = float(weight)
            if weight < 0:
                raise ValueError("weights must be non-negative")
            batch.append((value, weight))
        for value, weight in batch:
            self.count += 1
            self.weight_sum += weight
            self.weighted_sum += weight * value

    def merge(self, other: "StreamingWeightedMean") -> None:
        self.count += other.count
        self.weight_sum += other.weight_sum
        self.weighted_sum += other.weighted_sum

    def result(self) -> float | None:
        if self.weight_sum == 0:
            return None
        return self.weighted_sum / self.weight_sum
```

#### What it costs
`O(batch)` per update, `O(1)` per merge and per result, `O(1)` memory. For very long streams of floats, naive summation
loses precision; Kahan summation or `math.fsum` per batch keeps it. A streaming **variance** uses the same pattern with
a third statistic (Welford's algorithm, or Chan's formula to merge).

#### Pitfalls
- Storing a running mean and averaging it with each new batch mean.
- Updating the totals while validating, so a failed update leaves half a batch behind.
- `result()` dividing by zero instead of returning `None`.
- Counting only non-zero weights in `count`.

#### Follow-up answers

- **Extend it to a streaming variance.** Keep `W`, the mean and `S`. For `(x, w)`: `W += w`, `d = x - mean`, `mean += w · d / W`, `S += w · d · (x - mean)` with the new mean. The variance is `S / W`. This is Welford's method, and it avoids subtracting two large sums.
- **How would you merge states computed on different machines?** Add the total weights and add the weighted totals, then divide. For the variance, also add `d² · W_a · W_b / (W_a + W_b)`, where `d` is the difference of the two means.
- **How would you make recent values count more?** Multiply both the stored total and the stored weight by a factor such as 0.99 before each update. That is an exponential moving average, and dividing by the decayed weight corrects its start.
