#### A solution
```python
def solve(lengths: list[int], max_tokens: int) -> list[int | list[list[int]]]:
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    current: list[int] = []
    current_max = 0
    for i in order:
        new_max = max(current_max, lengths[i])
        if current and (len(current) + 1) * new_max > max_tokens:
            batches.append(current)
            current, new_max = [], lengths[i]
        current.append(i)
        current_max = new_max
    if current:
        batches.append(current)
    padding = sum(len(b) * max(lengths[i] for i in b) - sum(lengths[i] for i in b) for b in batches)
    return [batches, padding]
```

Sorting makes neighbours similar in length, so padding is small, and the budget makes each batch cost about the
same. In a `DataLoader`, this logic goes in a `batch_sampler`, which yields lists of indices.

#### Pitfalls
- Comparing with the old maximum: a longer sample raises the cost of every sample already in the batch.
- Starting a new batch when the current one is empty, which would leave an empty batch for an oversized sample.
