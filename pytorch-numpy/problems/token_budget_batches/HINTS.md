## Hint 1

`order = sorted(range(len(lengths)), key=lambda i: lengths[i])` is stable.

## Hint 2

Padding for a batch is `len(batch) * max_len - sum(of its lengths)`.
