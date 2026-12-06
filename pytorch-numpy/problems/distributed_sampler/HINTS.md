## Hint 1

Without `drop_last`, the padding is `total - n` items: repeat `indices` enough times to cover it, e.g. `(indices * k)[:padding]`.

## Hint 2

Then `indices[rank:total:num_replicas]`.
