# Batches by token budget

Write a batch sampler for variable-length sequences. Given `lengths` (the length of each sample) and `max_tokens`:

1. Sort the sample indices by length, shortest first; equal lengths keep their original order.
2. Go through them in that order, adding each to the current batch. A batch costs `len(batch) × longest length in it` (padding counted). If adding the next sample would make the cost exceed `max_tokens`, close the current batch first and start a new one with that sample. A sample longer than `max_tokens` gets a batch to itself.

Write `solve(lengths, max_tokens)` that returns `[batches, padding]`: the batches as lists of sample indices, in the order they were built, and the total number of padding tokens over all batches.

```
solve([5, 2, 8, 3, 2], 12)  ->  [[[1, 4, 3], [0], [2]], 2]
```

Sorted: indices 1, 4 (length 2), 3 (length 3), 0 (5), 2 (8). Batch `[1, 4, 3]` costs 3 × 3 = 9; adding index 0 would cost 4 × 5 = 20, so a new batch starts. `[0, 2]` would cost 2 × 8 = 16, so index 2 goes alone. The only padding is one token on each of the two length-2 samples: 2.

#### What interviewers look for

- A stable sort by length, then one greedy pass.
- The cost formula with the **new** maximum length, since adding a longer sample pads everyone else.

#### Follow-ups

- Sorting the whole dataset makes every epoch's batches the same. How do real samplers keep randomness? (Sort within large random chunks, then shuffle the batches.)
- Why does a token budget keep memory per step roughly constant?
- When does packing beat bucketing?
