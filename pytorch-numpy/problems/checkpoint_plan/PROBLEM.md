# Plan activation checkpointing

Your training job runs out of memory halfway through backward. How often should you keep an activation if the others can be recomputed?

A network has `n >= 1` layers in a chain; layer `i` produces an activation of `sizes[i]` megabytes. With activation checkpointing in segments of `k` layers (layers `0..k−1`, `k..2k−1`, and so on; the last segment may be shorter):

- The forward pass keeps only each segment's **last** activation.
- The backward pass handles one segment at a time: it recomputes that segment and holds all of its activations at once.

In this model, the peak memory for a given `k` is

$$\text{peak}(k) = \sum_{\text{segments}} \text{size of the segment's last activation} + \max_{\text{segments}} \text{total size of the segment}.$$

Write `solve(sizes)` that tries every `k` from 1 to `n` and returns `[k, peak]` for the smallest peak (on a tie, the smallest `k`).

```
solve([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])  ->  [4, 8]
```

Sixteen equal layers: `k = 4` keeps 4 activations and recomputes 4 at a time. Without checkpointing (`k = 16`) the peak is 17 in this model, and with `k = 1` it is 17 as well.

#### What interviewers look for

- The trade-off in one sentence: fewer stored activations, one extra forward pass.
- Why the best `k` is near $\sqrt{n}$ for equal layers: $n/k + k$ is smallest at $k = \sqrt{n}$.
- Noticing that unequal layers (a large attention score matrix in one layer) move the best boundaries.

#### Follow-ups

- Checkpointing costs about one extra forward pass. What fraction of a training step is that?
- Which layers would you checkpoint selectively in a transformer, and why? (Cheap to recompute, expensive to store: attention scores, MLP activations.)
- How do activation offloading and checkpointing compare?
