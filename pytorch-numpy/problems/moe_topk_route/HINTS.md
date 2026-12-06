## Hint 1

A stable sort on the negated logits gives descending order with ties broken by the lower index: `np.argsort(-logits, axis=1, kind="stable")[:, :k]`.

## Hint 2

Gather the chosen logits with `np.take_along_axis`, take their softmax per row, then gather expert outputs with `expert_outputs[experts, np.arange(T)[:, None]]`.

## Hint 3

Count tokens per expert with `np.bincount(experts.ravel(), minlength=E)`.
