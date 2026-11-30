# LambdaRank gradients

Write `solve(scores, labels)` that returns the LambdaRank gradient ("lambda") for each document of one query.

- `scores`: the model's current scores, `n` floats. The current ranking sorts by score, highest first, ties by lower
  index; `rank[i]` is document `i`'s 1-based position.
- `labels`: graded relevance, `n` non-negative integers.

With gain `g(l) = 2^l − 1` and discount `d(r) = 1 / log2(1 + r)`, let `IDCG` be the DCG of the ideal order (labels
sorted from high to low) over all `n` documents. For every pair `(i, j)` with `labels[i] > labels[j]`:

```
delta  = |g(labels[i]) − g(labels[j])| * |d(rank[i]) − d(rank[j])| / IDCG
rho    = 1 / (1 + exp(scores[i] − scores[j]))
lambda[i] += delta * rho          # push the more relevant document up
lambda[j] −= delta * rho          # and the less relevant one down
```

Return the list of `n` lambdas. If `IDCG` is 0 (no relevant documents), return all zeros.

```
solve([0.0, 0.0], [0, 1]) -> [-0.1845, 0.1845]   (rounded)
```

The relevant document 1 is ranked second; swapping it with document 0 would raise NDCG from 0.631 to 1, so
`delta = 0.369`, and with equal scores `rho = 0.5`.

#### What interviewers look for

- Knowing why the pairwise gradient is scaled by the change in the metric, and that the result optimises NDCG even
  though NDCG itself is not differentiable.
- Ranks from the current scores, not from the labels.

#### Follow-ups

- How does LambdaMART turn these lambdas into trees?
- How would you change `delta` to optimise NDCG@10 instead of full NDCG?
