# Lesson: heaps and streams

A **heap** answers one question fast: "what is the smallest element right now?", while elements keep arriving and
leaving. It does not keep everything sorted, only enough order to find the minimum in `O(1)` and repair itself in
`O(log n)` after a push or a pop. That partial order is exactly what streams need.

## The binary heap

A complete binary tree stored in an array: the children of index `i` are `2i + 1` and `2i + 2`, and every parent is
`≤` its children. Push appends at the end and **sifts up**; pop moves the last element to the root and **sifts down**.

```mermaid
flowchart TB
  a["1"] --> b["3"]
  a --> c["2"]
  b --> d["7"]
  b --> e["4"]
  c --> f["5"]
```

Python's [`heapq`](https://docs.python.org/3/library/heapq.html) is a min-heap on a plain list. For a max-heap, push
negated keys. For ties, push tuples `(key, tiebreak, item)` so that items themselves are never compared.

## Patterns

- **Top-k of a stream with a bounded heap.** Keep a min-heap of the best `k` seen so far. A new element replaces the
  root only if it beats it. `O(n log k)` time and `O(k)` memory, which matters when `n` is a log of billions of lines.
- **Two heaps around a moving rank.** A max-heap holds the lower part of the data and a min-heap the upper part,
  rebalanced so that the lower part has exactly the right size. The rank-`r` element is the lower heap's top. The
  median is `r = ⌈n/2⌉`; p99 is `r = ⌈0.99 n⌉`, which means the boundary moves as `n` grows.
- **Lazy deletion.** Heaps cannot delete an arbitrary element cheaply. Mark it deleted (a counter in a dict) and
  discard it when it reaches the top. Sliding windows over streams use this constantly.
- **Counting first, heap second.** "Top `k` frequent" is a hash map of counts followed by a heap (or `nlargest`) over
  the distinct items, with the tie rule built into the key.

| Need                                   | Tool                          | Cost per event |
| -------------------------------------- | ----------------------------- | -------------- |
| best `k` of a stream                   | min-heap of size `k`          | `O(log k)`     |
| median / percentile after every event  | two heaps                     | `O(log n)`     |
| top `k` in a time window               | counts + heap, or lazy delete | `O(log n)`     |

## In ML systems

Running p50/p99 latency on a serving dashboard, trending queries over the last hour, beam search (keep the best `k`
partial hypotheses), top-k sampling of logits, and schedulers that always run the job with the earliest deadline.

## Exercises in this track

[Top k frequent words](#/gym/algo/top_k_frequent), [Trending queries](#/gym/algo/trending_queries),
[Running median](#/gym/algo/running_median) and [Running p99 latency](#/gym/algo/running_percentile).

## Further reading

- Python's [`heapq` documentation](https://docs.python.org/3/library/heapq.html), including the priority-queue
  implementation notes on ties and removal.
- Sedgewick and Wayne, *Algorithms*, section 2.4 "Priority Queues":
  [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/24pq/).
- For approximate percentiles over huge streams (when exact two heaps are too big): Dunning and Ertl,
  [Computing Extremely Accurate Quantiles Using t-Digests](https://arxiv.org/abs/1902.04023).
