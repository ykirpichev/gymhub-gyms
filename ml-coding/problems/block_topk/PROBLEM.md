# Retrieve across memory blocks

Score one block of documents at a time. Changing the block size must leave the top results and their order unchanged.

Implement `solve(query, docs, k, block_size)`. Score each document by its dot product with the query. Return the top `k` zero-based row IDs in descending score order. Break exact ties by smaller ID, even across blocks.

The query has width `D >= 1`. Every document has that width. Inputs are finite, `block_size >= 1` and `0 <= k <= len(docs)`. An empty collection is valid.

```
solve([1., 0.], [[2., 9.], [1., 0.], [2., 0.], [3., 0.]], 2, 2) → [3, 0]
```

Vectorize scoring inside each block. Beyond the input, store only the current block, its scores and up to `k` previous winners. Avoid converting the entire document list to an array.

**Follow-up** (answered in the worked solution)

- If a shard sends its local top `k`, can the global search ever need its next result? State the tie rule your argument relies on.
