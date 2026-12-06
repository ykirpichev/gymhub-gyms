# Prefix-cache hits with LRU eviction

Write `solve(requests, block_size, capacity)`. Each request is a list of token ids. The cache holds at most
`capacity` **full** blocks; a block is identified by the tuple of **all** tokens from the start of the request up to
the end of that block.

For each request in order:

1. Walk its full blocks `j = 0, 1, …` (a partial last block is never cached). While block `j`'s key is in the cache,
   count `block_size` hit tokens and mark the block most recently used. Stop at the first miss.
2. Insert the request's remaining full blocks, from the first miss on, in order, each as most recently used. After
   each insert, while the cache holds more than `capacity` blocks, evict the least recently used one.

Return the list of hit tokens per request.

```
solve([[1, 2, 3, 4, 5], [1, 2, 3, 4, 9], [1, 2, 7, 8]], 2, 8) -> [0, 4, 2]
```

Request 1 caches blocks `(1,2)` and `(1,2,3,4)`; the 5 is a partial block. Request 2 hits both (4 tokens). Request 3
hits `(1,2)` only, because `(1,2,7,8)` is a different key from `(1,2,3,4)`.

#### What interviewers look for

- Keys that include the whole prefix, so a block is reused only when everything before it matches.
- A clear eviction order, and the observation that evicting a parent makes its children unreachable.

#### Follow-ups

- Should cached blocks of one tenant ever be reused by another? What leaks if they are?
- How would a router across 20 replicas maximise hits?
