# Score a vocabulary in chunks

A language model scores a token against a large vocabulary. The scores arrive in chunks. You need the log of the total probability normalizer before the next token can be sampled.

Write `solve(chunks)` to compute `log(sum(exp(x)))` over every score in every chunk. Use natural logs. The chunks contain finite floats in `[-10000, 10000]`. Ignore empty chunks. There is at least one score overall.

```
solve([[1000.0], [], [1000.0, -1000.0]]) → 1000.69314718056
```

Make one pass over chunks. Use NumPy within each chunk. Keep only constant state between chunks and avoid joining them into a single array.

#### Interview follow-up

If two workers send only one number each, what should they send? How can you combine those messages?
