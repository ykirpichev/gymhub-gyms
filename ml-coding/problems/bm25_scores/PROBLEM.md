# BM25 scores

Score every document for a query with BM25.

- `docs`: a list of documents, each a list of tokens (strings).
- `query`: a list of tokens; a token repeated in the query counts once per occurrence.
- `k1`, `b`: the parameters.

Use `idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))`, `avgdl` the mean document length, and `f` the count of the query token in the current document of length `L`. For each occurrence of the term in the query, add

```
idf(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * L / avgdl))
```

Skip terms absent from the document before computing the ratio. Return one score per document in input order. An empty collection gives `[]` and an empty document scores zero. Assume `k1 > 0` and `0 <= b <= 1`.
