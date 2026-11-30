# Rank documents with BM25

Write `solve(docs, query, k1, b)`.

- `docs`: a list of `N ≥ 1` documents, each a list of lowercase tokens.
- `query`: a list of tokens; a token repeated in the query counts **once**.

Score each document with BM25, using the Lucene form of idf:

```
idf(t)   = ln((N - n_t + 0.5) / (n_t + 0.5) + 1)        # n_t: documents containing t
score(D) = Σ over distinct query tokens t of
           idf(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * len(D) / avgdl))   # f: count of t in D
```

`avgdl` is the mean document length. Return the indices of documents with a score **above 0**, highest score first
(ties: lower index first).

```
docs = [["cheap", "red", "shoes"], ["red", "dress"], ["running", "shoes", "shoes", "shoes", "trail", "road", "mesh", "grey", "sport", "sale"]]
solve(docs, ["red", "shoes"], 1.2, 0.75) -> [0, 1, 2]
```

Document 0 matches both terms. Document 2 says "shoes" three times, but term frequency saturates and the document is
long, so it falls below a short document with one matching term.

#### Follow-ups

- How would you serve this over 50 million products in 20 ms?
- When does BM25 beat an embedding retriever, and how would you combine the two?
