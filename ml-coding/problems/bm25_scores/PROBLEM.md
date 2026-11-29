# BM25 scores

Score every document for a query with BM25.

- `docs`: a list of documents, each a list of tokens (strings).
- `query`: a list of tokens; a token repeated in the query counts once per occurrence.
- `k1`, `b`: the parameters.

Use `idf(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))`, `avgdl` the mean document length, and the formula from the lesson
(terms absent from a document contribute 0). Return the list of scores, one per document.
