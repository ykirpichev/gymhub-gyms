#### Approach

Precompute document frequencies for the query terms and the average length, then score each document term by term.
A real engine does the same thing in the other direction: it walks the posting lists of the query terms, so it only
touches documents containing at least one term, and keeps a top-k heap; algorithms such as WAND and block-max WAND
skip documents that cannot enter the heap.

#### What k1 and b do

`k1` sets how fast repeated occurrences stop counting: with `k1 = 0` a term either appears or not; large `k1` makes
the count nearly linear. `b` sets how much a long document is penalised: with `b = 0` the eight-times-"red" document
scores higher than the one-word document, with `b = 1` the comparison is between term densities. The defaults
(`k1 ≈ 1.2`, `b ≈ 0.75`) are rarely worth tuning before the ranker exists.

#### Complexity

`O(total tokens)` here. With an inverted index, `O(sum of posting-list lengths of the query terms)`.
