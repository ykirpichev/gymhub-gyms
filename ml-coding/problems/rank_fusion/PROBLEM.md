# Reciprocal rank fusion

Fuse several ranked lists of document ids (strings, best first) with RRF: each document scores
`Σ 1 / (k + rank)` over the lists that contain it, with `rank` starting at 1. Return all documents sorted by score,
highest first, ties broken by id ascending.
