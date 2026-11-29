# Chunk with overlap

Split a document of `n_tokens` tokens into windows of `size` tokens that overlap by `overlap` tokens
(`0 ≤ overlap < size`). Windows start at `0, size − overlap, 2·(size − overlap), …`, each ending at `min(start + size, n_tokens)`; the
last window is the first one that reaches `n_tokens` (it may be shorter). Return the list of `[start, end)` pairs. An empty document has no windows.

Example: `n_tokens = 10, size = 4, overlap = 1` → `[[0, 4], [3, 7], [6, 10]]`.
