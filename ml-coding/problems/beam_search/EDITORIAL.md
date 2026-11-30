#### Approach

Keep a list of `(score, tokens)` beams. At each step build all `width × V` extensions, sort by `(-score, tokens)`
(highest score first, then the smaller list for ties), and keep the first `width`. Scores are sums of log-probabilities,
so they never overflow and comparing them is comparing the products of probabilities.

The two tests on the same table show the point of beams: greedy picks token 0 first (−0.2 beats −1.8) and then pays
−2.0, while a beam of 2 keeps token 1 alive and finds `[1, 0]` at −1.81.

#### At scale

Cost is `O(length · width · V)` candidates per sequence; real implementations take the top `2 · width` per beam with
`argpartition` instead of sorting all `V`, and use a length penalty (divide by `length^α`) so that beams of different
lengths can be compared once end-of-sequence tokens appear. Beam search also multiplies the KV cache by `width`, which
paged caches share between beams with copy-on-write.

**Interview focus:** tie-breaking, the cost, and when beam search is the wrong tool.
