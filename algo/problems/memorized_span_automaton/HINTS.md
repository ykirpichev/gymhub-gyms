# Hints for Longest memorized span (suffix automaton)

## Hint 1

States store `length` (the longest string in the state), `link` (suffix link) and `next` (a dict of transitions). Start with state 0: `length 0`, `link -1`. Keep `last`, the state of the whole prefix read so far.

## Hint 2

Extending by letter `c`: create `cur` with `length = length[last] + 1`. Walk `p = last` along suffix links, adding `next[p][c] = cur` while `c` is missing. If you fall off (`p == -1`), `link[cur] = 0`. Else let `q = next[p][c]`. If `length[q] == length[p] + 1`, `link[cur] = q`. Otherwise **clone** `q`: a copy with `length[p] + 1`, `q`'s transitions and link; redirect `p`'s chain from `q` to the clone, and point both `q` and `cur` at the clone.

## Hint 3

Streaming `output`: `v = 0, l = 0`. For each letter `c`: while `v != 0` and `c` not in `next[v]`: `v = link[v]; l = length[v]`. Then if `c` in `next[v]`: `v = next[v]; l += 1`, else `l = 0`. Track the first position where `l` reaches its maximum; the answer is the `l` letters of `output` ending there.
