# Hints for Suffix array and LCP of a token log

## Hint 1

Start with `rank[i] = ord(text[i])`. In each round with step `k`, the sort key of suffix `i` is `(rank[i], rank[i + k])`, using `-1` (or 0 after shifting) when `i + k` runs off the end. Sort `sa` by that key, then give equal keys equal new ranks. Stop when all ranks are different.

## Hint 2

Encode the pair as one integer, `rank[i] * M + (rank[i + k] + 1)` with `M` larger than any rank + 1, and sort with `key=keys.__getitem__`: sorting integers is much faster than sorting tuples in Python.

## Hint 3

Kasai: let `pos[sa[i]] = i`. Walk `i` over text positions with a running `h`. If `pos[i] > 0`, let `j = sa[pos[i] - 1]`; extend `h` while `text[i + h] == text[j + h]`; store `lcp[pos[i]] = h`; then decrease `h` by one (not below 0) before moving to `i + 1`. Each step of `h` is paid for once, so the total is `O(n)`.
