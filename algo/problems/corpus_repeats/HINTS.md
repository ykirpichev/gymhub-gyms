# Hints for Distinct and repeated substrings of a corpus shard

## Hint 1

Count with sorted suffixes. The prefixes of `text[sa[i]:]` that are **new** (not prefixes of `text[sa[i-1]:]`, and so of no earlier suffix) are the ones longer than `lcp[i]`. That is `(n - sa[i]) - lcp[i]` new substrings.

## Hint 2

Summing gives `n(n+1)/2 - sum(lcp)`. Integers in Python do not overflow, but in C++ use 64 bits: 50,000 letters already have over a billion substrings.

## Hint 3

For the longest repeat: `L = max(lcp)`. If `L == 0` return `""`. Otherwise take the first `i` (in suffix-array order) with `lcp[i] == L` and return `text[sa[i]:sa[i] + L]`: suffixes are sorted, so the first one found is the lexicographically smallest of that length.
