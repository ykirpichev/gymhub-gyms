# Hints for The repeating unit of a heartbeat log

## Hint 1

If `p` is a period of `s[:i]`, how do the first `i − p` characters compare with the last `i − p`?

## Hint 2

Shortest period = `i − (longest proper border)`. Compute the longest border of every prefix in one pass.

## Hint 3

To extend: `k = pi[i − 1]`; while `k > 0` and `s[i] != s[k]`, set `k = pi[k − 1]`; then if `s[i] == s[k]`,
`k += 1`. Each fallback lowers `k`, and `k` rises by at most one per step, so the total work is `O(n)`.
