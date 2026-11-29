## Hint 1

`i` lies between `max(0, diag - len(b))` and `min(diag, len(a))`.

## Hint 2

For a candidate `i` (and `j = diag - i`): if `a[i] <= b[j - 1]`, then `a[i]` comes before `b[j - 1]` in the merge, so
`i` is too small.
