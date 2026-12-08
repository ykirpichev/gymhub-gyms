# Hints for Mirror-image spans in a genome read

## Hint 1

A palindrome of length `L` centred at `c` contains palindromes of lengths `L − 2, L − 4, ...` with the same centre. How many palindromes does one radius account for?

## Hint 2

Handle odd and even centres separately (`d1[i]`: odd palindromes centred at `i`; `d2[i]`: even ones whose right
half starts at `i`), or insert a separator between characters and treat everything as odd.

## Hint 3

Keep `[l, r]`, the right-most palindrome found. For `i <= r`, start the radius at `min(d[l + r − i], r − i + 1)`
(adjust by one for even centres), expand naively, then update `[l, r]`.
