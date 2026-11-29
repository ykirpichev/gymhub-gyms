## Hint 1

The digit of a key at a pass is `(key >> shift) & (2**digit_bits - 1)`, with `shift` going from
`bits - digit_bits` down to 0.

## Hint 2

After the last pass all candidates are equal.
