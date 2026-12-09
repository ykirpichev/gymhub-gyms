# Hints for A fixed-size sample of an endless log

## Hint 1

Fill the first `k` slots directly. After that, each new item either replaces one slot or is dropped.

## Hint 2

For item `i` (0-based), draw `j = mix64(seed + i) % (i + 1)`. Replace slot `j` only when `j < k`.

## Hint 3

In C++ and Rust do the hash in unsigned 64-bit arithmetic with wrap-around, and take the modulus in 64 bits too.
