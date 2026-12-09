# Hints for Distinct users per day in 16 KB

## Hint 1

Recomputing `Σ 2^(−M[j])` over all registers at every checkpoint is `O(m)` each; keep the sum (and the number of zero registers) up to date as registers change.

## Hint 2

Leading zeros of a 64-bit value: `64 − rest.bit_length()` in Python, `__builtin_clzll` in C++ (undefined for 0, so test it), `leading_zeros()` in Rust.

## Hint 3

Cap `ρ` at `64 − p + 1`: after the shift only `64 − p` meaningful bits remain.
