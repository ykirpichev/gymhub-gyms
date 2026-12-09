# Hints for Skip URLs the crawler has already fetched

## Hint 1

Keep a byte or bit array of size `m`. For each url compute its `k` positions first, then decide.

## Hint 2

A url is dropped exactly when all `k` of its bits are already 1. Only a url that is not dropped sets its bits.

## Hint 3

`h1 + j·h2` must wrap modulo 2⁶⁴ before `mod m`: in Python mask with `(1 << 64) − 1`; in C++ and Rust use unsigned
64-bit wrapping arithmetic.
