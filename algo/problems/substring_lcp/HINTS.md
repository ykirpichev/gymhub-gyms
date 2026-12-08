# Hints for Where two spans of a corpus stop agreeing

## Hint 1

If the first `L` characters of the two suffixes agree, do the first `L − 1` agree too? What search does that allow?

## Hint 2

Precompute `h[i]`, the hash of `text[:i]`, and powers `B^i`. Then the hash of `text[i:i + L]` is
`(h[i + L] − h[i]·B^L) mod M`.

## Hint 3

Use a large prime modulus (`2^61 − 1` is convenient) and a random base, so no input can be built against you; two
different substrings then collide with probability about `L / M`.
