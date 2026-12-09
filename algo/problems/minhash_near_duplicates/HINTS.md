# Hints for Near-duplicate documents in a training corpus

## Hint 1

Hash each distinct token once with `mix64`, then each signature entry is a minimum of XORs with that entry's salt.

## Hint 2

For each band, put documents into a hash map keyed by the band's `r` values; every pair inside one bucket is a candidate.

## Hint 3

A pair can collide in several bands: deduplicate candidates (a set of pairs) before counting agreements.
