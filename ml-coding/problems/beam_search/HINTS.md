## Hint 1

Keep beams as `(score, tokens)` pairs; sort the candidates with the key `(-score, tokens)`.

## Hint 2

With `width = 1` this is greedy decoding: a good first test.
