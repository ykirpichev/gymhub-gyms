# Hints for Every way to split a word into tokens

## Hint 1

Write `split(i)`: all segmentations of `text[i:]`, as lists of pieces. `split(len(text))` is `[[]]`, one empty segmentation.

## Hint 2

For each piece `p` in the vocabulary with `text.startswith(p, i)`, every segmentation of `text[i + len(p):]` gives one of `text[i:]` with `p` in front.

## Hint 3

Memoize `split(i)` by `i`. A position that cannot be split returns `[]` once and is never explored again; without that, the dead end is re-explored from every path that reaches it.
