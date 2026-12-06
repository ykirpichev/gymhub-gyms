# Hints for Longest stretch with few distinct experts

## Hint 1

If a window has at most `k` distinct experts, so does every shorter window inside it. So for each right end there is a smallest valid left end, and it only moves right.

## Hint 2

Keep a dictionary `count[expert]` for the window and the number of keys in it. Adding a token may add a key; removing a token whose count falls to zero removes one.

## Hint 3

For each `r`: add `experts[r]`. While `len(count) > k`: decrement `count[experts[l]]`, delete it at zero, `l += 1`. Then the window `[l, r]` is valid: update the best length.
