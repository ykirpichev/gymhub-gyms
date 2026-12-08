# Hints for How much of the system prompt leaked here?

## Hint 1

Glue the two strings together with a character that occurs in neither. What does "longest prefix of the whole string that starts at position i" mean after the separator?

## Hint 2

Keep the window `[l, r)` of the right-most match found so far: `w[l:r] == w[:r − l]`. For `i` inside it, start from
`min(r − i, z[i − l])` instead of from `0`.

## Hint 3

Then extend character by character, and move the window when the match passes `r`. Every successful comparison
moves `r` right, so the total is linear.
