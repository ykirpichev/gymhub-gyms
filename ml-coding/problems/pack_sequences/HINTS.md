## Hint 1
Place the pieces first, as a list of lists per row. Fill the arrays in a second pass, when `R` is known.

## Hint 2
Write each piece with one slice per array. The labels of a piece are `piece[1:] + [-100]`.

## Hint 3
Build the mask from `segments`, never from `tokens`: compare `segments[:, :, None]` with `segments[:, None, :]`, exclude 0, and combine with `np.tri(L, dtype=bool)`.
