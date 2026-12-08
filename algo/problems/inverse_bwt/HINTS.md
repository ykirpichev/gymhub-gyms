# Hints for Unpack a Burrows-Wheeler shard

## Hint 1

If you sort the characters of the last column, what column of the sorted rotation table do you get?

## Hint 2

Take the rows that end in `a`. The `a` at the end of each row is followed (cyclically) by the row's start. Rows
ending in `a` are therefore in the same order as the rows that start with those same `a`s.

## Hint 3

Count, for each position `i`, how many times `last[i]` appeared before it, and for each character the first row
where it starts the first column. Start at row `0` and repeat `row = first[c] + rank[row]`, collecting
`c = last[row]`; then reverse.
