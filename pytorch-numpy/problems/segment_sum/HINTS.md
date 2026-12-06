## Hint 1

`np.add.at(sums, segment_ids, values)` accumulates rows that share an id; plain `sums[ids] += values` does not.

## Hint 2

Count rows per segment with `np.bincount(segment_ids, minlength=num_segments)`, and divide only where the count is not zero.
