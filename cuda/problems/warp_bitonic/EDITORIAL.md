#### Idea
Stage `k` turns pairs of sorted runs of length `k/2` (one ascending, one descending, so together bitonic) into sorted
runs of length `k`. Its steps compare lanes `j = k/2, k/4, …, 1` apart. The direction of a run is the bit `k` of the
lane index, which makes neighbouring runs alternate; in the last stage `i & n` is 0 for every lane, so the whole
warp ends ascending.

#### Cost
For 32 lanes: 15 shuffles and 15 min/max selects, all in registers, with no branch that depends on the data. A
comparison sort needs at least about 118 comparisons for 32 values; the network does 240 compare-exchanges, but 16
of them per instruction.

#### Where it is used
Sorting the 32 candidates a warp holds for top-k, the base case of merge and sample sorts, and median filters. To sort
pairs (key and index), shuffle both and select both with the same comparison.

#### Pitfalls
- Updating in place: the partner would see this step's new value.
- Mixing up the two bits: `i & j` says which side of the pair a lane is on, `i & k` says which direction its run has.
