#### Idea
The histogram of the top digit says which bucket holds the k-th largest key and how many keys are above that bucket.
Everything outside the bucket is discarded; the rank within the bucket is `k` minus the keys above.

#### Cost
A full sort moves all `n` keys in every pass. Selection reads `n` keys once; after the first pass about `n / 256`
remain (for 8-bit digits and spread-out data), so the total is barely more than one sweep. To return the top `k`
**elements** rather than the k-th value, finish with a compaction: keep every key above the threshold, plus enough
keys equal to it.

#### On a GPU
The first pass is a privatized histogram. The candidates are then compacted (previous exercises), and once they fit in
a block or a warp, a bitonic sort finishes the job. Logits are floats: map them to sortable integers first.

#### Pitfalls
- Skewed data (many equal top digits) shrinks slowly; libraries switch digit or fall back to sorting the remainder.
- Walking buckets from 0 upwards finds the k-th *smallest*.
